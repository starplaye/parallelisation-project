#include "safetensors.h"
#include "transformer.h"
#include "util.h"
#include <ctype.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#include <fcntl.h>     
#include <sys/mman.h>  
#include <sys/types.h> 
#include <unistd.h>    


// #define OMP_V2
#ifdef OMP_V3
#include "mpi_aligner.h"
#include <mpi.h>
#include <omp.h>
#include <time.h>
#include "transformer_predict_split.h"

size_t embedding_per_process;
size_t embedding_rank_master;
size_t embedding_to_use;
size_t hidden_to_use;
size_t kv_head_to_use;

long qmatmult = 0;
long kmatmul = 0;
long vmatmul = 0;
long ropeq = 0;
long ropek = 0;
long allqhead = 0;
long finalmatmul = 0;
long residual = 0;
long ffnfc = 0;
long ffnup = 0;
long swiglu = 0;
long ffnout = 0;
long resconnection = 0;
long classifierlogits = 0;
long * timers[] = {&qmatmult,&kmatmul,&vmatmul,&ropeq,&ropek,&allqhead,&finalmatmul,&residual,&ffnfc,&ffnup,&swiglu,&ffnout,&resconnection,&classifierlogits};


int ml;
extern int mpi_rank;
extern int mpi_size;
extern size_t CHUNK_LEN;

// Calcule l'index de départ pour ce rang
static size_t get_rank_offset(size_t total_dim, int rank, int size) {
    size_t base = total_dim / size;
    size_t rem = total_dim % size;

    if ((size_t)rank < rem) {
        // Si je suis dans les premiers, tous ceux avant moi avaient (base + 1)
        return rank * (base + 1);
    } else {
        // Si je suis après, il y a eu 'rem' processus avec (base + 1)
        // et (rank - rem) processus avec (base)
        return (rem * (base + 1)) + ((rank - rem) * base);
    }
}

// Calcule la taille locale pour ce rang
static size_t get_rank_size(size_t total_dim, int rank, int size) {
    size_t base = total_dim / size;
    size_t rem = total_dim % size;
    return ((size_t)rank < rem) ? base + 1 : base;
}

static void mpi_reduce_timers(){
  for(int i = 0 ; i < 14; i++){
    long save = *(timers[i]);
    MPI_Reduce((!mpi_rank)?MPI_IN_PLACE:(timers[i]),(timers[i]),1,MPI_LONG,MPI_SUM,0,MPI_COMM_WORLD);
    if(mpi_rank == 0)
      deb(printf("[%d] before reduce:%ld vsafter %ld\n", mpi_rank,save,*(timers[i])));
  }
}

static long time_in_ms(void) {
  struct timespec time;
  clock_gettime(CLOCK_REALTIME, &time);
  return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}


static transformer_configuration_t* configuration_from_safetensors(
    safetensors_t* safetensors
) {
  transformer_configuration_t* config = malloc(sizeof(*config));
  if (config == NULL) {
    UTIL_DIE("failed to malloc for transformer_configuration_t");
  }
  config->embedding_dim = safetensors->embedding_dim;
  config->head_dim = safetensors->head_dim;
  config->hidden_dim = safetensors->hidden_dim;
  config->layer_count = safetensors->layer_count;
  config->q_head_count = safetensors->q_head_count;
  config->kv_head_count = safetensors->kv_head_count;
  config->vocabulary_len = safetensors->vocabulary_len;
  config->context_len = safetensors->context_len;
  config->rope_theta = safetensors->rope_theta;
  config->aliased_out_weight = safetensors_aliased_out_weight(safetensors);
  return config;
}

static transformer_state_t* state_from_safetensors(safetensors_t* t) {
  transformer_state_t* s = calloc(1, sizeof(*s));
  if (s == NULL) {
    UTIL_DIE("failed to malloc for transformer_state_t");
  }

  size_t chunk_max_len = CHUNK_LEN;
  
  // TP: KV Dim local
  size_t kv_dim = t->head_dim * kv_head_to_use;
  
  // TP: Embedding Full
  size_t embedding_len = chunk_max_len * t->embedding_dim;
  
  // TP: Q Heads locales
  size_t heads_per_kv = t->q_head_count / t->kv_head_count;
  size_t local_q_heads = kv_head_to_use * heads_per_kv;
  size_t mha_att_len = chunk_max_len * local_q_heads * t->head_dim;
  
  // TP: Hidden split
  size_t hidden_len = chunk_max_len * hidden_to_use; 
  size_t ffn_norm_len = chunk_max_len * t->embedding_dim; 
  
  size_t score_len = local_q_heads * chunk_max_len * t->context_len;
  size_t cache_len = t->context_len * t->layer_count * kv_dim;
  size_t logits_len = chunk_max_len * t->vocabulary_len;
  size_t rope_len = t->context_len * t->head_dim;

  size_t embedding_size = embedding_len * sizeof(*s->embedding);
  size_t mha_norm_size = embedding_len * sizeof(*s->mha_norm);
  size_t mha_q_size = mha_att_len * sizeof(*s->mha_q); 
  size_t mha_score_size = score_len * sizeof(*s->mha_score);
  size_t mha_att_size = mha_att_len * sizeof(*s->mha_att);
  size_t mha_out_size = embedding_len * sizeof(*s->mha_out);
  
  size_t ffn_norm_size = ffn_norm_len * sizeof(*s->ffn_norm);
  size_t ffn_fc_size = hidden_len * sizeof(*s->ffn_fc);
  size_t ffn_up_size = hidden_len * sizeof(*s->ffn_up);
  size_t ffn_out_size = embedding_len * sizeof(*s->ffn_out);
  
  size_t logits_size = logits_len * sizeof(*s->logits);
  size_t k_cache_size = cache_len * sizeof(*s->k_cache);
  size_t v_cache_size = cache_len * sizeof(*s->v_cache);
  size_t rope_cos_sin_size = rope_len * sizeof(*s->rope_cos_sin);

  s->embedding = aligned_alloc(UTIL_ALIGNMENT, embedding_size);
  s->mha_norm = aligned_alloc(UTIL_ALIGNMENT, mha_norm_size);
  s->mha_q = aligned_alloc(UTIL_ALIGNMENT, mha_q_size);
  s->mha_score = aligned_alloc(UTIL_ALIGNMENT, mha_score_size);
  s->mha_att = aligned_alloc(UTIL_ALIGNMENT, mha_att_size);
  s->mha_out = aligned_alloc(UTIL_ALIGNMENT, mha_out_size);
  s->ffn_norm = aligned_alloc(UTIL_ALIGNMENT, ffn_norm_size);
  s->ffn_fc = aligned_alloc(UTIL_ALIGNMENT, ffn_fc_size);
  s->ffn_up = aligned_alloc(UTIL_ALIGNMENT, ffn_up_size);
  s->ffn_out = aligned_alloc(UTIL_ALIGNMENT, ffn_out_size);
  s->logits = aligned_alloc(UTIL_ALIGNMENT, logits_size);
  s->k_cache = aligned_alloc(UTIL_ALIGNMENT, k_cache_size);
  s->v_cache = aligned_alloc(UTIL_ALIGNMENT, v_cache_size);
  s->rope_cos_sin = aligned_alloc(UTIL_ALIGNMENT, rope_cos_sin_size);

  if (!s->embedding || !s->mha_norm || !s->mha_q || !s->mha_score ||
      !s->mha_att || !s->mha_out || !s->ffn_norm || !s->ffn_fc ||
      !s->ffn_up || !s->ffn_out || !s->logits || !s->k_cache ||
      !s->v_cache || !s->rope_cos_sin) {
    UTIL_DIE("failed to malloc for activations");
  }

  for (size_t i = 0; i < t->context_len; i++) {
    for (size_t j = 0; j < t->head_dim; j += 2) {
      float freq = 1.0f / powf(t->rope_theta, j / (float)t->head_dim);
      float val = i * freq;
      s->rope_cos_sin[i * t->head_dim + j] = cosf(val);
      s->rope_cos_sin[i * t->head_dim + j + 1] = sinf(val);
    }
  }

  return s;
}

static void permute_hf_to_meta(
    size_t row_count, size_t col_count, size_t head_count, uint16_t* w
) {
  if(head_count == 0)return;
  size_t head_dim = row_count / head_count;
  size_t half_head = head_dim / 2;

  uint16_t* buf = malloc(row_count * col_count * sizeof(uint16_t));
  if (!buf) {
    UTIL_DIE("failed to malloc for buffer");
  }

  for (size_t h = 0; h < head_count; h++) {
    const uint16_t* src_head = w + h * head_dim * col_count;
    uint16_t* dst_head = buf + h * head_dim * col_count;

    for (size_t j = 0; j < half_head; j++) {
      for (size_t k = 0; k < 2; k++) {
        const uint16_t* src = src_head + (k * half_head + j) * col_count;
        uint16_t* dst = dst_head + (2 * j + k) * col_count;
        memcpy(dst, src, col_count * sizeof(uint16_t));
      }
    }
  }

  memcpy(w, buf, row_count * col_count * sizeof(uint16_t));
  free(buf);
}

static bool match_index(const char** string, size_t* index) {
  const char* s = *string;
  if (!isdigit((unsigned char)*s)) return false;
  size_t i = 0;
  while (isdigit((unsigned char)*s)) {
    i = i * 10 + (*s - '0');
    s++;
  }
  *index = i;
  *string = s;
  return true;
}

static bool match_name(const char* name, const char* pattern, size_t* index) {
  int index_count = 0;
  const char* n = name;
  const char* p = pattern;

  while (*p) {
    if (p[0] == '%' && p[1] == 'd') {
      if (index_count >= 1) UTIL_DIE("only one index supported yet");
      size_t index_value;
      if (!match_index(&n, &index_value)) return false;
      *index = index_value;
      index_count++;
      p += 2;
      continue;
    }
    if (*n != *p) return false;
    n++;
    p++;
  }
  if (*n != '\0') return false;
  return true;
}

static void load_data(
    const char* file, size_t offset, size_t size, void* storage
) {
  FILE* f = fopen(file, "rb");
  if (f == NULL) UTIL_DIE("failed to open file");
  if (fseek(f, offset, SEEK_SET) != 0) UTIL_DIE("failed to seek in file");
  size_t total = 0;
  while (total < size) {
    size_t n = fread((char*)storage + total, 1, size - total, f);
    if (n == 0) UTIL_DIE("failed to read from file");
    total += n;
  }
  if (fclose(f) != 0) UTIL_DIE("failed to close file");
}

static void load_embedding_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  if (mpi_rank != 0) return;
  (void)index;
  size_t len = safetensors->vocabulary_len * safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->embedding_weight)) {
    UTIL_DIE("unexpected size for embedding weight");
  }
  load_data(safetensors->file[tensor->file], tensor->offset, tensor->size, weights->embedding_weight);
}

static void load_mha_norm_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t len = safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->mha_norm_weight)) {
    UTIL_DIE("unexpected size for mha norm weight");
  }
  load_data(safetensors->file[tensor->file], tensor->offset, tensor->size, &weights->mha_norm_weight[index * safetensors->embedding_dim]);
}

static void load_mha_q_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t qkv_weight_dim = safetensors->head_dim * safetensors->embedding_dim;
  if (tensor->size != safetensors->q_head_count * qkv_weight_dim * sizeof(*weights->mha_q_weight)) {
    UTIL_DIE("unexpected size for mha q weight");
  }
  
  // Gestion correcte des offsets pour Q (proportionnel aux têtes KV)
  size_t heads_per_kv = safetensors->q_head_count / safetensors->kv_head_count;
  size_t start_kv = get_rank_offset(safetensors->kv_head_count, mpi_rank, mpi_size);
  size_t start_q_head = start_kv * heads_per_kv;
  
  size_t local_q_heads = kv_head_to_use * heads_per_kv;
  if (local_q_heads == 0) return;
  size_t size_per_head = safetensors->head_dim * safetensors->embedding_dim;

  load_data(
      safetensors->file[tensor->file],
      tensor->offset + (start_q_head * size_per_head) * sizeof(uint16_t),
      local_q_heads * size_per_head * sizeof(uint16_t),
      &weights->mha_q_weight[index * local_q_heads * safetensors->head_dim * safetensors->embedding_dim]
  );
  
  permute_hf_to_meta(
      local_q_heads * safetensors->head_dim,
      safetensors->embedding_dim,
      local_q_heads,
      &weights->mha_q_weight[index * local_q_heads * safetensors->head_dim * safetensors->embedding_dim]
  );
}

static void load_mha_k_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t qkv_weight_dim = safetensors->head_dim * safetensors->embedding_dim;
  if (tensor->size != safetensors->kv_head_count * qkv_weight_dim * sizeof(*weights->mha_k_weight)) {
    UTIL_DIE("unexpected size for mha k weight");
  }
  if (kv_head_to_use == 0) return;
  size_t start_head = get_rank_offset(safetensors->kv_head_count, mpi_rank, mpi_size);
  size_t size_per_head = safetensors->head_dim * safetensors->embedding_dim;

  load_data(
      safetensors->file[tensor->file],
      tensor->offset + (start_head * size_per_head) * sizeof(uint16_t),
      kv_head_to_use * size_per_head * sizeof(uint16_t),
      &weights->mha_k_weight[index * kv_head_to_use * safetensors->head_dim * safetensors->embedding_dim]
  );

  permute_hf_to_meta(
      kv_head_to_use * safetensors->head_dim,
      safetensors->embedding_dim,
      kv_head_to_use,
      &weights->mha_k_weight[index * kv_head_to_use * safetensors->head_dim * safetensors->embedding_dim]
  );
}

static void load_mha_v_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t qkv_weight_dim = safetensors->head_dim * safetensors->embedding_dim;
  if (tensor->size != safetensors->kv_head_count * qkv_weight_dim * sizeof(*weights->mha_v_weight)) {
    UTIL_DIE("unexpected size for mha v weight");
  }
  if (kv_head_to_use == 0) return;
  size_t start_head = get_rank_offset(safetensors->kv_head_count, mpi_rank, mpi_size);
  size_t size_per_head = safetensors->head_dim * safetensors->embedding_dim;

  load_data(
      safetensors->file[tensor->file],
      tensor->offset + (start_head * size_per_head) * sizeof(uint16_t),
      kv_head_to_use * size_per_head * sizeof(uint16_t),
      &weights->mha_v_weight[index * kv_head_to_use * safetensors->head_dim * safetensors->embedding_dim]
  );
}

static void load_mha_out_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t mha_out_dim = safetensors->q_head_count * safetensors->head_dim;
  size_t len = safetensors->embedding_dim * mha_out_dim;
  if (tensor->size != len * sizeof(*weights->mha_out_weight)) {
    UTIL_DIE("unexpected size for mha out weight");
  }
  // Row Parallel: On charge les colonnes correspondant à nos têtes Q locales
  size_t heads_per_kv = safetensors->q_head_count / safetensors->kv_head_count;
  size_t start_kv = get_rank_offset(safetensors->kv_head_count, mpi_rank, mpi_size);
  
  size_t start_col = start_kv * heads_per_kv * safetensors->head_dim;
  size_t width = kv_head_to_use * heads_per_kv * safetensors->head_dim;
  if (kv_head_to_use == 0) return;

  for(size_t i=0; i < safetensors->embedding_dim; i++) {
    load_data(
        safetensors->file[tensor->file],
        tensor->offset + (i * mha_out_dim + start_col) * sizeof(uint16_t),
        width * sizeof(uint16_t),
        &weights->mha_out_weight[index * safetensors->embedding_dim * width + i * width]
    );
  }
}

static void load_ffn_norm_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t len = safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->ffn_norm_weight)) {
    UTIL_DIE("unexpected size for ffn norm weight");
  }
  load_data(safetensors->file[tensor->file], tensor->offset, tensor->size, &weights->ffn_norm_weight[index * safetensors->embedding_dim]);
}

static void load_ffn_fc_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t len = safetensors->embedding_dim * safetensors->hidden_dim;
  if (tensor->size != len * sizeof(*weights->ffn_fc_weight)) {
    UTIL_DIE("unexpected size for ffn fc weight");
  }
  
  size_t row_offset = get_rank_offset(safetensors->hidden_dim, mpi_rank, mpi_size);
  
  load_data(
      safetensors->file[tensor->file],
      tensor->offset + (row_offset * safetensors->embedding_dim) * sizeof(uint16_t),
      hidden_to_use * safetensors->embedding_dim * sizeof(uint16_t),
      &weights->ffn_fc_weight[index * hidden_to_use * safetensors->embedding_dim]
  );
}

static void load_ffn_up_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t len = safetensors->embedding_dim * safetensors->hidden_dim;
  if (tensor->size != len * sizeof(*weights->ffn_up_weight)) {
    UTIL_DIE("unexpected size for ffn up weight");
  }
  
  size_t row_offset = get_rank_offset(safetensors->hidden_dim, mpi_rank, mpi_size);
  
  load_data(
      safetensors->file[tensor->file],
      tensor->offset + (row_offset * safetensors->embedding_dim) * sizeof(uint16_t),
      hidden_to_use * safetensors->embedding_dim * sizeof(uint16_t),
      &weights->ffn_up_weight[index * hidden_to_use * safetensors->embedding_dim]
  );
}

static void load_ffn_out_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  size_t len = safetensors->hidden_dim * safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->ffn_out_weight)) {
    UTIL_DIE("unexpected size for ffn out weight");
  }
  
  size_t col_start = get_rank_offset(safetensors->hidden_dim, mpi_rank, mpi_size);

  for(size_t i=0; i < safetensors->embedding_dim; i++) {
    load_data(
        safetensors->file[tensor->file],
        tensor->offset + (i * safetensors->hidden_dim + col_start) * sizeof(uint16_t),
        hidden_to_use * sizeof(uint16_t),
        &weights->ffn_out_weight[index * safetensors->embedding_dim * hidden_to_use + i * hidden_to_use]
    );
  }
}

static void load_out_norm_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    size_t index,
    transformer_weights_t* weights
) {
  if (mpi_rank != 0) return;
  (void)index;
  size_t len = safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->out_norm_weight)) {
    UTIL_DIE("unexpected size for out norm weight");
  }
  load_data(safetensors->file[tensor->file], tensor->offset, tensor->size, weights->out_norm_weight);
}

static void load_out_weight(
    const safetensors_t* safetensors,
    const safetensors_tensor_t* tensor,
    const size_t index,
    transformer_weights_t* weights
) {
  if (mpi_rank != 0) return;
  (void)index;
  size_t len = safetensors->vocabulary_len * safetensors->embedding_dim;
  if (tensor->size != len * sizeof(*weights->out_weight)) {
    UTIL_DIE("unexpected size for out weight");
  }
  load_data(safetensors->file[tensor->file], tensor->offset, tensor->size, weights->out_weight);
}

typedef struct {
  const char* pattern; 
  void (*loader)(      
      const safetensors_t* safetensors,
      const safetensors_tensor_t* tensor,
      size_t index,
      transformer_weights_t* weights
  );
} tensor_load_t;

static bool tensor_load(
    const safetensors_tensor_t* tensor,
    const safetensors_t* safetensors,
    transformer_weights_t* weights
) {
  const tensor_load_t loading_table[] = {
      {SAFETENSORS_PATTERN_EMBEDDING_WEIGHT, load_embedding_weight},
      {SAFETENSORS_PATTERN_MHA_NORM_WEIGHT, load_mha_norm_weight},
      {SAFETENSORS_PATTERN_MHA_Q_WEIGHT, load_mha_q_weight},
      {SAFETENSORS_PATTERN_MHA_K_WEIGHT, load_mha_k_weight},
      {SAFETENSORS_PATTERN_MHA_V_WEIGHT, load_mha_v_weight},
      {SAFETENSORS_PATTERN_MHA_OUT_WEIGHT, load_mha_out_weight},
      {SAFETENSORS_PATTERN_FFN_NORM_WEIGHT, load_ffn_norm_weight},
      {SAFETENSORS_PATTERN_FFN_FC_WEIGHT, load_ffn_fc_weight},
      {SAFETENSORS_PATTERN_FFN_UP_WEIGHT, load_ffn_up_weight},
      {SAFETENSORS_PATTERN_FFN_OUT_WEIGHT, load_ffn_out_weight},
      {SAFETENSORS_PATTERN_OUT_NORM_WEIGHT, load_out_norm_weight},
      {SAFETENSORS_PATTERN_OUT_WEIGHT, load_out_weight}
  };
  size_t route_count = sizeof(loading_table) / sizeof(loading_table[0]);

  for (size_t i = 0; i < route_count; i++) {
    const char* name = tensor->name;
    size_t index = 0; 
    if (match_name(name, loading_table[i].pattern, &index)) {
      loading_table[i].loader(safetensors, tensor, index, weights);
      return true;
    }
  }
  return false;
}

#include <omp.h>
static transformer_weights_t* weights_from_safetensors(safetensors_t* t) {
  transformer_weights_t* w = calloc(1, sizeof(*w));
  if (w == NULL) {
    UTIL_DIE("failed to malloc for transformer_weights_t");
  }
  size_t mem_for_layers = t->layer_count;
  
  // TP CONFIG
  embedding_to_use = t->embedding_dim; // FULL
  hidden_to_use    = get_rank_size(t->hidden_dim, mpi_rank, mpi_size);
  kv_head_to_use   = get_rank_size(t->kv_head_count, mpi_rank, mpi_size);
  
  size_t heads_per_kv = t->q_head_count / t->kv_head_count;
  size_t local_q_heads = kv_head_to_use * heads_per_kv;

  size_t qkv_weight_dim =     t->head_dim * t->embedding_dim; 
  size_t embedding_len  =     t->vocabulary_len * t->embedding_dim;
  size_t mha_out_dim    =     local_q_heads * t->head_dim;
  size_t mha_norm_len   =     mem_for_layers * t->embedding_dim;
  size_t ffn_norm_len   =     mem_for_layers * t->embedding_dim;

  size_t ffn_fc_len     =     mem_for_layers * t->embedding_dim * hidden_to_use;
  size_t ffn_up_len     =     mem_for_layers * t->embedding_dim * hidden_to_use;
  size_t ffn_out_len    =     mem_for_layers * t->embedding_dim * hidden_to_use;

  size_t mha_out_len    =     mem_for_layers * t->embedding_dim * mha_out_dim;
  
  size_t mha_q_len      =     mem_for_layers * local_q_heads * qkv_weight_dim;
  size_t mha_kv_len     =     mem_for_layers * kv_head_to_use * qkv_weight_dim;
  
  size_t out_norm_len   =     t->embedding_dim;
  size_t out_len        =     t->vocabulary_len * t->embedding_dim;

  size_t embedding_size = embedding_len * sizeof(*w->embedding_weight);
  size_t mha_norm_size = mha_norm_len * sizeof(*w->mha_norm_weight);
  size_t mha_q_size = mha_q_len * sizeof(*w->mha_q_weight);
  size_t mha_kv_size = mha_kv_len * sizeof(*w->mha_k_weight);
  size_t mha_out_size = mha_out_len * sizeof(*w->mha_out_weight);
  size_t ffn_norm_size = ffn_norm_len * sizeof(*w->ffn_norm_weight);
  size_t ffn_fc_size = ffn_fc_len * sizeof(*w->ffn_fc_weight);
  size_t fn_up_size = ffn_up_len * sizeof(*w->ffn_up_weight);
  size_t ffn_out_size = ffn_out_len * sizeof(*w->ffn_out_weight);
  size_t out_norm_size = out_norm_len * sizeof(*w->out_norm_weight);
  size_t out_size = out_len * sizeof(*w->out_weight);

  if (mpi_rank == 0) {
    w->embedding_weight = aligned_alloc(UTIL_ALIGNMENT, embedding_size);
  }
  w->mha_norm_weight = aligned_alloc(UTIL_ALIGNMENT, mha_norm_size);
  w->mha_q_weight = aligned_alloc(UTIL_ALIGNMENT, mha_q_size);
  w->mha_k_weight = aligned_alloc(UTIL_ALIGNMENT, mha_kv_size);
  w->mha_v_weight = aligned_alloc(UTIL_ALIGNMENT, mha_kv_size);
  w->mha_out_weight = aligned_alloc(UTIL_ALIGNMENT, mha_out_size);
  w->ffn_norm_weight = aligned_alloc(UTIL_ALIGNMENT, ffn_norm_size);
  if (hidden_to_use > 0) {
    w->ffn_fc_weight = aligned_alloc(UTIL_ALIGNMENT, ffn_fc_size);
    w->ffn_up_weight = aligned_alloc(UTIL_ALIGNMENT, fn_up_size);
    w->ffn_out_weight = aligned_alloc(UTIL_ALIGNMENT, ffn_out_size);
  }
  if (mpi_rank == 0) {
    w->out_norm_weight = aligned_alloc(UTIL_ALIGNMENT, out_norm_size);
  }

  bool is_out_weigth_aliased = safetensors_aliased_out_weight(t);
  if (is_out_weigth_aliased) {
    if (mpi_rank == 0) w->out_weight = w->embedding_weight;
  } else if (mpi_rank == 0) {
    w->out_weight = aligned_alloc(UTIL_ALIGNMENT, out_size);
  }

  if ((!w->embedding_weight && mpi_rank == 0) ||
      !w->mha_norm_weight ||
      (!w->mha_q_weight && kv_head_to_use > 0) ||
      (!w->mha_k_weight && kv_head_to_use > 0) ||
      (!w->mha_v_weight && kv_head_to_use > 0) ||
      (!w->mha_out_weight && kv_head_to_use > 0) ||
      !w->ffn_norm_weight ||
      (!w->ffn_fc_weight && hidden_to_use > 0) ||
      (!w->ffn_up_weight && hidden_to_use > 0) ||
      (!w->ffn_out_weight && hidden_to_use > 0) ||
      (!w->out_norm_weight && mpi_rank == 0) ||
      (!w->out_weight && !is_out_weigth_aliased && mpi_rank == 0)) {
    UTIL_DIE("failed to malloc for weights");
  }

  #pragma omp parallel for
  for (size_t i = 0; i < t->tensor_count; i++) {
    if (!tensor_load(&t->tensor[i], t, w)) {
        fprintf(
            stderr, "[StrasGPT] Warning: unknown tensor %s\n", t->tensor[i].name
        );
      
    }
  }

  return w;
}

transformer_t* transformer_from_safetensors(safetensors_t* safetensors) {
  transformer_t* t = calloc(1, sizeof(*t));
  if (t == NULL) {
    UTIL_DIE("failed to malloc for transformer_t");
  }
  t->config = configuration_from_safetensors(safetensors);
  t->weights = weights_from_safetensors(safetensors);
  t->state = state_from_safetensors(safetensors);
  return t;
}

void transformer_free(transformer_t* transformer) {
  if (!transformer) {
    return;
  }

  transformer_configuration_t* c = transformer->config;
  transformer_weights_t* w = transformer->weights;
  transformer_state_t* s = transformer->state;

  free(w->embedding_weight);
  free(w->mha_norm_weight);
  free(w->mha_q_weight);
  free(w->mha_k_weight);
  free(w->mha_v_weight);
  free(w->mha_out_weight);
  free(w->ffn_norm_weight);
  free(w->ffn_fc_weight);
  free(w->ffn_up_weight);
  free(w->ffn_out_weight);
  free(w->out_norm_weight);
  if (!c->aliased_out_weight) {
    free(w->out_weight);
  }
  free(w);

  free(s->embedding);
  free(s->mha_norm);
  free(s->mha_q);
  free(s->mha_score);
  free(s->mha_att);
  free(s->mha_out);
  free(s->ffn_norm);
  free(s->ffn_fc);
  free(s->ffn_up);
  free(s->ffn_out);
  free(s->logits);
  free(s->k_cache);
  free(s->v_cache);
  free(s->rope_cos_sin);
  free(s);

  free(c);

  free(transformer);
}

void transformer_print(FILE* f, const transformer_t* transformer) {
  if(mpi_rank != 0)
    return;
  if (!transformer) {
    fprintf(f, "transformer: NULL\n");
    return;
  }
  bool c_matrix = false;
  
  transformer_configuration_t* c = transformer->config;
  fprintf(f, "Transformer:\n");
  fprintf(f, "- Configuration:\n");
  fprintf(f, "--- embedding_dim:      %zu\n", c->embedding_dim);
  fprintf(f, "--- head_dim:           %zu\n", c->head_dim);
  fprintf(f, "--- hidden_dim:         %zu(/%zu)\n",hidden_to_use, c->hidden_dim);
  fprintf(f, "--- layer_count:        %zu\n",c->layer_count);
  fprintf(f, "--- q_head_count:       %zu\n", c->q_head_count);
  fprintf(f, "--- kv_head_count:      %zu(/%zu)\n", kv_head_to_use,c->kv_head_count);
  fprintf(f, "--- vocabulary_len:     %zu\n", c->vocabulary_len);
  fprintf(f, "--- context_len:        %zu\n", c->context_len);
  fprintf(f, "--- rope_theta:         %.1f\n", c->rope_theta);
  char* aliased_out = c->aliased_out_weight ? "true" : "false";
  fprintf(f, "--- aliased_out_weight: %s\n", aliased_out);
  size_t qkv_weight_dim = c->head_dim * c->embedding_dim;

  size_t embedding_len = c->vocabulary_len * c->embedding_dim;
  size_t mha_norm_len = c->layer_count * c->embedding_dim;
  size_t mha_q_len = c->layer_count * c->q_head_count * qkv_weight_dim;
  size_t mha_kv_len = c->layer_count * c->kv_head_count * qkv_weight_dim;
  size_t mha_out_dim = c->q_head_count * c->head_dim;
  size_t mha_out_len = c->layer_count * c->embedding_dim * mha_out_dim;
  size_t ffn_norm_len = c->layer_count * c->embedding_dim;
  size_t ffn_fc_len = c->layer_count * c->embedding_dim * c->hidden_dim;
  size_t ffn_up_len = c->layer_count * c->embedding_dim * c->hidden_dim;
  size_t ffn_out_len = c->layer_count * c->hidden_dim * c->embedding_dim;
  size_t out_norm_len = c->embedding_dim;
  size_t out_len = c->vocabulary_len * c->embedding_dim;

  transformer_weights_t* w = transformer->weights;
  double gb = 1024 * 1024 * 1024;
  double embedding_gb = (embedding_len * sizeof(*w->embedding_weight)) / gb;
  double mha_norm_gb = (mha_norm_len * sizeof(*w->mha_norm_weight)) / gb;
  double mha_q_gb = (mha_q_len * sizeof(*w->mha_q_weight)) / gb;
  double mha_k_gb = (mha_kv_len * sizeof(*w->mha_k_weight)) / gb;
  double mha_v_gb = (mha_kv_len * sizeof(*w->mha_v_weight)) / gb;
  double mha_out_gb = (mha_out_len * sizeof(*w->mha_out_weight)) / gb;
  double ffn_norm_gb = (ffn_norm_len * sizeof(*w->ffn_norm_weight)) / gb;
  double ffn_fc_gb = (ffn_fc_len * sizeof(*w->ffn_fc_weight)) / gb;
  double ffn_up_gb = (ffn_up_len * sizeof(*w->ffn_up_weight)) / gb;
  double ffn_out_gb = (ffn_out_len * sizeof(*w->ffn_out_weight)) / gb;
  double out_norm_gb = (out_norm_len * sizeof(*w->out_norm_weight)) / gb;
  double out_gb =
      c->aliased_out_weight ? 0 : (out_len * sizeof(*w->out_weight)) / gb;

  double total_gb = embedding_gb + mha_norm_gb + mha_q_gb + mha_k_gb +
                    mha_v_gb + mha_out_gb + ffn_norm_gb + ffn_fc_gb +
                    ffn_up_gb + ffn_out_gb + out_norm_gb + out_gb;

  fprintf(f, "- Weights (%.2f GB):\n", total_gb);
  char s[SAFETENSORS_MAX_STRING];
  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "embedding", embedding_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, embedding_len, 3, w->embedding_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "mha_norm", mha_norm_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, mha_norm_len, 3, w->mha_norm_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "mha_q", mha_q_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, mha_q_len, 3, w->mha_q_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "mha_k", mha_k_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, mha_kv_len, 3, w->mha_k_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "mha_v", mha_v_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, mha_kv_len, 3, w->mha_k_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "mha_out", mha_out_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, mha_out_len, 3, w->mha_out_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "ffn_norm", ffn_norm_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, ffn_norm_len, 3, w->ffn_norm_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "ffn_fc", ffn_fc_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, ffn_fc_len, 3, w->ffn_fc_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "ffn_up", ffn_up_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, ffn_up_len, 3, w->ffn_up_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "ffn_out", ffn_out_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, ffn_out_len, 3, w->ffn_out_weight);

  snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "out_norm", out_norm_gb);
  if(c_matrix)
  util_matrix_summary(s, 1, out_norm_len, 3, w->out_norm_weight);

  if (c->aliased_out_weight) {
    fprintf(f, "--- %9s (%7.4f GB): alias to embedding\n", "out", 0.);
  } else {
    snprintf(s, sizeof(s), "--- %9s (%7.4f GB)", "out", out_gb);
    if(c_matrix)
    util_matrix_summary(s, 1, out_len, 3, w->out_weight);
  }
}

float* transformer_logits_malloc(
    transformer_t* transformer, size_t logits_count, size_t* vocabulary_len
) {
  if (!transformer || !vocabulary_len) {
    return NULL;
  }

  *vocabulary_len = transformer->config->vocabulary_len;
  size_t len = logits_count * (*vocabulary_len);
  float* logits = malloc(len * sizeof(*logits));
  if (logits == NULL) {
    UTIL_DIE("failed to malloc for logits");
  }
  return logits;
}

int iamhost = -1;
int curhost = -1;

static void transformer_predict_chunk(
    size_t token_count,
    int* token,
    size_t vocabulary_len,
    size_t context_len,
    size_t layer_count,
    size_t q_head_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t embedding_dim,
    size_t head_dim,
    size_t hidden_dim,
    float epsilon,
    uint16_t embedding_weight[restrict vocabulary_len][embedding_dim],
    uint16_t mha_norm_weight[restrict layer_count*2][embedding_dim],
    uint16_t mha_q_weight[restrict layer_count*2][kv_head_to_use]
                         [q_head_per_kv_head_count][head_dim][embedding_dim],
    uint16_t mha_k_weight[restrict layer_count*2][kv_head_to_use][head_dim]
                         [embedding_dim],
    uint16_t mha_v_weight[restrict layer_count*2][kv_head_to_use][head_dim]
                         [embedding_dim],
    uint16_t mha_out_weight[restrict layer_count*2][embedding_dim]
                           [kv_head_to_use * q_head_per_kv_head_count * head_dim],
    uint16_t ffn_norm_weight[restrict layer_count*2][embedding_dim],
    uint16_t ffn_fc_weight[restrict layer_count*2][hidden_to_use][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count*2][hidden_to_use][embedding_dim],
    uint16_t ffn_out_weight[restrict layer_count*2][embedding_dim][hidden_to_use],
    uint16_t out_norm_weight[restrict embedding_dim],
    uint16_t out_weight[restrict vocabulary_len][embedding_dim],
    float embedding[restrict CHUNK_LEN][embedding_dim],
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    float mha_q[restrict kv_head_to_use][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    float mha_score[restrict kv_head_to_use][q_head_per_kv_head_count]
                   [CHUNK_LEN][context_len],
    float mha_att[restrict CHUNK_LEN][kv_head_to_use]
                 [q_head_per_kv_head_count][head_dim],
    float mha_out[restrict CHUNK_LEN][embedding_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_to_use],
    float ffn_up[restrict CHUNK_LEN][hidden_to_use],
    float ffn_out[restrict CHUNK_LEN][embedding_dim],
    size_t cached_count,
    float k_cache[restrict layer_count*2][kv_head_to_use][context_len][head_dim],
    float v_cache[restrict layer_count*2][kv_head_to_use][context_len][head_dim],
    float rope_cos_sin[restrict context_len][head_dim],
    size_t logits_count,
    float logits[restrict CHUNK_LEN][vocabulary_len]
) {
    // On prends directement les variables globales correspondante
    // correctement calculé pour le TP
  (void)layer_count;
  (void)hidden_dim;
  (void)kv_head_count;
  (void)q_head_count;
  long start = 0;
  if(mpi_rank == 0){
    
    init_embedding(
        token,
        embedding_dim,
        token_count,
        vocabulary_len,
        embedding,
        embedding_weight
    );
  }
    MPI_Bcast(embedding, token_count*embedding_dim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    iamhost = 1;    
    for (int l = 0; (size_t)l < layer_count;l++) {
      rmsnorm( 
        token_count,
        embedding_dim,
        mha_norm,
        embedding,
        mha_norm_weight[l],
        epsilon
      );

      start = time_in_ms();
      if (kv_head_to_use > 0) {
      calcul_mha_q(
        l,
        layer_count,
        kv_head_to_use,
        q_head_per_kv_head_count,
        token_count,
        head_dim,
        embedding_dim,
        mha_norm,
        mha_q,
        mha_q_weight
      );
      qmatmult += time_in_ms()-start;
      }
      
      start = time_in_ms();
      if (kv_head_to_use > 0) {
      calcul_k_cache(
        l,
        layer_count,
        kv_head_to_use,
        context_len,
        token_count,
        head_dim,
        cached_count,
        embedding_dim,
        k_cache,
        mha_norm,
        mha_k_weight
      );
      kmatmul += time_in_ms()-start;
      }

      start = time_in_ms();
      if (kv_head_to_use > 0) {
      calcul_v_cache(
        l,
        layer_count,
        kv_head_to_use,
        context_len,
        token_count,
        head_dim,
        cached_count,
        embedding_dim,
        v_cache,
        mha_norm,
        mha_v_weight
      );
      vmatmul += time_in_ms()- start;
      }
      
      if (kv_head_to_use > 0) {
        start = time_in_ms();
        calcul_ropeq_mha_q(kv_head_to_use, context_len, q_head_per_kv_head_count, token_count, head_dim, cached_count, mha_q, rope_cos_sin);
        ropeq += time_in_ms() - start;
        start = time_in_ms();
        calcul_rope_K(l, layer_count, kv_head_to_use, context_len, token_count, head_dim, cached_count, k_cache, rope_cos_sin);
        ropek+= time_in_ms() - start;
        start= time_in_ms();
        calcul_multihead_attention(l, layer_count, kv_head_to_use, context_len, q_head_per_kv_head_count, token_count, head_dim, cached_count, mha_score, mha_q, k_cache, v_cache, mha_att);
        allqhead += time_in_ms()- start;
      }
      
      memset(mha_out, 0, token_count * embedding_dim * sizeof(float));
      start = time_in_ms();
      size_t local_q_head_count = kv_head_to_use * q_head_per_kv_head_count;
      if (kv_head_to_use > 0) {
        calcul_mha_out(l, layer_count, kv_head_to_use, q_head_per_kv_head_count, token_count, embedding_dim, local_q_head_count, head_dim, mha_out, mha_out_weight, mha_att);
      }
      finalmatmul += time_in_ms()- start;
      
      // AllReduce après Attention
      start= time_in_ms();
      MPI_Allreduce(MPI_IN_PLACE, mha_out, token_count * embedding_dim, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
      calcul_residual_connection(token_count, embedding_dim, embedding, mha_out);
      residual += time_in_ms() - start;
      
      rmsnorm(
        token_count,
        embedding_dim,
        ffn_norm,
        embedding,
        ffn_norm_weight[l],
        epsilon
      );
      
      start =  time_in_ms();
      if (hidden_to_use > 0) {
        calcul_ff_up_nc(
            l, layer_count, token_count, hidden_to_use, embedding_dim, 
            ffn_up, ffn_norm,
            ffn_up_weight,ffn_fc,ffn_fc_weight
          );
      }
      ffnup += time_in_ms()-start;
      
      memset(ffn_out, 0, token_count * embedding_dim * sizeof(float));
      start= time_in_ms();
      if (hidden_to_use > 0) {
      calcul_swiglu(
        l,
        layer_count,
        token_count,
        hidden_to_use,
        embedding_dim,
        ffn_out,
        ffn_fc,
        ffn_up,
        ffn_out_weight,
        embedding
      );
      }
      
      // AllReduce après FFN
      MPI_Allreduce(MPI_IN_PLACE, ffn_out, token_count * embedding_dim, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
      #pragma omp parallel for collapse(2) schedule(static)
      for (size_t t = 0; t < token_count; t++) {
        for (size_t e = 0; e < embedding_dim; e++) {  
          embedding[t][e] += ffn_out[t][e];
        }
      }
      swiglu += time_in_ms()-start;
    }
  
      
  start= time_in_ms();
  if (mpi_rank == 0) {
      fin_chunk(token_count, embedding_dim, epsilon, logits_count, vocabulary_len, embedding, out_norm_weight, out_weight, logits);
      classifierlogits += time_in_ms()-start;
  }

  // On diffuse les logits du chef (0) vers les ouvriers
  // MPI_Bcast(logits, logits_count * vocabulary_len, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void transformer_predict(
    transformer_t* transformer,
    size_t token_count,
    int* token,
    size_t logits_count,
    float* logits
) {
  if (!transformer || !logits || token_count == 0 || logits_count == 0) {
    return;
  }

  transformer_configuration_t* c = transformer->config;
  transformer_weights_t* w = transformer->weights;
  transformer_state_t* s = transformer->state;

  if (token_count + s->cached_count > c->context_len) {
    UTIL_DIE("context length exhausted");
  }
  size_t vocabulary_len = c->vocabulary_len;
  size_t context_len = c->context_len;
  size_t layer_count = c->layer_count;
  size_t q_head_count = c->q_head_count;
  size_t kv_head_count = c->kv_head_count;
  size_t q_head_per_kv_head_count = q_head_count / kv_head_count;
  size_t embedding_dim = embedding_to_use;
  size_t head_dim = c->head_dim;
  // Non utilisé, on prends directement hidden_to_use
  //size_t hidden_dim = c->hidden_dim;

  if (logits_count > token_count) {
    logits_count = token_count;
  }
  
  size_t logits_start = token_count - logits_count;
  for (size_t t = 0; t < token_count; t += CHUNK_LEN) {
    size_t chunk_token_count =
        UTIL_MIN(CHUNK_LEN, token_count - t);

    int* chunk_token = token + t;

    size_t compute_start_pos = UTIL_MAX(t, logits_start);
    size_t compute_end_pos = UTIL_MIN(t + chunk_token_count, token_count);
    size_t chunk_logits_count = compute_end_pos - compute_start_pos;
    if (compute_start_pos >= compute_end_pos) {
      chunk_logits_count = 0;
    }

    size_t chunk_logits_row_offset = compute_start_pos - logits_start;

    float* chunk_logits = logits + chunk_logits_row_offset * vocabulary_len;
    
    transformer_predict_chunk(
        chunk_token_count,
        chunk_token,

        vocabulary_len,
        context_len,
        layer_count,
        q_head_count,
        kv_head_count,
        q_head_per_kv_head_count,
        embedding_dim,
        head_dim,
        hidden_to_use,
        1e-5f,

        (uint16_t (*)[embedding_dim])w->embedding_weight,
        (uint16_t (*)[embedding_dim])w->mha_norm_weight,
        (uint16_t (*)[kv_head_to_use][q_head_per_kv_head_count][head_dim]
                     [embedding_dim])w->mha_q_weight,
        (uint16_t (*)[kv_head_to_use][head_dim][embedding_dim])w->mha_k_weight,
        (uint16_t (*)[kv_head_to_use][head_dim][embedding_dim])w->mha_v_weight,
        (uint16_t (*)[embedding_dim][kv_head_to_use * q_head_per_kv_head_count * head_dim])w->mha_out_weight,
        (uint16_t (*)[embedding_dim])w->ffn_norm_weight,
        (uint16_t (*)[hidden_to_use][embedding_dim])w->ffn_fc_weight,
        (uint16_t (*)[hidden_to_use][embedding_dim])w->ffn_up_weight,
        (uint16_t (*)[embedding_dim][hidden_to_use])w->ffn_out_weight,
        (uint16_t(*))w->out_norm_weight,
        (uint16_t (*)[embedding_dim])w->out_weight,

        (float (*)[embedding_dim])s->embedding,
        (float (*)[embedding_dim])s->mha_norm,
        (float (*)[q_head_per_kv_head_count][CHUNK_LEN]
                  [head_dim])s->mha_q,
        (float (*)[q_head_per_kv_head_count][context_len][context_len])
            s->mha_score,
        (float (*)[kv_head_to_use][q_head_per_kv_head_count][head_dim])
            s->mha_att,
        (float (*)[embedding_dim])s->mha_out,
        (float (*)[embedding_dim])s->ffn_norm,
        (float (*)[hidden_to_use])s->ffn_fc,
        (float (*)[hidden_to_use])s->ffn_up,
        (float (*)[embedding_dim])s->ffn_out,
        s->cached_count,
        (float (*)[kv_head_to_use][context_len][head_dim])s->k_cache,
        (float (*)[kv_head_to_use][context_len][head_dim])s->v_cache,
        (float (*)[head_dim])s->rope_cos_sin,

        chunk_logits_count,
        (float (*)[vocabulary_len])chunk_logits
    );

    s->cached_count += chunk_token_count;
  }
  mpi_reduce_timers();
}

#endif