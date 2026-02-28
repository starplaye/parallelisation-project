#include "transformer.h"
#include "transformer_predict_split.h"
#include "mpi_aligner.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
// #define SHARE_LAYER_WORK

#define HOST_ONLY ;;//{if(!iamhost)return;}

#ifdef PARALLEL
#include "omp.h"
MPIC_split * MPI_COMM_SUBWORLD = NULL;
extern int iamhost;
extern int curhost;
extern int mpi_rank;
extern int mpi_size;
extern size_t CHUNK_LEN;
#ifdef OMP_V2
#define OMP_V2_V3_V4
#elif OMP_V3
#define OMP_V2_V3_V4
#elif OMP_V4
#define OMP_V2_V3_V4
#endif

#ifdef OMP_V2_V3_V4
#include <time.h>


// static long time_in_ms(void) {
//   struct timespec time;
//   clock_gettime(CLOCK_REALTIME, &time);
//   return time.tv_sec * 1000 + time.tv_nsec / 1000000;
// }


// Softmax operation on rows of x:
// converts a vector of real numbers into a probability distribution
// where each value is in the range ]0, 1[ and the sum is 1, such that
// larger input values correspond to larger output probabilities.
static inline void softmax(
    size_t sequence_len,
    size_t past,
    size_t context_len,
    float x[sequence_len][context_len]
) {
// #pragma omp for
//   #pragma omp taskloop
  for (size_t i = 0; i < sequence_len; i++) {
    // Find max value (for numerical stability)
    float max_val = x[i][0];
    for (size_t j = 1; j < past + i + 1; j++) {
      if (x[i][j] > max_val) {
        max_val = x[i][j];
      }
    }
    // Exp and sum
    float sum = 0.0f;
    // #pragma omp parallel for reduction(+ : sum) shared(x) 
    #pragma omp simd
    for (size_t j = 0; j < past + i + 1; j++) {
      x[i][j] = expf(x[i][j] - max_val);
      sum += x[i][j];
    }
    // Normalize
    #pragma omp simd
    for (size_t j = 0; j < past + i + 1; j++) {
      x[i][j] /= sum;
    }
  }
}


// RMSNorm (Root Mean Square Normalization) + scaling operation
// y = (x / sqrt(mean(x**2) + epsilon)) * w
inline void rmsnorm(
    size_t sequence_len,
    size_t embedding_dim,
    float y[sequence_len][embedding_dim],
    float x[sequence_len][embedding_dim],
    uint16_t w[embedding_dim],
    float epsilon
) {
    #pragma omp parallel for
    for (size_t i = 0; i < sequence_len; i++) {
      // Calculate sum of squares
      float ss = 0.0f;
      #pragma omp simd reduction(+:ss)
      for (size_t j = 0; j < embedding_dim; j++) {
        ss += x[i][j] * x[i][j];
      }
      ss /= embedding_dim;
      ss += epsilon;
      ss = 1.0f / sqrtf(ss);
    // Normalize and scale
      #pragma omp simd
      for (size_t j = 0; j < embedding_dim; j++) {
        y[i][j] = util_bf16_to_f32(w[j]) * (ss * x[i][j]);
      }
    }
}




/**
 *  -------------------------------
 * 
 *    FONCTIONS CALCULS 
 */


void init_embedding(
    int* token,
    size_t embedding_dim,
    size_t token_count,
    size_t vocabulary_len,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    uint16_t embedding_weight[restrict vocabulary_len][embedding_dim]
) {
<<<<<<< HEAD
  
  #pragma omp parallel for simd collapse(2) schedule(static)
  for (size_t t = 0; t < token_count; t++) {
    for (size_t e = 0; e < embedding_dim; e++) {
      embedding[t][e] = util_bf16_to_f32(embedding_weight[token[t]][e]);
=======
    if (token_count == 1) {
        // FAST PATH
        int tok = token[0];
        #pragma omp parallel for simd schedule(static) aligned(embedding: 32)
        for (size_t e = 0; e < embedding_dim; e++) {
            embedding[0][e] = util_bf16_to_f32(embedding_weight[tok][e]);
        }
    } else {
        // PREFILL PATH
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t t = 0; t < token_count; t++) {
            for (size_t e = 0; e < embedding_dim; e++) {
                embedding[t][e] = util_bf16_to_f32(embedding_weight[token[t]][e]);
            }
        }
>>>>>>> 4c8f013 (stable result and 300 tks/s)
    }
}

void fin_chunk(
    size_t token_count,
    size_t embedding_dim,
    size_t epsilon,
    size_t logits_count,
    size_t vocabulary_len,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    uint16_t out_norm_weight[restrict embedding_dim],
    uint16_t out_weight[restrict vocabulary_len][embedding_dim],
    float logits[restrict CHUNK_LEN][vocabulary_len]
) {
<<<<<<< HEAD
//   #pragma omp parallel
//   {
    
    // #pragma omp single
    rmsnorm(
        token_count, embedding_dim, embedding, embedding, out_norm_weight, epsilon
    );
    // #pragma omp barrier
    #pragma omp parallel for simd collapse(2) schedule(static)
    for (size_t l = 0; l < logits_count; l++) {
        // #pragma omp simd
        for (size_t v = 0; v < vocabulary_len; v++) {
=======
  rmsnorm(
    token_count, embedding_dim, embedding, embedding, out_norm_weight, epsilon
  );
  if(logits_count > 1){

    #pragma omp parallel
    {
    #pragma omp for simd collapse(2) schedule(static)
    for (size_t v = 0; v < vocabulary_len; v++) {
      for (size_t l = 0; l < logits_count; l++) {
>>>>>>> 4c8f013 (stable result and 300 tks/s)
            logits[l][v] =
            dot(embedding_dim,
              embedding[l + token_count - logits_count],
              out_weight[v]);
            }
          }
        }
    }
    else {

    #pragma omp parallel
    {
    #pragma omp for simd collapse(2) schedule(static)
    for (size_t v = 0; v < vocabulary_len; v++) {
      for (size_t l = 0; l < logits_count; l++) {
            logits[l][v] =
            dot(embedding_dim,
              embedding[l + token_count - logits_count],
              out_weight[v]);
            }
          }
        }
    // }
}
inline void calcul_qkv_merged(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t embedding_dim,
    size_t context_len,
    size_t cached_count,
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count][CHUNK_LEN][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    uint16_t mha_q_weight[restrict layer_count][kv_head_count][q_head_per_kv_head_count][head_dim][embedding_dim],
    uint16_t mha_k_weight[restrict layer_count][kv_head_count][head_dim][embedding_dim],
    uint16_t mha_v_weight[restrict layer_count][kv_head_count][head_dim][embedding_dim]
) {
    HOST_ONLY

    #pragma omp parallel
    {
<<<<<<< HEAD
        // calcul_mha_q
        #pragma omp for simd collapse(3) nowait schedule(static)
=======
        if (token_count == 1) {
            // --- FAST PATH (Decode) ---
            // Q: Collapse K et Q. Pas de boucle T.
            #pragma omp for collapse(2) nowait schedule(static)
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
                    // Vectorisation implicite dans dot, écriture contiguë h
                    #pragma omp simd
                    for (size_t h = 0; h < head_dim; h++) {
                        mha_q[k][q][0][h] = dot(embedding_dim, mha_norm[0], mha_q_weight[l][k][q][h]);
                    }
                }
            }

            // K: Simple boucle K
            #pragma omp for schedule(static) nowait
            for (size_t k = 0; k < kv_head_count; k++) {
                #pragma omp simd
                for (size_t h = 0; h < head_dim; h++) {
                    k_cache[l][k][cached_count][h] = dot(embedding_dim, mha_norm[0], mha_k_weight[l][k][h]);
                }
            }

            // V: Simple boucle K
            #pragma omp for schedule(static) nowait
            for (size_t k = 0; k < kv_head_count; k++) {
                    #pragma omp simd
                for (size_t h = 0; h < head_dim; h++) {
                    v_cache[l][k][cached_count][h] = dot(embedding_dim, mha_norm[0], mha_v_weight[l][k][h]);
                }
            }
        } 
        else {
            // --- SLOW PATH (Prefill) ---
            // Q
            #pragma omp for collapse(3) nowait schedule(static)
>>>>>>> 4c8f013 (stable result and 300 tks/s)
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
                    for (size_t t = 0; t < token_count; t++) {
                        #pragma omp simd
                        for (size_t h = 0; h < head_dim; h++) {
                            mha_q[k][q][t][h] = dot(embedding_dim, mha_norm[t], mha_q_weight[l][k][q][h]);
                        }
                    }
                }
            }
<<<<<<< HEAD

        // calcul_k_cache
        #pragma omp for simd collapse(2) nowait schedule(static)
        for (size_t k = 0; k < kv_head_count; k++) {
            for (size_t t = 0; t < token_count; t++) {
                for (size_t h = 0; h < head_dim; h++) {
                    k_cache[l][k][cached_count + t][h] = dot(embedding_dim, mha_norm[t], mha_k_weight[l][k][h]);
                }
            }
        }
        // calcul_v_cache
        #pragma omp for simd collapse(2) nowait schedule(static)
        for (size_t k = 0; k < kv_head_count; k++) {
            for (size_t t = 0; t < token_count; t++) {
                for (size_t h = 0; h < head_dim; h++) {
                    v_cache[l][k][cached_count + t][h] = dot(embedding_dim, mha_norm[t], mha_v_weight[l][k][h]);
                }
            }
        }
        
=======
            // K
            #pragma omp for collapse(2) nowait schedule(static)
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t t = 0; t < token_count; t++) {
                    #pragma omp simd
                    for (size_t h = 0; h < head_dim; h++) {
                        k_cache[l][k][cached_count + t][h] = dot(embedding_dim, mha_norm[t], mha_k_weight[l][k][h]);
                    }
                }
            }
            // V
            #pragma omp for collapse(2) nowait schedule(static)
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t t = 0; t < token_count; t++) {
                    #pragma omp simd
                    for (size_t h = 0; h < head_dim; h++) {
                        v_cache[l][k][cached_count + t][h] = dot(embedding_dim, mha_norm[t], mha_v_weight[l][k][h]);
                    }
                }
            }
        }
>>>>>>> 4c8f013 (stable result and 300 tks/s)
    }
}

inline void calcul_mha_q(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t embedding_dim,
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    uint16_t mha_q_weight[restrict layer_count][kv_head_count]
                         [q_head_per_kv_head_count][head_dim][embedding_dim]
) {
  HOST_ONLY
  #ifdef SHARE_LAYER_WORK_DEACTIVATED
  // if(iamhost)
  //   printf("[%d] tosend : %d", mpi_rank, embedding_dim*head_dim*kv_head_count*q_head_per_kv_head_count);
  deb(printf("[%d] HOST FOR MHAQ: %d ---> layer:%d\n", mpi_rank, curhost,l));
  void * recvbuff = (iamhost) ? MPI_IN_PLACE : mha_q_weight[l];
  MPI_Bcast(mha_norm,CHUNK_LEN*embedding_dim,MPI_FLOAT,curhost,MPI_COMM_WORLD);
  // printf("[%d] %X | %X || %d\n", mpi_rank, recvbuff,mha_q_weight[l],l);
  svo_result splitinfos = ScatterV_overhead(mha_q_weight[l],recvbuff,kv_head_count,embedding_dim*head_dim*q_head_per_kv_head_count, curhost,sizeof(uint16_t), MPI_UINT16_T);
  // printf("[%d] Totaled should be :%d\n",mpi_rank,kv_head_count*q_head_per_kv_head_count*head_dim*embedding_dim);
  // #pragma omp parallel for collapse(3) schedule(static, 256) shared(mha_q,mha_q_weight,mha_norm) 
  for(size_t k = 0; k < splitinfos.count; k++){
    for(size_t q = 0; q < q_head_per_kv_head_count; q++)
    for (size_t t = 0; t < token_count; t++) {
      for (size_t h = 0; h < head_dim; h++) {
        mha_q[k][q][t][h] =
            dot(embedding_dim, mha_norm[t], mha_q_weight[l][k][q][h]);
      }
    }
  }
  // if(iamhost)
  deb(printf("[%d] Totaled should li:%ld element_size:%ld\n[%d] I have to send : %ld for a %ld size\n",mpi_rank,kv_head_count, token_count*head_dim*q_head_per_kv_head_count,mpi_rank,splitinfos.count,splitinfos.count*head_dim*token_count));
  void * sendbuff = (iamhost) ? MPI_IN_PLACE : mha_q;
  GatherV_overhead(sendbuff, mha_q, kv_head_count,head_dim*token_count*q_head_per_kv_head_count, curhost, MPI_FLOAT);
  #else
  #pragma omp parallel for collapse(4) //schedule(static, 1024) shared(mha_q_weight,mha_norm,mha_q) 
  for (size_t k = 0; k < kv_head_count; k++) {
      for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
          for (size_t t = 0; t < token_count; t++) {
        for (size_t h = 0; h < head_dim; h++) {
          mha_q[k][q][t][h] =
              dot(embedding_dim, mha_norm[t], mha_q_weight[l][k][q][h]);
        }
      }
    }
  }
  #endif
}

inline void calcul_k_cache(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    size_t embedding_dim,
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_k_weight[restrict layer_count][kv_head_count][head_dim]
                         [embedding_dim]
) {
  HOST_ONLY
  #pragma omp parallel for simd collapse(3) //schedule(static) shared(k_cache,mha_norm,mha_k_weight) 
  for (size_t k = 0; k < kv_head_count; k++) {
    for (size_t t = 0; t < token_count; t++) {
      for (size_t h = 0; h < head_dim; h++) {
        k_cache[l][k][cached_count + t][h] =
            dot(embedding_dim, mha_norm[t], mha_k_weight[l][k][h]);
      }
    }
  }
}

inline void calcul_v_cache(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    size_t embedding_dim,
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_v_weight[restrict layer_count][kv_head_count][head_dim]
                         [embedding_dim]
) {
  HOST_ONLY


  #pragma omp parallel for simd collapse(3)// schedule(static) shared(v_cache,mha_v_weight,mha_norm) 
  for (size_t k = 0; k < kv_head_count; k++) {
    for (size_t t = 0; t < token_count; t++) {
      for (size_t h = 0; h < head_dim; h++) {
        v_cache[l][k][cached_count + t][h] =
            dot(embedding_dim, mha_norm[t], mha_v_weight[l][k][h]);
      }
    }
  }
}
inline void calcul_ropeq_mha_q_rope_K_merged(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count][CHUNK_LEN][head_dim],
    float rope_cos_sin[restrict context_len][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim]
) {
    HOST_ONLY
    #pragma omp parallel
    {
<<<<<<< HEAD
        
        #pragma omp  for simd collapse(3) nowait// schedule(static) shared(mha_q, rope_cos_sin)
        for (size_t k = 0; k < kv_head_count; k++) {
            for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
=======
        if (token_count == 1) {
            // FAST PATH
            #pragma omp for collapse(2) nowait
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
                    // Pas de boucle T, accès direct [0]
                    #pragma omp simd aligned(mha_q, rope_cos_sin: 32)
                    for (size_t h = 0; h < head_dim; h += 2) {
                        float fr = rope_cos_sin[cached_count][h + 0];
                        float fi = rope_cos_sin[cached_count][h + 1];
                        float v0 = mha_q[k][q][0][h + 0];
                        float v1 = mha_q[k][q][0][h + 1];
                        mha_q[k][q][0][h + 0] = v0 * fr - v1 * fi;
                        mha_q[k][q][0][h + 1] = v0 * fi + v1 * fr;
                    }
                }
            }
            #pragma omp for schedule(static)
            for (size_t k = 0; k < kv_head_count; k++) {
                // Pas de boucle T, accès direct [cached_count]
                #pragma omp simd aligned(k_cache, rope_cos_sin: 32)
                for (size_t h = 0; h < head_dim; h += 2) {
                    float fr = rope_cos_sin[cached_count][h + 0];
                    float fi = rope_cos_sin[cached_count][h + 1];
                    float v0 = k_cache[l][k][cached_count][h + 0];
                    float v1 = k_cache[l][k][cached_count][h + 1];
                    k_cache[l][k][cached_count][h + 0] = v0 * fr - v1 * fi;
                    k_cache[l][k][cached_count][h + 1] = v0 * fi + v1 * fr;
                }
            }
        } else {
            // PREFILL PATH
            #pragma omp for collapse(3) nowait
            for (size_t k = 0; k < kv_head_count; k++) {
                for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
                    for (size_t t = 0; t < token_count; t++) {
                        #pragma omp simd
                        for (size_t h = 0; h < head_dim; h += 2) {
                            float fr = rope_cos_sin[cached_count + t][h + 0];
                            float fi = rope_cos_sin[cached_count + t][h + 1];
                            float v0 = mha_q[k][q][t][h + 0];
                            float v1 = mha_q[k][q][t][h + 1];
                            mha_q[k][q][t][h + 0] = v0 * fr - v1 * fi;
                            mha_q[k][q][t][h + 1] = v0 * fi + v1 * fr;
                        }
                    }
                }
            }
            #pragma omp for collapse(2)
            for (size_t k = 0; k < kv_head_count; k++) {
>>>>>>> 4c8f013 (stable result and 300 tks/s)
                for (size_t t = 0; t < token_count; t++) {
                    for (size_t h = 0; h < head_dim; h += 2) {
                        float fr = rope_cos_sin[cached_count + t][h + 0];
                        float fi = rope_cos_sin[cached_count + t][h + 1];
                        float v0 = k_cache[l][k][cached_count + t][h + 0];
                        float v1 = k_cache[l][k][cached_count + t][h + 1];
                        k_cache[l][k][cached_count + t][h + 0] = v0 * fr - v1 * fi;
                        k_cache[l][k][cached_count + t][h + 1] = v0 * fi + v1 * fr;
                    }
                }
            }
        }
<<<<<<< HEAD
        #pragma omp  for simd collapse(2) //schedule(static) shared(k_cache,rope_cos_sin)
        for (size_t k = 0; k < kv_head_count; k++) {
            for (size_t t = 0; t < token_count; t++) {
                for (size_t h = 0; h < head_dim; h += 2) {
                    float fr = rope_cos_sin[cached_count + t][h + 0];
                    float fi = rope_cos_sin[cached_count + t][h + 1];
                    float v0 = k_cache[l][k][cached_count + t][h + 0];
                    float v1 = k_cache[l][k][cached_count + t][h + 1];
                    k_cache[l][k][cached_count + t][h + 0] = v0 * fr - v1 * fi;
                    k_cache[l][k][cached_count + t][h + 1] = v0 * fi + v1 * fr;
                }
            }
        }
=======
>>>>>>> 4c8f013 (stable result and 300 tks/s)
    }
}

inline void calcul_ropeq_mha_q(
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    float rope_cos_sin[restrict context_len][head_dim]
) {
  HOST_ONLY
  #pragma omp parallel for simd collapse(3)// schedule(static) shared(mha_q, rope_cos_sin) 
  for (size_t k = 0; k < kv_head_count; k++) {
    for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
      for (size_t t = 0; t < token_count; t++) {
        // #pragma omp simd
        for (size_t h = 0; h < head_dim; h += 2) {
          float fr = rope_cos_sin[cached_count + t][h + 0];
          float fi = rope_cos_sin[cached_count + t][h + 1];
          float v0 = mha_q[k][q][t][h + 0];
          float v1 = mha_q[k][q][t][h + 1];
          mha_q[k][q][t][h + 0] = v0 * fr - v1 * fi;
          mha_q[k][q][t][h + 1] = v0 * fi + v1 * fr;
        }
      }
    }
  }
}

inline void calcul_rope_K(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float rope_cos_sin[restrict context_len][head_dim]
) {
  HOST_ONLY

  #pragma omp parallel for collapse(3) //schedule(static) shared(k_cache,rope_cos_sin) 
  for (size_t k = 0; k < kv_head_count; k++) {
    for (size_t t = 0; t < token_count; t++) {
      // #pragma omp simd
      for (size_t h = 0; h < head_dim; h += 2) {
        float fr = rope_cos_sin[cached_count + t][h + 0];
        float fi = rope_cos_sin[cached_count + t][h + 1];
        float v0 = k_cache[l][k][cached_count + t][h + 0];
        float v1 = k_cache[l][k][cached_count + t][h + 1];
        k_cache[l][k][cached_count + t][h + 0] = v0 * fr - v1 * fi;
        k_cache[l][k][cached_count + t][h + 1] = v0 * fi + v1 * fr;
      }
    }
  }
}
inline void calcul_multihead_attention(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_score[restrict kv_head_count][q_head_per_kv_head_count][CHUNK_LEN][context_len],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count][CHUNK_LEN][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_att[restrict CHUNK_LEN][kv_head_count][q_head_per_kv_head_count][head_dim]
) {
    HOST_ONLY
    float head_dimm_sqrt = sqrt(head_dim);

    #pragma omp parallel for schedule(static) collapse(2) proc_bind(close)
    for (size_t k = 0; k < kv_head_count; k++) {
        for (size_t q = 0; q < q_head_per_kv_head_count; q++) {
            
            if (token_count == 1) {
                // --- FAST PATH (1 Token) ---
                // On calcule le score contre tout le cache passé + le token courant
                // t est toujours 0.
                
                // 1. Score Q * K^T
                #pragma omp simd
                for (size_t p = 0; p <= cached_count; p++) {
                     // Utilisation directe de mha_q[...][0]
                    mha_score[k][q][0][p] = dot_32f(head_dim, mha_q[k][q][0], k_cache[l][k][p]);
                    mha_score[k][q][0][p] /= head_dimm_sqrt;
                }

                // 2. Softmax
                softmax(1, cached_count, context_len, mha_score[k][q]);

                // 3. Attention Weighted Sum
                #pragma omp simd aligned(mha_att: 32)
                for (size_t h = 0; h < head_dim; h++) {
                    mha_att[0][k][q][h] = 0.0f;
                }
                
                // Boucle vectorisée sur P

                #pragma omp simd
                for (size_t p = 0; p <= cached_count; p++) {
                    float prob = mha_score[k][q][0][p];
                    // kvector accumule prob * v_cache[...][p] dans mha_att
                    kvector(head_dim, mha_att[0][k][q], prob, v_cache[l][k][p]);
                }

            } else {
                // --- SLOW PATH (Prefill) ---
                for (size_t t = 0; t < token_count; t++) {
                    #pragma omp simd
                    for (size_t p = 0; p < cached_count + t + 1; p++) {
                        mha_score[k][q][t][p] = dot_32f(head_dim, mha_q[k][q][t], k_cache[l][k][p]);
                        mha_score[k][q][t][p] /= head_dimm_sqrt;
                    }
                }

                softmax(token_count, cached_count, context_len, mha_score[k][q]);

                for (size_t t = 0; t < token_count; t++) {
                    #pragma omp simd aligned(mha_att: 32)
                    for (size_t h = 0; h < head_dim; h++) {
                        mha_att[t][k][q][h] = 0.0f;
                    }
                    for (size_t p = 0; p <= cached_count + t; p++) {
                        kvector(head_dim, mha_att[t][k][q], mha_score[k][q][t][p], v_cache[l][k][p]);
                    }
                }
            }
        }
    }
}

inline void calcul_mha_out(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t embedding_dim,
    size_t q_head_count,
    size_t head_dim,
    float mha_out[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_out_weight[restrict layer_count][embedding_dim]
                           [q_head_count * head_dim],
    float mha_att[restrict CHUNK_LEN][kv_head_count]
                 [q_head_per_kv_head_count][head_dim]
) {
  HOST_ONLY
  #pragma omp parallel for schedule(static)
  for (size_t t = 0; t < token_count; t++) {
    #pragma omp simd
    for (size_t e = 0; e < embedding_dim; e++) {
      mha_out[t][e] =
          dot(q_head_count * head_dim,
              ((float (*)[q_head_count * head_dim]) mha_att)[t],
              mha_out_weight[l][e]);
    }
  }
}
inline void calcul_residual_connection(
    size_t token_count,
    size_t embedding_dim,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    float mha_out[restrict CHUNK_LEN][embedding_dim]
) {
    HOST_ONLY
    if (token_count == 1) {
        #pragma omp parallel for simd schedule(static) aligned(embedding, mha_out: 32)
        for (size_t e = 0; e < embedding_dim; e++) {
            embedding[0][e] += mha_out[0][e];
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (size_t t = 0; t < token_count; t++) {
            #pragma omp simd aligned(embedding, mha_out: 32)
            for (size_t e = 0; e < embedding_dim; e++) {
                embedding[t][e] += mha_out[t][e];
            }
        }
    }
}
inline void calcul_ffnc(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]

) {
  HOST_ONLY
  #pragma omp parallel for collapse(2) schedule(static) 
  for (size_t t = 0; t < token_count; t++) {
    for (size_t h = 0; h < hidden_dim; h++) {
      ffn_fc[t][h] = dot(embedding_dim, ffn_norm[t], ffn_fc_weight[l][h]);
    }
  }
}

inline void calcul_ffup(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim]
) {
  HOST_ONLY
  // #pragma omp parallel for collapse(2) schedule(static, 256)
  // shared(ffn_up,ffn_norm,ffn_up_weight) 
#pragma omp parallel for collapse(2) schedule(static) 
  for (size_t t = 0; t < token_count; t++) {
    for (size_t h = 0; h < hidden_dim; h++) {
      ffn_up[t][h] = dot(embedding_dim, ffn_norm[t], ffn_up_weight[l][h]);
    }
  }
}

inline void calcul_swiglu(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_out[restrict CHUNK_LEN][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_out_weight[restrict layer_count][embedding_dim][hidden_dim],
    float embedding[restrict CHUNK_LEN][embedding_dim]
) {
    (void)embedding;
    if(token_count <= 1){
      {
    (void)embedding;
    HOST_ONLY
        int t = 0;
    // Partie 1 : SiLU + Multiplication
    // On n'utilise PAS de task. Juste un for parallèle.
        // Aligned 32 pour AVX2
        #pragma omp simd aligned(ffn_fc, ffn_up: 32)
        for (size_t h = 0; h < hidden_dim; h++) {
             float val = ffn_fc[t][h];
             // Fast Sigmoid approx or exact expf (need -ffast-math)
             float sigmoid = 1.0f / (1.0f + expf(-val));
             ffn_fc[t][h] = (val * sigmoid) * ffn_up[t][h];
        }
    

    // Partie 2 : Projection de sortie
    #pragma omp parallel for simd schedule(static)
        for (size_t e = 0; e < embedding_dim; e++) {
             ffn_out[t][e] = dot(hidden_dim, ffn_fc[t], ffn_out_weight[l][e]);
             
             #if !defined(OMP_V3) && !defined(OMP_V4)
             embedding[t][e] += ffn_out[t][e];
             #endif
        }
    
}
return;
    }
  HOST_ONLY
  // #pragma omp parallel for collapse(2) schedule(static, 64) shared(ffn_fc,ffn_up) 
  #pragma omp parallel //for schedule(dynamic) 
  {

    #pragma omp single
    for (size_t t = 0; t < token_count; t++) {
      // #pragma omp for schedule(dynamic,128)
      #pragma omp task depend(out: ffn_fc[t])
      {

        #pragma omp simd 
        for (size_t e = 0; e < hidden_dim; e++) {
          // SiLU(x)=x*σ(x), where σ(x) is the logistic sigmoid
          ffn_fc[t][e] *= (1.0f / (1.0f + expf(-ffn_fc[t][e])));
          // Elementwise multiply with ffn_up_weight(x)
          ffn_fc[t][e] *= ffn_up[t][e];
        }
      }
      #pragma omp task depend(in: ffn_fc[t])
      {
        #pragma omp taskloop nogroup// schedule(dynamic,128) nowait
        for (size_t e = 0; e < embedding_dim; e++) {
          ffn_out[t][e] = dot(hidden_dim, ffn_fc[t], ffn_out_weight[l][e]);
          #if !defined(OMP_V3) && !defined(OMP_V4)
          embedding[t][e] += ffn_out[t][e];
          #endif
        }
      }
    }
  }

}
inline void calcul_ff_up_nc_solo_processus(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]
) {
    #pragma omp parallel
    {
        if (token_count == 1) {
            // FAST PATH: 1 seul vecteur
            #pragma omp for simd schedule(static) nowait
            for (size_t h = 0; h < hidden_dim; h++) {
                ffn_fc[0][h] = dot(embedding_dim, ffn_norm[0], ffn_fc_weight[l][h]);
            }
            #pragma omp for simd schedule(static)
            for (size_t h = 0; h < hidden_dim; h++) {
                ffn_up[0][h] = dot(embedding_dim, ffn_norm[0], ffn_up_weight[l][h]);
            }
        } else {
            // PREFILL
            #pragma omp for collapse(2) schedule(static) nowait
            for (size_t t = 0; t < token_count; t++) {
                for (size_t h = 0; h < hidden_dim; h++) {
                    ffn_fc[t][h] = dot(embedding_dim, ffn_norm[t], ffn_fc_weight[l][h]);
                }
            }
            #pragma omp for collapse(2) schedule(static)
            for (size_t t = 0; t < token_count; t++) {
                for (size_t h = 0; h < hidden_dim; h++) {
                    ffn_up[t][h] = dot(embedding_dim, ffn_norm[t], ffn_up_weight[l][h]);
                }
            }
        }
    }
}

inline void calcul_ff_up_nc(
  size_t l,
  size_t layer_count,
  size_t token_count,
  size_t hidden_dim,
  size_t embedding_dim,
  float ffn_up[restrict CHUNK_LEN][hidden_dim],
  float ffn_norm[restrict CHUNK_LEN][embedding_dim],
  uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim],
  float ffn_fc[restrict CHUNK_LEN][hidden_dim],
  uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]
)
{
  #ifdef SHARE_LAYER_WORK
  static bool layercached = false;
  static svo_result cached_fh, cached_sh, cached_worker;
  long t_work = 0, t_gather = 0, start =0 , t_scatter = 0, t_bcast = 0;
  if(mpi_size < 2){
    calcul_ff_up_nc_solo_processus(
        l,
        max_HLC,
        token_count,
        hidden_dim,
        embedding_dim,
        ffn_up,
        ffn_norm,
        ffn_up_weight,
        ffn_fc,
        ffn_fc_weight
    );
    return;
  }
  // If we share the layer work, at this stage ffn_fc and ffn_up can be computed in
  // complete parallel so we split the work in two and then make them work
  svo_result fh, sh, worker;
  
  MPI_Bcast(ffn_norm,token_count*embedding_dim, MPI_FLOAT, curhost, MPI_COMM_WORLD);
        worker = Scatterv_splitwork(
    ffn_fc_weight[l],ffn_up_weight[l], hidden_dim,hidden_dim,embedding_dim,embedding_dim,
    MPI_UINT16_T,MPI_UINT16_T, curhost,&fh,&sh
        );
    if(worker.color == 1 || iamhost){ // first half
      size_t h_count = (iamhost) ? fh.count : worker.count;
      #pragma omp parallel for collapse(2)
      for (size_t t = 0; t < token_count; t++) {
        for (size_t h = 0; h < h_count; h++) {
          ffn_fc[t][h] = dot(embedding_dim, ffn_norm[t], ffn_fc_weight[l][h]);
        }
      }    
    }
    if(worker.color == 2 || iamhost){
      size_t h_count = (iamhost) ? sh.count : worker.count;
      #pragma omp parallel for collapse(2)
      for (size_t t = 0; t < token_count; t++) {
        for (size_t h = 0; h < h_count; h++) {
          ffn_up[t][h] = dot(embedding_dim, ffn_norm[t], ffn_up_weight[l][h]);
        }
      }    
    }
    t_work = time_in_ms()-start; 
    // For the gather we take the full length vectors, but if we're smaller we changed for the truncated
    MPIT_vector ffn_fc_v = vectors_ff_fulllength[0];
    MPIT_vector ffn_up_v = vectors_ff_fulllength[1];
    if(token_count < CHUNK_LEN){
      ffn_fc_v = vectors_ff[0];
      ffn_up_v = vectors_ff[1];
    }
    // deb(printf("[%d] total should be %ld floats \n",mpi_rank, token_count*hidden_dim));
    start = time_in_ms();
    Gatherv_joinwork(
      ffn_fc, ffn_up,// Buffers de travail/réception
      ffn_fc_v, ffn_up_v,
      fh,sh,
      curhost
    );
    t_gather = time_in_ms()-start;
    deb(printf("[%d] %ld %ld %ld %ld\n",mpi_rank,t_bcast,t_scatter,t_work,t_gather));
#else

  calcul_ff_up_nc_solo_processus(
      l,
      max_HLC,
      token_count,
      hidden_dim,
      embedding_dim,
      ffn_up,
      ffn_norm,
      ffn_up_weight,
      ffn_fc,
      ffn_fc_weight
  );
  #endif
}

#endif
/**
 * @brief Functions to initialize layer_work structure and type for communications
 * 
 */

/// @brief FULL LENGTHS VECTOR MAX_CHUNK_SIZE
MPIT_vector vectors_ff_fulllength[2] = {{MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,0,0},{MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,0,0}};
/// @brief VECTOR TRUNCATED TOKEN_COUNT < MAX_TOKEN_CHUNK
MPIT_vector vectors_ff[2] = {{MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,0,0},{MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,0,0}};


void init_share_structures(size_t token_count, size_t hidden_dim){
  if(mpi_size < 2) return;
  deb(printf("CREATE STRUCTURE FOR SHARE LAYER WORK"));
  __ff_up_nc_split_and_vectors(token_count, hidden_dim);
}

void free_share_structures(){
  if(mpi_size < 2) return;
  __FREE_ff_up_nc_split_and_vectors();
}



void __ff_up_nc_split_and_vectors(size_t token_count, size_t hidden_dim){
  // this function will split the feedforward work into 2 world of process, so we 
  // need to create vector that will work on their half of the world
  int first_half_world    = mpi_size / 2;                     // First half
  int second_half_world   = mpi_size - first_half_world + 1;  // Second half, +1 because the host of layer always do both for communication.

  // They will split the hidden_dim and reunite on the token dimension.
  // These are the vector for a full chunk
  create_vector(CHUNK_LEN, hidden_dim, 1,  first_half_world , MPI_FLOAT,&(vectors_ff_fulllength[0]));
  create_vector(CHUNK_LEN, hidden_dim, 1,  second_half_world , MPI_FLOAT,&(vectors_ff_fulllength[1]));
  // These are the vector for the smaller chunk (only one, default most of smaller cases.)
  create_vector(token_count%CHUNK_LEN, hidden_dim, 1,  first_half_world , MPI_FLOAT,&(vectors_ff[0]));
  create_vector(token_count%CHUNK_LEN, hidden_dim, 1,  second_half_world , MPI_FLOAT,&(vectors_ff[1]));

  // We now pre-create each subworld to not waste time redefining them at each iteration of predict_chunk
  MPI_COMM_SUBWORLD = calloc(mpi_size, sizeof (MPIC_split));
  for(int i=0; i < mpi_size; i++){
    int relative_position = (mpi_rank + mpi_size - i) % mpi_size;
    int half_color = (relative_position < first_half_world) ? 1 : 0;
    if(half_color ||mpi_rank==i)
      MPI_Comm_split(MPI_COMM_WORLD,i, relative_position,&(MPI_COMM_SUBWORLD[i].fh_world));
    else{
      MPI_Comm_split(MPI_COMM_WORLD,MPI_UNDEFINED, relative_position,&(MPI_COMM_SUBWORLD[i].fh_world));
      MPI_COMM_SUBWORLD[i].fh_world = MPI_COMM_NULL;
    }
    if(!half_color||mpi_rank==i)
      MPI_Comm_split(MPI_COMM_WORLD, i+mpi_size, relative_position,&(MPI_COMM_SUBWORLD[i].sh_world));
    else{
      MPI_Comm_split(MPI_COMM_WORLD, MPI_UNDEFINED, relative_position,&(MPI_COMM_SUBWORLD[i].sh_world));
      MPI_COMM_SUBWORLD[i].sh_world = MPI_COMM_NULL;
    }
  }
}

void __FREE_ff_up_nc_split_and_vectors(){

  // Free all sub communications
  for(int i = 0 ; i < mpi_size;i++){
    if(MPI_COMM_SUBWORLD[i].fh_world != MPI_COMM_NULL){
      MPI_Comm_free(&MPI_COMM_SUBWORLD[i].fh_world);
    }
    if(MPI_COMM_SUBWORLD[i].sh_world != MPI_COMM_NULL){
      MPI_Comm_free(&MPI_COMM_SUBWORLD[i].sh_world);
    }
  }
  // Free all vectors associated.
  for(int i = 0; i < 2 ; i++ ){
    if(vectors_ff_fulllength[i].vlong != MPI_DATATYPE_NULL && vectors_ff_fulllength[i].vlong != NULL)
      MPI_Type_free(&(vectors_ff_fulllength[i].vlong));
    if(vectors_ff[i].vlong != MPI_DATATYPE_NULL && vectors_ff[i].vlong != NULL)
      MPI_Type_free(&(vectors_ff[i].vlong));

  }

}

#endif
