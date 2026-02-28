#ifndef TRANSFORMER_H
# define TRANSFORMER_H
#include <stdint.h>
#include <stdio.h>
#include "util.h"

extern int VERBOSE_LOGGING;
#ifndef deb
#define deb(p)  if(VERBOSE_LOGGING){p;}
#endif

// Dot-product function
// As the compiler fails to vectorize it, we do it ourselves for both
// ARM NEON and Intel AVX2 targets. If none is available, use the
// loop-based version (and suffer slow execution).
// Note we assume len is multiple of 32 and vectors are 32-bit aligned
// (which is guaranteed by model and aligned allocation respectively)
#ifdef __ARM_NEON
#include <arm_neon.h>

static inline float dot_32f(
    size_t len, float activation[restrict len], float weight[restrict len]
) {
  float32x4_t dot_0 = vdupq_n_f32(0.0);
  float32x4_t dot_1 = vdupq_n_f32(0.0);
  float32x4_t dot_2 = vdupq_n_f32(0.0);
  float32x4_t dot_3 = vdupq_n_f32(0.0);

  for (size_t i = 0; i < len; i += 16) {
    // Read 16 float32 activations
    float32x4_t activation_0 = vld1q_f32(&activation[i + 0]);
    float32x4_t activation_1 = vld1q_f32(&activation[i + 4]);
    float32x4_t activation_2 = vld1q_f32(&activation[i + 8]);
    float32x4_t activation_3 = vld1q_f32(&activation[i + 12]);

    // - Cast to float32x4_t
    float32x4_t weight_0 = vreinterpretq_f32_u32(&weight[i + 0]);
    float32x4_t weight_1 = vreinterpretq_f32_u32(&weight[i + 4]);
    float32x4_t weight_2 = vreinterpretq_f32_u32(&weight[i + 8]);
    float32x4_t weight_3 = vreinterpretq_f32_u32(&weight[i + 12]);

    // Do the vector dot-product
    dot_0 = vfmaq_f32(dot_0, activation_0, weight_0);
    dot_1 = vfmaq_f32(dot_1, activation_1, weight_1);
    dot_2 = vfmaq_f32(dot_2, activation_2, weight_2);
    dot_3 = vfmaq_f32(dot_3, activation_3, weight_3);
  }

  // Do the final reduction
  dot_0 = vaddq_f32(dot_0, dot_1);
  dot_2 = vaddq_f32(dot_2, dot_3);
  dot_0 = vaddq_f32(dot_0, dot_2);
  return vaddvq_f32(dot_0);
}

static inline float dot(
    size_t len, float activation[restrict len], uint16_t weight[restrict len]
) {
  float32x4_t dot_0 = vdupq_n_f32(0.0);
  float32x4_t dot_1 = vdupq_n_f32(0.0);
  float32x4_t dot_2 = vdupq_n_f32(0.0);
  float32x4_t dot_3 = vdupq_n_f32(0.0);

  for (size_t i = 0; i < len; i += 16) {
    // Read 16 float32 activations
    float32x4_t activation_0 = vld1q_f32(&activation[i + 0]);
    float32x4_t activation_1 = vld1q_f32(&activation[i + 4]);
    float32x4_t activation_2 = vld1q_f32(&activation[i + 8]);
    float32x4_t activation_3 = vld1q_f32(&activation[i + 12]);

    // Read 16 BF16 weights and expand them to float32
    // - Load BF16 vectors as uint16
    uint16x8_t u16_0 = vld1q_u16(&weight[i + 0]);
    uint16x8_t u16_1 = vld1q_u16(&weight[i + 8]);
    // - Split low/high halves (4 lanes each)
    uint16x4_t lo16_0 = vget_low_u16(u16_0);
    uint16x4_t hi16_0 = vget_high_u16(u16_0);
    uint16x4_t lo16_1 = vget_low_u16(u16_1);
    uint16x4_t hi16_1 = vget_high_u16(u16_1);
    // - Zero-extend u16 values to u32 (BF16 bits in the low 16 bits for now)
    uint32x4_t lo32_0 = vmovl_u16(lo16_0);
    uint32x4_t hi32_0 = vmovl_u16(hi16_0);
    uint32x4_t lo32_1 = vmovl_u16(lo16_1);
    uint32x4_t hi32_1 = vmovl_u16(hi16_1);
    // - Shift to put BF16 bits in the high 16 bits, now we have float32
    lo32_0 = vshlq_n_u32(lo32_0, 16);
    hi32_0 = vshlq_n_u32(hi32_0, 16);
    lo32_1 = vshlq_n_u32(lo32_1, 16);
    hi32_1 = vshlq_n_u32(hi32_1, 16);
    // - Cast to float32x4_t
    float32x4_t weight_0 = vreinterpretq_f32_u32(lo32_0);
    float32x4_t weight_1 = vreinterpretq_f32_u32(hi32_0);
    float32x4_t weight_2 = vreinterpretq_f32_u32(lo32_1);
    float32x4_t weight_3 = vreinterpretq_f32_u32(hi32_1);

    // Do the vector dot-product
    dot_0 = vfmaq_f32(dot_0, activation_0, weight_0);
    dot_1 = vfmaq_f32(dot_1, activation_1, weight_1);
    dot_2 = vfmaq_f32(dot_2, activation_2, weight_2);
    dot_3 = vfmaq_f32(dot_3, activation_3, weight_3);
  }

  // Do the final reduction
  dot_0 = vaddq_f32(dot_0, dot_1);
  dot_2 = vaddq_f32(dot_2, dot_3);
  dot_0 = vaddq_f32(dot_0, dot_2);
  return vaddvq_f32(dot_0);
}
#elif defined __AVX2__
#include <immintrin.h>

static inline void kvector(
    size_t head_dim,
    float mha_att[restrict head_dim],
    const float mha_score,
    const float v_cache[restrict head_dim]
) {
  // ... initialisations comme avant
  __m256 score = _mm256_set1_ps(mha_score);

  const float* v = __builtin_assume_aligned(v_cache, 32);
  float* att = __builtin_assume_aligned(mha_att, 32);

  size_t h = 0;
  for (; h + 31 < head_dim; h += 32) {
    // Charger 32 éléments de v_cache
    __m256 v0 = _mm256_load_ps(&v[h + 0]);
    __m256 v1 = _mm256_load_ps(&v[h + 8]);
    __m256 v2 = _mm256_load_ps(&v[h + 16]);
    __m256 v3 = _mm256_load_ps(&v[h + 24]);

    // Charger les valeurs existantes de mha_att (Y)
    __m256 att0 = _mm256_load_ps(&att[h + 0]);
    __m256 att1 = _mm256_load_ps(&att[h + 8]);
    __m256 att2 = _mm256_load_ps(&att[h + 16]);
    __m256 att3 = _mm256_load_ps(&att[h + 24]);

    // Calculer l'accumulation et stocker immédiatement
#if defined(__FMA__)
    __m256 sum0 = _mm256_fmadd_ps(score, v0, att0);
    __m256 sum1 = _mm256_fmadd_ps(score, v1, att1);
    __m256 sum2 = _mm256_fmadd_ps(score, v2, att2);
    __m256 sum3 = _mm256_fmadd_ps(score, v3, att3);
#else
    __m256 sum0 = _mm256_add_ps(_mm256_mul_ps(score, v0), att0);
    __m256 sum1 = _mm256_add_ps(_mm256_mul_ps(score, v1), att1);
    __m256 sum2 = _mm256_add_ps(_mm256_mul_ps(score, v2), att2);
    __m256 sum3 = _mm256_add_ps(_mm256_mul_ps(score, v3), att3);
#endif

    // Stocker les résultats du bloc actuel
    _mm256_store_ps(&att[h + 0], sum0);
    _mm256_store_ps(&att[h + 8], sum1);
    _mm256_store_ps(&att[h + 16], sum2);
    _mm256_store_ps(&att[h + 24], sum3);
  }

  // Traiter les éléments restants
  for (; h < head_dim; h++) {
    att[h] += mha_score * v[h];
  }
}

static inline float dot_32f(
    size_t len, float activation[restrict len], float weight[restrict]
) {
  __m256 dot_0 = _mm256_setzero_ps();
  __m256 dot_1 = _mm256_setzero_ps();
  __m256 dot_2 = _mm256_setzero_ps();
  __m256 dot_3 = _mm256_setzero_ps();

  float* a = __builtin_assume_aligned(activation, 32);
  float* w = __builtin_assume_aligned(weight, 32);

  for (size_t i = 0; i < len; i += 32) {
    // Read 32 float32 activations
    __m256 activation_0 = _mm256_load_ps(&a[i + 0]);
    __m256 activation_1 = _mm256_load_ps(&a[i + 8]);
    __m256 activation_2 = _mm256_load_ps(&a[i + 16]);
    __m256 activation_3 = _mm256_load_ps(&a[i + 24]);

    // Read 32 BF16 weights and expand them to float32
    // - Load BF16 vectors as int32
    __m256 weight_0 = _mm256_load_ps(&w[i + 0]);
    __m256 weight_1 = _mm256_load_ps(&w[i + 8]);
    __m256 weight_2 = _mm256_load_ps(&w[i + 16]);
    __m256 weight_3 = _mm256_load_ps(&w[i + 24]);
    // Do the vector dot-product
#if defined(__FMA__)
    dot_0 = _mm256_fmadd_ps(activation_0, weight_0, dot_0);
    dot_1 = _mm256_fmadd_ps(activation_1, weight_1, dot_1);
    dot_2 = _mm256_fmadd_ps(activation_2, weight_2, dot_2);
    dot_3 = _mm256_fmadd_ps(activation_3, weight_3, dot_3);
#else
    dot_0 = _mm256_add_ps(dot_0, _mm256_mul_ps(activation_0, weight_0));
    dot_1 = _mm256_add_ps(dot_1, _mm256_mul_ps(activation_1, weight_1));
    dot_2 = _mm256_add_ps(dot_2, _mm256_mul_ps(activation_2, weight_2));
    dot_3 = _mm256_add_ps(dot_3, _mm256_mul_ps(activation_3, weight_3));
#endif
  }

  // Final reduction
  __m256 dot_01 = _mm256_add_ps(dot_0, dot_1);
  __m256 dot_23 = _mm256_add_ps(dot_2, dot_3);
  __m256 sum256 = _mm256_add_ps(dot_01, dot_23);
  // No "sum all lanes" instruction like vaddvq_f32 on ARM, so work a bit
  // sum256 holds 8 floats: s0 s1 s2 s3 s4 s5 s6 s7 (below G: garbage)
  __m128 lo = _mm256_castps256_ps128(sum256);   // s0 s1 s2 s3
  __m128 hi = _mm256_extractf128_ps(sum256, 1); // s3 s4 s5 s6 s7
  __m128 sum128 = _mm_add_ps(lo, hi);           // s0+s4 s1+s5 s2+s6 s3+s7
  __m128 shuf = _mm_movehdup_ps(sum128);        // s1+s5 s1+s5 s3+s7 s3+s7
  __m128 sums = _mm_add_ps(sum128, shuf);       // s0+s4+s1+s5 G s2+s6+s3+s7 G
  shuf = _mm_movehl_ps(shuf, sums);             // s2+s6+s3+s7 G G G
  sums = _mm_add_ss(sums, shuf);                // s0+s4+s1+s5+s2+s6+s3+s7 G G G
  return _mm_cvtss_f32(sums);                   // extract total
}

static inline float dot(
    size_t len, float activation[restrict len], uint16_t weight[restrict len]
) {
  __m256 dot_0 = _mm256_setzero_ps();
  __m256 dot_1 = _mm256_setzero_ps();
  __m256 dot_2 = _mm256_setzero_ps();
  __m256 dot_3 = _mm256_setzero_ps();

  float* a = __builtin_assume_aligned(activation, 32);
  uint16_t* w = __builtin_assume_aligned(weight, 32);

  for (size_t i = 0; i < len; i += 32) {
    // Read 32 float32 activations
    __m256 activation_0 = _mm256_load_ps(&a[i + 0]);
    __m256 activation_1 = _mm256_load_ps(&a[i + 8]);
    __m256 activation_2 = _mm256_load_ps(&a[i + 16]);
    __m256 activation_3 = _mm256_load_ps(&a[i + 24]);

    // Read 32 BF16 weights and expand them to float32
    // - Load BF16 vectors as int32
    __m128i u16_0 = _mm_load_si128((const __m128i*)&w[i + 0]);
    __m128i u16_1 = _mm_load_si128((const __m128i*)&w[i + 8]);
    __m128i u16_2 = _mm_load_si128((const __m128i*)&w[i + 16]);
    __m128i u16_3 = _mm_load_si128((const __m128i*)&w[i + 24]);
    // - Zero-extend u16 values to u32 (BF16 bits in the low 16 bits for now)
    __m256i u32_0 = _mm256_cvtepu16_epi32(u16_0);
    __m256i u32_1 = _mm256_cvtepu16_epi32(u16_1);
    __m256i u32_2 = _mm256_cvtepu16_epi32(u16_2);
    __m256i u32_3 = _mm256_cvtepu16_epi32(u16_3);
    // - Shift to put BF16 bits in the high 16 bits, now we have float32
    u32_0 = _mm256_slli_epi32(u32_0, 16);
    u32_1 = _mm256_slli_epi32(u32_1, 16);
    u32_2 = _mm256_slli_epi32(u32_2, 16);
    u32_3 = _mm256_slli_epi32(u32_3, 16);
    // Cast to float lanes
    __m256 weight_0 = _mm256_castsi256_ps(u32_0);
    __m256 weight_1 = _mm256_castsi256_ps(u32_1);
    __m256 weight_2 = _mm256_castsi256_ps(u32_2);
    __m256 weight_3 = _mm256_castsi256_ps(u32_3);

    // Do the vector dot-product
#if defined(__FMA__)
    dot_0 = _mm256_fmadd_ps(activation_0, weight_0, dot_0);
    dot_1 = _mm256_fmadd_ps(activation_1, weight_1, dot_1);
    dot_2 = _mm256_fmadd_ps(activation_2, weight_2, dot_2);
    dot_3 = _mm256_fmadd_ps(activation_3, weight_3, dot_3);
#else
    dot_0 = _mm256_add_ps(dot_0, _mm256_mul_ps(activation_0, weight_0));
    dot_1 = _mm256_add_ps(dot_1, _mm256_mul_ps(activation_1, weight_1));
    dot_2 = _mm256_add_ps(dot_2, _mm256_mul_ps(activation_2, weight_2));
    dot_3 = _mm256_add_ps(dot_3, _mm256_mul_ps(activation_3, weight_3));
#endif
  }

  // Final reduction
  __m256 dot_01 = _mm256_add_ps(dot_0, dot_1);
  __m256 dot_23 = _mm256_add_ps(dot_2, dot_3);
  __m256 sum256 = _mm256_add_ps(dot_01, dot_23);
  // No "sum all lanes" instruction like vaddvq_f32 on ARM, so work a bit
  // sum256 holds 8 floats: s0 s1 s2 s3 s4 s5 s6 s7 (below G: garbage)
  __m128 lo = _mm256_castps256_ps128(sum256);   // s0 s1 s2 s3
  __m128 hi = _mm256_extractf128_ps(sum256, 1); // s3 s4 s5 s6 s7
  __m128 sum128 = _mm_add_ps(lo, hi);           // s0+s4 s1+s5 s2+s6 s3+s7
  __m128 shuf = _mm_movehdup_ps(sum128);        // s1+s5 s1+s5 s3+s7 s3+s7
  __m128 sums = _mm_add_ps(sum128, shuf);       // s0+s4+s1+s5 G s2+s6+s3+s7 G
  shuf = _mm_movehl_ps(shuf, sums);             // s2+s6+s3+s7 G G G
  sums = _mm_add_ss(sums, shuf);                // s0+s4+s1+s5+s2+s6+s3+s7 G G G
  return _mm_cvtss_f32(sums);                   // extract total
}
#else
static inline void kvector(
    size_t head_dim,
    float mha_att[restrict head_dim],
    const float mha_score,
    const float v_cache[restrict head_dim]
) {
  #pragma omp simd
  for (size_t i = 0; i < head_dim; i++) {
    mha_att[i] += mha_score * v_cache[i];
  }
}

static inline float dot(
    size_t len, float activation[restrict len], uint16_t weight[restrict len]
) {
  float dot = 0.;
  #pragma omp simd
  for (size_t i = 0; i < len; i++) {
    dot += activation[i] * util_bf16_to_f32(weight[i]);
  }
  return dot;
}

static inline float dot_32f(
    size_t len, float activation[restrict len], float weight[restrict len]
) {
  float dot = 0.;
  #pragma omp simd
  for (size_t i = 0; i < len; i++) {
    dot += activation[i] * weight[i];
  }
  return dot;
}

#endif


#include <stdbool.h>
#include <stdint.h>

struct safetensors;

#ifndef TRANSFORMER_CHUNK_MAX_LEN
#define TRANSFORMER_CHUNK_MAX_LEN 512
#endif

typedef struct transformer_configuration {
  size_t embedding_dim;    // Token representation (embedding) dimension
  size_t head_dim;         // Dimensionality of each individual attention head
  size_t hidden_dim;       // Intermediate representation dimension in the FFN
  size_t layer_count;      // Number of decoder layers
  size_t q_head_count;     // Number of query heads
  size_t kv_head_count;    // Number of key/value heads
  size_t vocabulary_len;   // Vocabulary size
  size_t context_len;      // Maximum sequence length
  float  rope_theta;       // RoPE base frequency
  bool aliased_out_weight; // True if out_weight is aliased to embedding_weight
} transformer_configuration_t;

typedef struct transformer_weights {
  // Embedding parameter set
  uint16_t* embedding_weight; // [vocabulary_len][embedding_dim]
  // Decoder parameter set
  // - Multi-head attention
  uint16_t* mha_norm_weight;  // [layer_count][embedding_dim]
  uint16_t* mha_q_weight;     // [layer_count][q_head_count][
                              //  head_dim][embedding_dim]
  uint16_t* mha_k_weight;     // [layer_count][kv_head_count][
                              //  head_dim][embedding_dim]
  uint16_t* mha_v_weight;     // [layer_count][kv_head_count][
                              //  head_dim][embedding_dim]
  uint16_t* mha_out_weight;   // [layer_count][embedding_dim][
                              //  q_head_count * head_dim]
  // - Feed-forward network
  uint16_t* ffn_norm_weight;  // [layer_count][embedding_dim]
  uint16_t* ffn_fc_weight;    // [layer_count][embedding_dim][hidden_dim]
  uint16_t* ffn_up_weight;    // [layer_count][embedding_dim][hidden_dim]
  uint16_t* ffn_out_weight;   // [layer_count][hidden_dim][embedding_dim]
  // Output parameter set
  uint16_t* out_norm_weight;  // [embedding_dim]
  uint16_t* out_weight;       // [vocabulary_len][embedding_dim]
} transformer_weights_t;

typedef struct transformer_state {
  // Activations
  float* embedding;    // [CHUNK_LEN][embedding_dim]
  float* mha_norm;     // [CHUNK_LEN][embedding_dim]
  float* mha_q;        // [kv_head_count][q_head_per_kv_head_count][
                       //  CHUNK_LEN][head_dim]
  float* mha_score;    // [kv_head_count][q_head_per_kv_head_count][
                       //  CHUNK_LEN][context_len]
  float* mha_att;      // [CHUNK_LEN][kv_head_count][q_head_per_kv_head_count][
                       //  head_dim]
                       // also sees as [CHUNK_LEN][q_head_count * head_dim]
  float* mha_out;      // [CHUNK_LEN][embedding_dim]
  float* ffn_norm;     // [CHUNK_LEN][embedding_dim]
  float* ffn_fc;       // [CHUNK_LEN][hidden_dim]
  float* ffn_up;       // [CHUNK_LEN][hidden_dim]
  float* ffn_out;      // [CHUNK_LEN][embedding_dim]
  float* logits;       // [CHUNK_LEN][vocabulary_len]
  // KV-cache
  size_t cached_count; // Number of tokens currently cached
  float* k_cache;      // [layer_count][kv_head_count][context_len][head_dim]
  float* v_cache;      // [layer_count][kv_head_count][context_len][head_dim]
  // Utility variables
  float* rope_cos_sin; // [context_len][head_dim]
} transformer_state_t;

typedef struct transformer {
  transformer_configuration_t* config; // Hyperparameters
  transformer_weights_t* weights;      // Weights
  transformer_state_t* state;          // Activations & dynamic state
} transformer_t;

transformer_t* transformer_from_safetensors(struct safetensors* safetensors);
void transformer_free(transformer_t* transformer);
void transformer_print(FILE* f, const transformer_t* safetensors);
float* transformer_logits_malloc(
    transformer_t* transformer, size_t logits_count, size_t* vocabulary_len
);
void transformer_predict(
    transformer_t* transformer,
    size_t token_count,
    int* token,
    size_t logits_count,
    float* logits
);


#endif // TRANSFORMER_H
