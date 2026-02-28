#ifdef __ARM_NEON
#include <arm_neon.h>

static inline float dot_32f(
    size_t len,
    float activation[restrict len],
    float weight[restrict len]
){
  float32x4_t dot_0 = vdupq_n_f32(0.0);
  float32x4_t dot_1 = vdupq_n_f32(0.0);
  float32x4_t dot_2 = vdupq_n_f32(0.0);
  float32x4_t dot_3 = vdupq_n_f32(0.0);

  for (size_t i = 0; i < len; i += 16) {
    // Read 16 float32 activations
    float32x4_t activation_0 = vld1q_f32(&activation[i +  0]);
    float32x4_t activation_1 = vld1q_f32(&activation[i +  4]);
    float32x4_t activation_2 = vld1q_f32(&activation[i +  8]);
    float32x4_t activation_3 = vld1q_f32(&activation[i + 12]);

    // - Cast to float32x4_t
    float32x4_t weight_0 = vreinterpretq_f32_u32(&weight[i +  0]);
    float32x4_t weight_1 = vreinterpretq_f32_u32(&weight[i +  4]);
    float32x4_t weight_2 = vreinterpretq_f32_u32(&weight[i +  8]);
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
  size_t len,
  float activation[restrict len],
  uint16_t weight[restrict len]
) {
  float32x4_t dot_0 = vdupq_n_f32(0.0);
  float32x4_t dot_1 = vdupq_n_f32(0.0);
  float32x4_t dot_2 = vdupq_n_f32(0.0);
  float32x4_t dot_3 = vdupq_n_f32(0.0);

  for (size_t i = 0; i < len; i += 16) {
    // Read 16 float32 activations
    float32x4_t activation_0 = vld1q_f32(&activation[i +  0]);
    float32x4_t activation_1 = vld1q_f32(&activation[i +  4]);
    float32x4_t activation_2 = vld1q_f32(&activation[i +  8]);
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

static inline float dot_32f(
    size_t len,
    float activation[restrict len],
    float weight[restrict]
){
  __m256 dot_0 = _mm256_setzero_ps();
  __m256 dot_1 = _mm256_setzero_ps();
  __m256 dot_2 = _mm256_setzero_ps();
  __m256 dot_3 = _mm256_setzero_ps();

  float *a = __builtin_assume_aligned(activation, 32);
  float *w = __builtin_assume_aligned(weight, 32);

  for (size_t i = 0; i < len; i += 32) {
    // Read 32 float32 activations
    __m256 activation_0 = _mm256_load_ps(&a[i +  0]);
    __m256 activation_1 = _mm256_load_ps(&a[i +  8]);
    __m256 activation_2 = _mm256_load_ps(&a[i + 16]);
    __m256 activation_3 = _mm256_load_ps(&a[i + 24]);

    // Read 32 BF16 weights and expand them to float32
    // - Load BF16 vectors as int32
    __m256 weight_0 = _mm256_load_ps(&w[i +  0]);
    __m256 weight_1 = _mm256_load_ps(&w[i +  8]);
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
  __m128 lo = _mm256_castps256_ps128(sum256); // s0 s1 s2 s3
  __m128 hi = _mm256_extractf128_ps(sum256, 1); // s3 s4 s5 s6 s7
  __m128 sum128 = _mm_add_ps(lo, hi); // s0+s4 s1+s5 s2+s6 s3+s7
  __m128 shuf = _mm_movehdup_ps(sum128); // s1+s5 s1+s5 s3+s7 s3+s7
  __m128 sums = _mm_add_ps(sum128, shuf); // s0+s4+s1+s5 G s2+s6+s3+s7 G
  shuf = _mm_movehl_ps(shuf, sums); // s2+s6+s3+s7 G G G
  sums = _mm_add_ss(sums, shuf); // s0+s4+s1+s5+s2+s6+s3+s7 G G G
  return _mm_cvtss_f32(sums); // extract total
}


static inline float dot(
  size_t len,
  float activation[restrict len],
  uint16_t weight[restrict len]
) {
  __m256 dot_0 = _mm256_setzero_ps();
  __m256 dot_1 = _mm256_setzero_ps();
  __m256 dot_2 = _mm256_setzero_ps();
  __m256 dot_3 = _mm256_setzero_ps();

  float *a = __builtin_assume_aligned(activation, 32);
  uint16_t *w = __builtin_assume_aligned(weight, 32);

  for (size_t i = 0; i < len; i += 32) {
    // Read 32 float32 activations
    __m256 activation_0 = _mm256_load_ps(&a[i +  0]);
    __m256 activation_1 = _mm256_load_ps(&a[i +  8]);
    __m256 activation_2 = _mm256_load_ps(&a[i + 16]);
    __m256 activation_3 = _mm256_load_ps(&a[i + 24]);

    // Read 32 BF16 weights and expand them to float32
    // - Load BF16 vectors as int32
    __m128i u16_0 = _mm_load_si128((const __m128i *)&w[i +  0]);
    __m128i u16_1 = _mm_load_si128((const __m128i *)&w[i +  8]);
    __m128i u16_2 = _mm_load_si128((const __m128i *)&w[i + 16]);
    __m128i u16_3 = _mm_load_si128((const __m128i *)&w[i + 24]);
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
  __m128 lo = _mm256_castps256_ps128(sum256); // s0 s1 s2 s3
  __m128 hi = _mm256_extractf128_ps(sum256, 1); // s3 s4 s5 s6 s7
  __m128 sum128 = _mm_add_ps(lo, hi); // s0+s4 s1+s5 s2+s6 s3+s7
  __m128 shuf = _mm_movehdup_ps(sum128); // s1+s5 s1+s5 s3+s7 s3+s7
  __m128 sums = _mm_add_ps(sum128, shuf); // s0+s4+s1+s5 G s2+s6+s3+s7 G
  shuf = _mm_movehl_ps(shuf, sums); // s2+s6+s3+s7 G G G
  sums = _mm_add_ss(sums, shuf); // s0+s4+s1+s5+s2+s6+s3+s7 G G G
  return _mm_cvtss_f32(sums); // extract total
}
#else