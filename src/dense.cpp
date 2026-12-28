#include "pocketforge/dense.hpp"
#include "pocketforge/cpu_features.hpp"

#if defined(__GNUC__) && defined(__x86_64__)
#define POCKETFORGE_DENSE_AVX2
#include <immintrin.h>
#endif

#include <cmath>
#include <limits>
#include <stdexcept>

namespace pocketforge {
namespace {
bool dense_avx2_fma_available() noexcept {
#ifdef POCKETFORGE_DENSE_AVX2
    static const bool ok = [] {
        const auto f = detect_cpu_features();
        return f.avx2 && __builtin_cpu_supports("fma");
    }();
    return ok;
#else
    return false;
#endif
}

#ifdef POCKETFORGE_DENSE_AVX2
__attribute__((target("avx2,fma"), always_inline))
inline __m256 avx2_fast_exp_ps(__m256 x) {
    const __m256 clamped = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), x));
    const __m256 fx = _mm256_round_ps(
        _mm256_mul_ps(clamped, _mm256_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), clamped);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i pow2n = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
}

__attribute__((target("avx2,fma")))
void avx2_rms_norm_f32(const float* in, float* out, std::size_t n, float epsilon) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    __m256 finite_mask = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    __m256d sum0 = _mm256_setzero_pd();
    __m256d sum1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        finite_mask = _mm256_and_ps(finite_mask, _mm256_cmp_ps(_mm256_and_ps(v, abs_mask), v_inf, _CMP_LT_OQ));
        const __m256 sq = _mm256_mul_ps(v, v);
        sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(sq)));
        sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(sq, 1)));
    }
    if (_mm256_movemask_ps(finite_mask) != 0xFF)
        throw std::invalid_argument("rms_norm_f32: input contains a non-finite value");
    const __m256d total = _mm256_add_pd(sum0, sum1);
    const __m128d t128 = _mm_add_pd(_mm256_castpd256_pd128(total), _mm256_extractf128_pd(total, 1));
    double sum = _mm_cvtsd_f64(_mm_add_sd(t128, _mm_unpackhi_pd(t128, t128)));
    for (; i < n; ++i) {
        const float value = in[i];
        if (!std::isfinite(value)) throw std::invalid_argument("rms_norm_f32: input contains a non-finite value");
        sum += static_cast<double>(value * value);
    }
    const float mean = static_cast<float>(sum / n);
    const float scale = 1.0f / std::sqrt(mean + epsilon);
    if (!(scale > 0.0f) || !std::isfinite(scale))
        throw std::runtime_error("rms_norm_f32: normalization scale is not finite and positive");
    const __m256 vscale = _mm256_set1_ps(scale);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(in + j), vscale));
    for (; j < n; ++j) out[j] = in[j] * scale;
}

__attribute__((target("avx2,fma")))
void avx2_multiply_f32(const float* a, const float* b, float* out, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for (; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("avx2,fma")))
void avx2_silu_f32(const float* in, float* out, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(in + i);
        const __m256 denom = _mm256_add_ps(one, avx2_fast_exp_ps(_mm256_sub_ps(zero, x)));
        _mm256_storeu_ps(out + i, _mm256_div_ps(x, denom));
    }
    for (; i < n; ++i) out[i] = in[i] / (1.0f + ::expf(-in[i]));
}

__attribute__((target("avx2,fma")))
void avx2_swiglu_f32(const float* gate, const float* up, float* out, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 denom = _mm256_add_ps(one, avx2_fast_exp_ps(_mm256_sub_ps(zero, g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
    for (; i < n; ++i) out[i] = (gate[i] / (1.0f + ::expf(-gate[i]))) * up[i];
}
#endif
} // namespace

// Scalar formulas follow the corresponding F32 operations in local llama.cpp
// ggml/src/ggml-cpu/vec.h and vec.cpp (multiply, SiLU and SwiGLU).
void dense_matvec_f32(std::span<const float> weights, std::span<const float> input,
                      std::span<float> output, std::size_t rows, std::size_t columns) {
    if (columns != 0 && rows > static_cast<std::size_t>(-1) / columns)
        throw std::invalid_argument("dense_matvec_f32: dimensions overflow");
    if (input.size() != columns || output.size() != rows || weights.size() != rows * columns)
        throw std::invalid_argument("dense_matvec_f32: dimensions do not match buffers");
    for (std::size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        const std::size_t base = row * columns;
        for (std::size_t column = 0; column < columns; ++column)
            sum += weights[base + column] * input[column];
        output[row] = sum;
    }
}

void rms_norm_f32(std::span<const float> input, std::span<float> output, float epsilon) {
    if (input.empty() || output.size() != input.size())
        throw std::invalid_argument("rms_norm_f32: dimensions do not match or are empty");
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("rms_norm_f32: epsilon must be finite and non-negative");
#ifdef POCKETFORGE_DENSE_AVX2
    if (dense_avx2_fma_available()) {
        avx2_rms_norm_f32(input.data(), output.data(), input.size(), epsilon);
        return;
    }
#endif

    double sum = 0.0;
    for (float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("rms_norm_f32: input contains a non-finite value");
        sum += static_cast<double>(value * value);
    }
    const float mean = static_cast<float>(sum / input.size());
    const float scale = 1.0f / std::sqrt(mean + epsilon);
    if (!(scale > 0.0f) || !std::isfinite(scale))
        throw std::runtime_error("rms_norm_f32: normalization scale is not finite and positive");
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = input[i] * scale;
}

void multiply_f32(std::span<const float> left, std::span<const float> right,
                  std::span<float> output) {
    if (left.size() != right.size() || output.size() != left.size())
        throw std::invalid_argument("multiply_f32: dimensions do not match buffers");
#ifdef POCKETFORGE_DENSE_AVX2
    if (dense_avx2_fma_available()) {
        avx2_multiply_f32(left.data(), right.data(), output.data(), output.size());
        return;
    }
#endif
    for (std::size_t i = 0; i < output.size(); ++i) output[i] = left[i] * right[i];
}

void silu_f32(std::span<const float> input, std::span<float> output) {
    if (output.size() != input.size())
        throw std::invalid_argument("silu_f32: dimensions do not match buffers");
#ifdef POCKETFORGE_DENSE_AVX2
    if (dense_avx2_fma_available()) {
        avx2_silu_f32(input.data(), output.data(), output.size());
        return;
    }
#endif
    for (std::size_t i = 0; i < input.size(); ++i)
        output[i] = input[i] / (1.0f + ::expf(-input[i]));
}

void swiglu_f32(std::span<const float> gate, std::span<const float> up,
                std::span<float> output) {
    if (gate.size() != up.size() || output.size() != gate.size())
        throw std::invalid_argument("swiglu_f32: dimensions do not match buffers");
#ifdef POCKETFORGE_DENSE_AVX2
    if (dense_avx2_fma_available()) {
        avx2_swiglu_f32(gate.data(), up.data(), output.data(), output.size());
        return;
    }
#endif
    for (std::size_t i = 0; i < output.size(); ++i)
        output[i] = (gate[i] / (1.0f + ::expf(-gate[i]))) * up[i];
}
}
