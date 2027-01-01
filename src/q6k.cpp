#include "pocketforge/q6k.hpp"
#include "pocketforge/cpu_features.hpp"
#include "pocketforge/dense.hpp"
#include "pocketforge/mapped_file.hpp"

#if defined(__GNUC__) && defined(__x86_64__)
#define POCKETFORGE_MATVEC_AVX2
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// Quantized layouts and scalar decode ordering follow the local llama.cpp
// ggml/src/ggml-quants.c references (get_scale_min_k4 and dequantize_row_q*_K).
// llama.cpp is MIT licensed; this file is a small independent C++ adaptation.
namespace pocketforge {
namespace {
thread_local bool profile_enabled = false;
thread_local MatvecProfile matvec_profile{};
}

void start_matvec_profile() noexcept {
    matvec_profile = {};
    profile_enabled = true;
}

MatvecProfile stop_matvec_profile() noexcept {
    profile_enabled = false;
    return matvec_profile;
}

namespace {
// Keep these conversions inside the caller's ISA target. Out-of-line
// helpers can transition from AVX2 back to legacy SSE for every block.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 0x1fu;
    std::uint32_t mantissa = bits & 0x03ffu;
    std::uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0) return std::bit_cast<float>(sign);
        int e = -14;
        while ((mantissa & 0x0400u) == 0) {
            mantissa <<= 1;
            --e;
        }
        mantissa &= 0x03ffu;
        result = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mantissa << 13);
    } else if (exponent == 0x1fu) {
        result = sign | 0x7f800000u | (mantissa << 13);
    } else {
        result = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return std::bit_cast<float>(result);
}

#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline void get_scale_min_k4(int index, const std::uint8_t* packed,
                      std::uint8_t& scale, std::uint8_t& minimum) {
    if (index < 4) {
        scale = packed[index] & 0x3f;
        minimum = packed[index + 4] & 0x3f;
    } else {
        scale = (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4);
        minimum = (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4);
    }
}

std::vector<float> read_row(const std::filesystem::path& model_path, const Directory& directory,
                            const Tensor& tensor, std::uint64_t row_index) {
    if (tensor.shape.empty() || tensor.shape.size() > 2)
        throw std::runtime_error("quantized tensor row lookup supports rank-1 and rank-2 tensors");
    const std::uint64_t width = tensor.shape[0];
    const std::uint64_t rows = tensor.shape.size() == 1 ? 1 : tensor.shape[1];
    std::uint64_t block_values = q6k_block_values;
    std::uint64_t block_bytes = 0;
    switch (tensor.encoding) {
    case Encoding::q5_0: block_values = legacy_block_values; block_bytes = q5_0_block_bytes; break;
    case Encoding::q5_1: block_values = legacy_block_values; block_bytes = q5_1_block_bytes; break;
    case Encoding::q8_0: block_values = legacy_block_values; block_bytes = q8_0_block_bytes; break;
    case Encoding::q4_k: block_bytes = q4k_block_bytes; break;
    case Encoding::q5_k: block_bytes = q5k_block_bytes; break;
    case Encoding::q6_k: block_bytes = q6k_block_bytes; break;
    default: throw std::runtime_error("unsupported quantized tensor row encoding");
    }
    if (width == 0 || width % block_values != 0)
        throw std::runtime_error("quantized tensor row width is not a non-zero multiple of block size");
    if (row_index >= rows) throw std::out_of_range("tensor row index is outside the tensor");

    const std::uint64_t blocks_per_row = width / block_values;
    if (blocks_per_row > std::numeric_limits<std::uint64_t>::max() / block_bytes)
        throw std::runtime_error("quantized tensor row byte size overflows");
    const std::uint64_t row_bytes = blocks_per_row * block_bytes;
    if (row_index > std::numeric_limits<std::uint64_t>::max() / row_bytes)
        throw std::runtime_error("quantized tensor row offset overflows");
    const std::uint64_t relative = row_index * row_bytes;
    if (relative > tensor.bytes || row_bytes > tensor.bytes - relative ||
        tensor.file_offset > directory.file_size || relative > directory.file_size - tensor.file_offset ||
        row_bytes > directory.file_size - tensor.file_offset - relative)
        throw std::runtime_error("quantized row exceeds the validated tensor or model file span");
    const std::uint64_t absolute = tensor.file_offset + relative;
    if (absolute > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        row_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        row_bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("quantized row cannot be represented by the file stream");

    std::vector<std::uint8_t> bytes;
    const std::uint8_t* row_data = nullptr;
    if (directory.mapped_file) {
        row_data = directory.mapped_file->span(absolute, row_bytes).data();
    } else {
        bytes.resize(static_cast<std::size_t>(row_bytes));
        std::ifstream file(model_path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open model for quantized row lookup");
        file.seekg(static_cast<std::streamoff>(absolute));
        if (!file || !file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
            throw std::runtime_error("cannot read quantized tensor row");
        row_data = bytes.data();
    }

    std::vector<float> result(static_cast<std::size_t>(width));
    for (std::uint64_t b = 0; b < blocks_per_row; ++b) {
        const auto* block = row_data + static_cast<std::size_t>(b * block_bytes);
        auto* output = result.data() + static_cast<std::size_t>(b * block_values);
        switch (tensor.encoding) {
        case Encoding::q5_0: decode_q5_0_block(block, output); break;
        case Encoding::q5_1: decode_q5_1_block(block, output); break;
        case Encoding::q8_0: decode_q8_0_block(block, output); break;
        case Encoding::q4_k: decode_q4k_block(block, output); break;
        case Encoding::q5_k: decode_q5k_block(block, output); break;
        case Encoding::q6_k: decode_q6k_block(block, output); break;
        default: break;
        }
    }
    return result;
}
} // namespace

void decode_q6k_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q6_K block or output");
    const auto* ql = block;
    const auto* qh = block + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
    const auto d_bits = static_cast<std::uint16_t>(block[208] | (block[209] << 8));
    const float d = half_to_float(d_bits);

    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const auto q1 = static_cast<int>((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const auto q2 = static_cast<int>((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const auto q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const auto q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            output[n + l] = d * scales[is + 0] * q1;
            output[n + l + 32] = d * scales[is + 2] * q2;
            output[n + l + 64] = d * scales[is + 4] * q3;
            output[n + l + 96] = d * scales[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        scales += 8;
    }
}

namespace {
template<std::size_t BlockBytes, auto Decode, std::size_t BlockValues = q6k_block_values>
void scalar_rows(const std::uint8_t* block, std::span<const float> input,
                 std::span<float> output) {
    std::array<float, BlockValues> decoded;
    for (float& value : output) {
        float sum = 0.0f;
        for (std::size_t base = 0; base < input.size(); base += BlockValues) {
            Decode(block, decoded.data());
            for (std::size_t i = 0; i < decoded.size(); ++i)
                sum += decoded[i] * input[base + i];
            block += BlockBytes;
        }
        value = sum;
    }
}

#ifdef POCKETFORGE_MATVEC_AVX2
// Store two tokens together in column order so each packed add updates both sums.
__attribute__((target("avx2"), always_inline))
inline void store_token_products(float* output, __m256 first, __m256 second) {
    const auto even = _mm256_unpacklo_ps(first, second);
    const auto odd = _mm256_unpackhi_ps(first, second);
    _mm256_store_ps(output, _mm256_permute2f128_ps(even, odd, 0x20));
    _mm256_store_ps(output + 8, _mm256_permute2f128_ps(even, odd, 0x31));
}

__attribute__((target("avx2"), always_inline))
inline __m128 load_token_products(const float* products) {
    return _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(products)));
}

// Q4_K and Q5_K share packed scales, minima and pairs of 32-column groups.
// Q5_K inserts 32 high-bit bytes between the scales and the nibble stripes.
template<std::size_t BlockBytes, auto Decode, bool Paired = false>
__attribute__((target("avx2")))
void avx2_q45_rows(const std::uint8_t* weights, std::span<const float> input,
                   std::span<float> output, std::span<const float> second_input = {},
                   std::span<float> second_output = {}) {
    constexpr std::size_t tile = 4;
    constexpr std::size_t products_per_column = Paired ? 2 : 1;
    constexpr std::size_t nibble_offset = BlockBytes - 128;
    const std::size_t stride = input.size() / q6k_block_values * BlockBytes;
    std::size_t row = 0;
    for (; output.size() - row >= tile; row += tile) {
        __m128 s0 = _mm_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        const auto* block = weights + row * stride;
        for (std::size_t base = 0; base < input.size(); base += q6k_block_values) {
            alignas(32) float products[tile][q6k_block_values * products_per_column];
            for (std::size_t r = 0; r < tile; ++r) {
                const auto* b = block + r * stride;
                const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                const float dmin = half_to_float(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
                __m256i upper{};
                if constexpr (BlockBytes == q5k_block_bytes)
                    upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16));
                for (int g = 0; g < 8; g += 2) {
                    std::uint8_t sc0, min0, sc1, min1;
                    get_scale_min_k4(g, b + 4, sc0, min0);
                    get_scale_min_k4(g + 1, b + 4, sc1, min1);
                    const auto gain0 = _mm256_set1_ps(d * sc0);
                    const auto gain1 = _mm256_set1_ps(d * sc1);
                    const auto bias0 = _mm256_set1_ps(dmin * min0);
                    const auto bias1 = _mm256_set1_ps(dmin * min1);
                    const auto* stripe = b + nibble_offset + (g / 2) * 32;
                    alignas(32) std::uint8_t low_weights[32], high_weights[32];
                    if constexpr (BlockBytes == q5k_block_bytes) {
                        const auto packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stripe));
                        const auto mask = _mm256_set1_epi8(15);
                        const auto lo = _mm256_and_si256(packed, mask);
                        const auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                        const auto extra_lo = _mm256_slli_epi16(_mm256_and_si256(upper, _mm256_set1_epi8(1)), 4);
                        const auto extra_hi = _mm256_slli_epi16(_mm256_and_si256(upper, _mm256_set1_epi8(2)), 3);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(low_weights), _mm256_or_si256(lo, extra_lo));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(high_weights), _mm256_or_si256(hi, extra_hi));
                        upper = _mm256_srli_epi16(upper, 2);
                    }
                    for (int j = 0; j < 32; j += 8) {
                        __m256i lo, hi;
                        if constexpr (BlockBytes == q5k_block_bytes) {
                            lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(low_weights + j)));
                            hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(high_weights + j)));
                        } else {
                            const auto packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(stripe + j));
                            const auto bytes = _mm256_cvtepu8_epi32(packed);
                            lo = _mm256_and_si256(bytes, _mm256_set1_epi32(15));
                            hi = _mm256_srli_epi32(bytes, 4);
                        }
                        const auto w0 = _mm256_sub_ps(_mm256_mul_ps(gain0, _mm256_cvtepi32_ps(lo)), bias0);
                        const auto w1 = _mm256_sub_ps(_mm256_mul_ps(gain1, _mm256_cvtepi32_ps(hi)), bias1);
                        const int col = g * 32 + j;
                        const auto* x = input.data() + base + col;
                        const auto p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(x));
                        const auto p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(x + 32));
                        if constexpr (Paired) {
                            const auto* y = second_input.data() + base + col;
                            store_token_products(products[r] + 2 * col, p0,
                                                 _mm256_mul_ps(w0, _mm256_loadu_ps(y)));
                            store_token_products(products[r] + 2 * (col + 32), p1,
                                                 _mm256_mul_ps(w1, _mm256_loadu_ps(y + 32)));
                        } else {
                            _mm256_store_ps(products[r] + col, p0);
                            _mm256_store_ps(products[r] + col + 32, p1);
                        }
                    }
                }
            }
            // Each active lane keeps the reference's sequential column order.
            for (std::size_t col = 0; col < q6k_block_values; ++col) {
                if constexpr (Paired) {
                    s0 = _mm_add_ps(s0, load_token_products(products[0] + 2 * col));
                    s1 = _mm_add_ps(s1, load_token_products(products[1] + 2 * col));
                    s2 = _mm_add_ps(s2, load_token_products(products[2] + 2 * col));
                    s3 = _mm_add_ps(s3, load_token_products(products[3] + 2 * col));
                } else {
                    s0 = _mm_add_ss(s0, _mm_load_ss(products[0] + col));
                    s1 = _mm_add_ss(s1, _mm_load_ss(products[1] + col));
                    s2 = _mm_add_ss(s2, _mm_load_ss(products[2] + col));
                    s3 = _mm_add_ss(s3, _mm_load_ss(products[3] + col));
                }
            }
            block += BlockBytes;
        }
        _mm_store_ss(output.data() + row, s0);
        _mm_store_ss(output.data() + row + 1, s1);
        _mm_store_ss(output.data() + row + 2, s2);
        _mm_store_ss(output.data() + row + 3, s3);
        if constexpr (Paired) {
            _mm_store_ss(second_output.data() + row, _mm_shuffle_ps(s0, s0, _MM_SHUFFLE(1, 1, 1, 1)));
            _mm_store_ss(second_output.data() + row + 1, _mm_shuffle_ps(s1, s1, _MM_SHUFFLE(1, 1, 1, 1)));
            _mm_store_ss(second_output.data() + row + 2, _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(1, 1, 1, 1)));
            _mm_store_ss(second_output.data() + row + 3, _mm_shuffle_ps(s3, s3, _MM_SHUFFLE(1, 1, 1, 1)));
        }
    }
    if (row < output.size()) {
        scalar_rows<BlockBytes, Decode>(weights + row * stride, input, output.subspan(row));
        if constexpr (Paired)
            scalar_rows<BlockBytes, Decode>(weights + row * stride, second_input, second_output.subspan(row));
    }
}

// Keep the scalar column order across groups and blocks for each token.
template<bool Paired = false>
__attribute__((target("avx2")))
void avx2_q6_rows(const std::uint8_t* block, std::span<const float> input,
                  std::span<float> output, std::span<const float> second_input = {},
                  std::span<float> second_output = {}) {
    for (std::size_t row = 0; row < output.size(); ++row) {
        float sum = 0.0f;
        float second_sum = 0.0f;
        for (std::size_t base = 0; base < input.size(); base += q6k_block_values) {
            const float d = half_to_float(static_cast<std::uint16_t>(block[208] | (block[209] << 8)));
            for (int half = 0; half < 2; ++half) {
                const auto* low = block + half * 64;
                const auto* high = block + 128 + half * 32;
                // Four groups share the same 32 high-bit bytes. Mask after
                // shifting 16-bit words to discard bits from adjacent bytes.
                auto upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high));
                for (int group = 0; group < 4; ++group) {
                    const auto* packed = low + (group % 2) * 32;
                    auto lower = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
                    if (group >= 2) lower = _mm256_srli_epi16(lower, 4);
                    const auto lo = _mm256_and_si256(lower, _mm256_set1_epi8(15));
                    const auto hi = _mm256_slli_epi16(_mm256_and_si256(upper, _mm256_set1_epi8(3)), 4);
                    const auto q = _mm256_sub_epi8(_mm256_or_si256(lo, hi), _mm256_set1_epi8(32));
                    upper = _mm256_srli_epi16(upper, 2);

                    const int offset = half * 128 + group * 32;
                    alignas(32) float products[32];
                    alignas(32) float second_products[32];
                    for (int part = 0; part < 2; ++part) {
                        auto bytes = part ? _mm256_extracti128_si256(q, 1) : _mm256_castsi256_si128(q);
                        const auto scale = std::bit_cast<std::int8_t>(block[192 + offset / 16 + part]);
                        const auto gain = _mm256_set1_ps(d * scale);
                        for (int j = 0; j < 16; j += 8) {
                            const int lane = part * 16 + j;
                            const auto weights = _mm256_mul_ps(gain, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)));
                            const auto x = _mm256_loadu_ps(input.data() + base + offset + lane);
                            _mm256_store_ps(products + lane, _mm256_mul_ps(weights, x));
                            if constexpr (Paired) {
                                const auto y = _mm256_loadu_ps(second_input.data() + base + offset + lane);
                                _mm256_store_ps(second_products + lane, _mm256_mul_ps(weights, y));
                            }
                            bytes = _mm_srli_si128(bytes, 8);
                        }
                    }
                    for (float product : products) sum += product;
                    if constexpr (Paired)
                        for (float product : second_products) second_sum += product;
                }
            }
            block += q6k_block_bytes;
        }
        output[row] = sum;
        if constexpr (Paired) second_output[row] = second_sum;
    }
}
#endif
} // namespace

bool matvec_avx2_available() noexcept {
#ifdef POCKETFORGE_MATVEC_AVX2
    static const bool available = detect_cpu_features().avx2;
    return available;
#else
    return false;
#endif
}

namespace {
template<std::size_t BlockBytes, auto Decode>
MatvecKernel q45_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                        std::span<float> output, MatvecKernel requested) {
    const auto blocks = weights.size() / BlockBytes;
    if (input.empty() || output.empty() || input.size() % q6k_block_values ||
        weights.size() % BlockBytes || blocks % output.size() ||
        blocks / output.size() != input.size() / q6k_block_values)
        throw std::invalid_argument(BlockBytes == q5k_block_bytes ?
            "invalid Q5_K matrix dimensions or block count" : "invalid Q4_K matrix dimensions or block count");
#ifdef POCKETFORGE_MATVEC_AVX2
    if (requested == MatvecKernel::avx2 && matvec_avx2_available() && output.size() >= 4) {
        avx2_q45_rows<BlockBytes, Decode>(weights.data(), input, output);
        return MatvecKernel::avx2;
    }
#else
    (void)requested;
#endif
    scalar_rows<BlockBytes, Decode>(weights.data(), input, output);
    return MatvecKernel::scalar;
}
} // namespace

MatvecKernel q4k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                        std::span<float> output, MatvecKernel requested) {
    return q45_matvec<q4k_block_bytes, decode_q4k_block>(weights, input, output, requested);
}

MatvecKernel q5k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                        std::span<float> output, MatvecKernel requested) {
    return q45_matvec<q5k_block_bytes, decode_q5k_block>(weights, input, output, requested);
}

Q6Kernel q6k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                    std::span<float> output, Q6Kernel requested) {
    if (input.empty() || output.empty() || input.size() % q6k_block_values ||
        weights.size() % q6k_block_bytes)
        throw std::invalid_argument("invalid Q6_K matrix dimensions");
    const auto blocks = weights.size() / q6k_block_bytes;
    if (blocks % output.size() || blocks / output.size() != input.size() / q6k_block_values)
        throw std::invalid_argument("Q6_K block count disagrees with matrix dimensions");
#ifdef POCKETFORGE_MATVEC_AVX2
    if (requested == Q6Kernel::avx2 && q6k_avx2_available()) {
        avx2_q6_rows(weights.data(), input, output);
        return Q6Kernel::avx2;
    }
#else
    (void)requested;
#endif
    scalar_rows<q6k_block_bytes, decode_q6k_block>(weights.data(), input, output);
    return Q6Kernel::scalar;
}

void decode_q4k_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q4_K block or output");
    const float d = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
    const float min = half_to_float(static_cast<std::uint16_t>(block[2] | (block[3] << 8)));
    const auto* scales = block + 4;
    const auto* qs = block + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, scales, sc0, m0);
        const float d1 = d * sc0;
        const float m1f = min * m0;
        get_scale_min_k4(is + 1, scales, sc1, m1);
        const float d2 = d * sc1;
        const float m2f = min * m1;
        for (int l = 0; l < 32; ++l) *output++ = d1 * (qs[l] & 0x0f) - m1f;
        for (int l = 0; l < 32; ++l) *output++ = d2 * (qs[l] >> 4) - m2f;
        qs += 32;
        is += 2;
    }
}

void decode_q5k_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q5_K block or output");
    const float d = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
    const float min = half_to_float(static_cast<std::uint16_t>(block[2] | (block[3] << 8)));
    const auto* scales = block + 4;
    const auto* qh = block + 16;
    const auto* ql = block + 48;
    int is = 0;
    std::uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, scales, sc0, m0);
        const float d1 = d * sc0;
        const float m1f = min * m0;
        get_scale_min_k4(is + 1, scales, sc1, m1);
        const float d2 = d * sc1;
        const float m2f = min * m1;
        for (int l = 0; l < 32; ++l) *output++ = d1 * ((ql[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0)) - m1f;
        for (int l = 0; l < 32; ++l) *output++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2f;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void decode_q5_0_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q5_0 block or output");
    const float d = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
    std::uint32_t qh = 0;
    std::memcpy(&qh, block + 2, sizeof(qh));
    const auto* qs = block + 6;
    for (int j = 0; j < 16; ++j) {
        const std::uint8_t xh0 = static_cast<std::uint8_t>(((qh >> j) << 4) & 0x10u);
        const std::uint8_t xh1 = static_cast<std::uint8_t>((qh >> (j + 12)) & 0x10u);
        const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh0) - 16;
        const int x1 = static_cast<int>((qs[j] >> 4) | xh1) - 16;
        output[j] = d * static_cast<float>(x0);
        output[j + 16] = d * static_cast<float>(x1);
    }
}

void decode_q5_1_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q5_1 block or output");
    const float d = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
    const float m = half_to_float(static_cast<std::uint16_t>(block[2] | (block[3] << 8)));
    std::uint32_t qh = 0;
    std::memcpy(&qh, block + 4, sizeof(qh));
    const auto* qs = block + 8;
    for (int j = 0; j < 16; ++j) {
        const std::uint8_t xh0 = static_cast<std::uint8_t>(((qh >> j) << 4) & 0x10u);
        const std::uint8_t xh1 = static_cast<std::uint8_t>((qh >> (j + 12)) & 0x10u);
        const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh0);
        const int x1 = static_cast<int>((qs[j] >> 4) | xh1);
        output[j] = d * static_cast<float>(x0) + m;
        output[j + 16] = d * static_cast<float>(x1) + m;
    }
}

void decode_q8_0_block(const std::uint8_t* block, float* output) {
    if (!block || !output) throw std::invalid_argument("null Q8_0 block or output");
    const float d = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
    const auto* qs = reinterpret_cast<const std::int8_t*>(block + 2);
    for (int j = 0; j < 32; ++j)
        output[j] = d * static_cast<float>(qs[j]);
}

std::vector<float> read_qwen35_embedding(
    const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t token_id) {
    const auto found = directory.tensors.find("token_embd.weight");
    if (found == directory.tensors.end()) throw std::runtime_error("missing token_embd.weight");
    const Tensor& tensor = found->second;
    const auto hidden_it = directory.integers.find("qwen35.embedding_length");
    if (hidden_it == directory.integers.end() || tensor.shape.size() != 2 ||
        tensor.shape[0] != hidden_it->second ||
        (tensor.encoding != Encoding::q4_k && tensor.encoding != Encoding::q5_k && tensor.encoding != Encoding::q6_k))
        throw std::runtime_error("token_embd.weight is not a supported Qwen3.5 embedding table");
    return read_row(model_path, directory, tensor, token_id);
}

std::vector<float> read_quantized_tensor_row(
    const std::filesystem::path& model_path, const Directory& directory,
    const std::string& tensor_name, std::uint64_t row_index) {
    const auto found = directory.tensors.find(tensor_name);
    if (found == directory.tensors.end()) throw std::runtime_error("missing tensor " + tensor_name);
    return read_row(model_path, directory, found->second, row_index);
}

namespace {
const Tensor& find_quantized_matrix(const Directory& directory, const std::string& tensor_name) {
    const auto found = directory.tensors.find(tensor_name);
    if (found == directory.tensors.end()) throw std::runtime_error("missing tensor " + tensor_name);
    const Tensor& tensor = found->second;
    std::uint64_t req_block = q6k_block_values;
    switch (tensor.encoding) {
    case Encoding::q5_0:
    case Encoding::q5_1:
    case Encoding::q8_0:
        req_block = legacy_block_values;
        break;
    case Encoding::q4_k:
    case Encoding::q5_k:
    case Encoding::q6_k:
        req_block = q6k_block_values;
        break;
    default:
        throw std::runtime_error("quantized_matvec unsupported encoding for " + tensor_name);
    }
    if (tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0 ||
        tensor.shape[0] % req_block != 0)
        throw std::runtime_error("quantized_matvec requires a rank-2 matrix with aligned input width");
    return tensor;
}

std::size_t matvec_profile_index(Encoding encoding) {
    switch (encoding) {
    case Encoding::q4_k: return 0;
    case Encoding::q5_k: return 1;
    case Encoding::q6_k: return 2;
    case Encoding::q5_0: return 3;
    case Encoding::q5_1: return 4;
    case Encoding::q8_0: return 5;
    default: return 0;
    }
}

bool is_legacy_32_encoding(Encoding encoding) noexcept {
    return encoding == Encoding::q5_0 || encoding == Encoding::q5_1 || encoding == Encoding::q8_0;
}

void validate_matvec_dimensions(const Tensor& tensor, std::span<const float> input,
                                std::span<const float> output) {
    if (tensor.shape[0] != input.size() || tensor.shape[1] != output.size())
        throw std::invalid_argument("quantized_matvec dimensions do not match input and output buffers");
}
// Q8_K uses one signed scale per block. 16-element sums feed Q6_K zero points
// directly and pair into 32-element group sums for Q4_K and Q5_K minima.
struct Q8KActivationBlock {
    float scale = 0.0f;
    alignas(32) std::int8_t values[q6k_block_values]{};
    alignas(32) std::int16_t bsums[16]{};

    int group_sum(int group) const noexcept {
        return static_cast<int>(bsums[2 * group]) + static_cast<int>(bsums[2 * group + 1]);
    }
};

#ifdef POCKETFORGE_MATVEC_AVX2
__attribute__((target("avx2")))
void avx2_quantize_q8k_block(const float* src, Q8KActivationBlock& block) {
    const auto abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const auto v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    auto vmax0 = _mm256_setzero_ps(), vmax1 = _mm256_setzero_ps();
    auto vmax2 = _mm256_setzero_ps(), vmax3 = _mm256_setzero_ps();
    auto finite_mask = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (std::size_t i = 0; i < q6k_block_values; i += 32) {
        const auto f0 = _mm256_loadu_ps(src + i);
        const auto f1 = _mm256_loadu_ps(src + i + 8);
        const auto f2 = _mm256_loadu_ps(src + i + 16);
        const auto f3 = _mm256_loadu_ps(src + i + 24);
        const auto a0 = _mm256_and_ps(f0, abs_mask);
        const auto a1 = _mm256_and_ps(f1, abs_mask);
        const auto a2 = _mm256_and_ps(f2, abs_mask);
        const auto a3 = _mm256_and_ps(f3, abs_mask);
        finite_mask = _mm256_and_ps(finite_mask,
            _mm256_and_ps(_mm256_cmp_ps(a0, v_inf, _CMP_LT_OQ), _mm256_cmp_ps(a1, v_inf, _CMP_LT_OQ)));
        finite_mask = _mm256_and_ps(finite_mask,
            _mm256_and_ps(_mm256_cmp_ps(a2, v_inf, _CMP_LT_OQ), _mm256_cmp_ps(a3, v_inf, _CMP_LT_OQ)));
        vmax0 = _mm256_max_ps(vmax0, a0);
        vmax1 = _mm256_max_ps(vmax1, a1);
        vmax2 = _mm256_max_ps(vmax2, a2);
        vmax3 = _mm256_max_ps(vmax3, a3);
    }
    if (_mm256_movemask_ps(finite_mask) != 0xFF)
        throw std::invalid_argument("Q8_K activation must be finite");
    auto vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    auto m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    const float amax = _mm_cvtss_f32(m128);
    if (amax == 0.0f) {
        block.scale = 0.0f;
        std::fill(std::begin(block.values), std::end(block.values), std::int8_t{0});
        std::fill(std::begin(block.bsums), std::end(block.bsums), std::int16_t{0});
        return;
    }
    const float inverse = -127.0f / amax;
    if (!std::isfinite(inverse)) {
        block.scale = amax / -127.0f;
        std::fill(std::begin(block.bsums), std::end(block.bsums), std::int16_t{0});
        for (std::size_t i = 0; i < q6k_block_values; ++i) {
            const int quantized = static_cast<int>(std::nearbyint((src[i] / amax) * -127.0f));
            const auto q = static_cast<std::int8_t>(std::clamp(quantized, -127, 127));
            block.values[i] = q;
            block.bsums[i / 16] = static_cast<std::int16_t>(block.bsums[i / 16] + q);
        }
        return;
    }
    block.scale = 1.0f / inverse;
    const auto vinv = _mm256_set1_ps(inverse);
    const auto vzero = _mm256_setzero_si256();
    const auto vmin_i8 = _mm256_set1_epi8(-127);
    const auto v80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const auto vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (std::size_t i = 0; i < q6k_block_values; i += 32) {
        const auto q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), vinv));
        const auto q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv));
        const auto q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 16), vinv));
        const auto q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 24), vinv));
        const auto p = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
        const auto q_vec = _mm256_max_epi8(_mm256_permutevar8x32_epi32(p, vperm), vmin_i8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(block.values + i), q_vec);
        const auto sad = _mm256_sad_epu8(_mm256_xor_si256(q_vec, v80), vzero);
        const auto lo128 = _mm256_castsi256_si128(sad);
        const auto hi128 = _mm256_extracti128_si256(sad, 1);
        block.bsums[(i >> 4) + 0] = static_cast<std::int16_t>(
            _mm_cvtsi128_si32(_mm_add_epi32(lo128, _mm_srli_si128(lo128, 8))) - 2048);
        block.bsums[(i >> 4) + 1] = static_cast<std::int16_t>(
            _mm_cvtsi128_si32(_mm_add_epi32(hi128, _mm_srli_si128(hi128, 8))) - 2048);
    }
}
#endif

void quantize_q8k_activation(std::span<const float> input, std::vector<Q8KActivationBlock>& blocks) {
    const std::size_t count = input.size() / q6k_block_values;
    blocks.resize(count);
#ifdef POCKETFORGE_MATVEC_AVX2
    if (matvec_avx2_available()) {
        for (std::size_t blk = 0; blk < count; ++blk)
            avx2_quantize_q8k_block(input.data() + blk * q6k_block_values, blocks[blk]);
        return;
    }
#endif
    for (auto& block : blocks) {
        block.scale = 0.0f;
        std::fill(std::begin(block.bsums), std::end(block.bsums), std::int16_t{0});
        float peak = 0.0f;
        for (float value : input.first(q6k_block_values)) {
            if (!std::isfinite(value))
                throw std::invalid_argument("Q8_K activation must be finite");
            if (std::abs(value) > std::abs(peak)) peak = value;
        }
        if (peak != 0.0f) {
            const float inverse = -127.0f / peak;
            // Division by peak directly also handles tiny finite blocks where
            // the reciprocal scale would overflow.
            const bool finite_inverse = std::isfinite(inverse);
            block.scale = finite_inverse ? 1.0f / inverse : peak / -127.0f;
            for (std::size_t i = 0; i < q6k_block_values; ++i) {
                const float scaled = finite_inverse ? input[i] * inverse : (input[i] / peak) * -127.0f;
                // Round to nearest even under the engine's default FP environment.
                const int quantized = static_cast<int>(std::nearbyint(scaled));
                const auto q = static_cast<std::int8_t>(std::clamp(quantized, -127, 127));
                block.values[i] = q;
                block.bsums[i / 16] = static_cast<std::int16_t>(block.bsums[i / 16] + q);
            }
        } else {
            std::fill(std::begin(block.values), std::end(block.values), std::int8_t{0});
        }
        input = input.subspan(q6k_block_values);
    }
}

void quantize_q8k_block_major(std::span<const std::span<const float>> inputs,
                              std::size_t blocks, std::vector<Q8KActivationBlock>& flat_buf,
                              std::size_t workers, ThreadPool* pool) {
    const std::size_t count = inputs.size();
    flat_buf.resize(count * blocks);
#ifdef POCKETFORGE_MATVEC_AVX2
    if (matvec_avx2_available()) {
        const std::span<Q8KActivationBlock> flat_span(flat_buf);
        const auto quantize_token = [&](std::size_t t) {
            const float* src = inputs[t].data();
            for (std::size_t blk = 0; blk < blocks; ++blk)
                avx2_quantize_q8k_block(src + blk * q6k_block_values, flat_span[blk * count + t]);
        };
        if (pool && workers > 1 && count >= 16) {
            const std::size_t nworkers = std::min(workers, pool->worker_count());
            pool->parallel_for([&](std::size_t worker, std::size_t) {
                if (worker >= nworkers) return;
                const std::size_t begin = (count * worker) / nworkers;
                const std::size_t end = (count * (worker + 1)) / nworkers;
                for (std::size_t t = begin; t < end; ++t) quantize_token(t);
            });
        } else {
            for (std::size_t t = 0; t < count; ++t) quantize_token(t);
        }
        return;
    }
#endif
    (void)workers;
    (void)pool;
    thread_local std::vector<Q8KActivationBlock> single_buf;
    for (std::size_t t = 0; t < count; ++t) {
        quantize_q8k_activation(inputs[t], single_buf);
        for (std::size_t blk = 0; blk < blocks; ++blk)
            flat_buf[blk * count + t] = single_buf[blk];
    }
}

void q6_q8k_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                 std::span<float> output) {
    for (float& value : output) {
        std::array<float, 8> lanes{};
        for (const auto& activation : input) {
            std::array<int, 8> products{};
            for (int group = 0; group < 16; ++group) {
                const int plane = (group % 8) / 2;
                const int half = group / 8;
                const int offset = (group % 2) * 16;
                const int scale = static_cast<std::int8_t>(weights[192 + group]);
                const auto* low = weights + half * 64 + (plane % 2) * 32 + offset;
                const auto* high = weights + 128 + half * 32 + offset;
                const auto* quantized = activation.values + group * 16;
                int activation_sum = 0;
                for (int i = 0; i < 16; ++i) {
                    const int code = ((low[i] >> (4 * (plane / 2))) & 15) |
                                     (((high[i] >> (2 * plane)) & 3) << 4);
                    products[offset / 4 + i / 4] += scale * code * quantized[i];
                    activation_sum += quantized[i];
                }
                // GGML's x86 reduction applies the unsigned code's zero point
                // to one lane per pair of 16-column scale groups.
                products[group / 2] -= 32 * scale * activation_sum;
            }
            const float scale = activation.scale * half_to_float(weights[208] | (weights[209] << 8));
            for (std::size_t i = 0; i < lanes.size(); ++i)
                lanes[i] = std::fma(scale, static_cast<float>(products[i]), lanes[i]);
            weights += q6k_block_bytes;
        }
        const float even = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
        const float odd = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
        value = even + odd;
    }
}

template<bool Q4>
void q45_q8k_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                  std::span<float> output) {
    for (float& value : output) {
        std::array<float, 8> lanes{};
        std::array<float, 4> minimum_lanes{};
        float offset = 0.0f;
        for (const auto& activation : input) {
            const auto* packed_scales = weights + 4;
            const auto* high_bits = weights + 16;
            const auto* nibbles = weights + (Q4 ? 16 : 48);
            std::array<int, 8> products{};
            std::array<int, 4> minimum_sums{};
            // Match the eight integer lanes and final reduction of the GGML x86 AVX2 dot.
            for (int group = 0; group < 8; ++group) {
                std::uint8_t scale, minimum;
                get_scale_min_k4(group, packed_scales, scale, minimum);
                minimum_sums[group / 2] += minimum * activation.group_sum(group);
                const auto* packed = nibbles + (group / 2) * 32;
                const auto* quantized = activation.values + group * 32;
                const int shift = (group % 2) * 4;
                for (int lane = 0; lane < 8; ++lane) {
                    int group_product = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int column = lane * 4 + j;
                        const int low = (packed[column] >> shift) & 15;
                        const int high = Q4 ? 0 : ((high_bits[column] >> group) & 1) * 16;
                        group_product += (low + high) * quantized[column];
                    }
                    products[lane] += scale * group_product;
                }
            }
            const float scale = activation.scale * half_to_float(weights[0] | (weights[1] << 8));
            const float minimum = -activation.scale * half_to_float(weights[2] | (weights[3] << 8));
            if constexpr (Q4) {
                for (std::size_t i = 0; i < minimum_lanes.size(); ++i)
                    minimum_lanes[i] = std::fma(minimum, static_cast<float>(minimum_sums[i]), minimum_lanes[i]);
            } else {
                const int sum = (minimum_sums[0] + minimum_sums[1]) + (minimum_sums[2] + minimum_sums[3]);
                offset += minimum * static_cast<float>(sum);
            }
            for (std::size_t i = 0; i < lanes.size(); ++i)
                lanes[i] = std::fma(scale, static_cast<float>(products[i]), lanes[i]);
            weights += Q4 ? q4k_block_bytes : q5k_block_bytes;
        }
        if constexpr (Q4)
            offset = (minimum_lanes[0] + minimum_lanes[2]) + (minimum_lanes[1] + minimum_lanes[3]);
        const float even = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
        const float odd = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
        value = (even + odd) + offset;
    }
}

#ifdef POCKETFORGE_MATVEC_AVX2
__attribute__((always_inline))
inline void unpack_q45_scales(const std::uint8_t* p, std::uint8_t sc[8], std::uint8_t mn[8]) {
    std::uint32_t km0, km1, km2;
    std::memcpy(&km0, p, 4);
    std::memcpy(&km1, p + 4, 4);
    std::memcpy(&km2, p + 8, 4);
    const std::uint32_t sc_lo = km0 & 0x3f3f3f3fu;
    const std::uint32_t mn_lo = km1 & 0x3f3f3f3fu;
    const std::uint32_t sc_hi = (km2 & 0x0f0f0f0fu) | (((km0 >> 6) & 0x03030303u) << 4);
    const std::uint32_t mn_hi = ((km2 >> 4) & 0x0f0f0f0fu) | (((km1 >> 6) & 0x03030303u) << 4);
    std::memcpy(sc, &sc_lo, 4);
    std::memcpy(sc + 4, &sc_hi, 4);
    std::memcpy(mn, &mn_lo, 4);
    std::memcpy(mn + 4, &mn_hi, 4);
}

__attribute__((target("avx2,fma"), always_inline))
inline float hsum_ps(__m256 v) {
    auto sums = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sums = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
    sums = _mm_add_ss(sums, _mm_movehdup_ps(sums));
    return _mm_cvtss_f32(sums);
}

// 4-row tiled AVX2+FMA Q4_K / Q5_K x Q8_K. Loads each Q8_K block once per tile.
template<bool Q4>
__attribute__((target("avx2,fma")))
void avx2_q45_q8k_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                       std::span<float> output) {
    constexpr std::size_t BlockBytes = Q4 ? q4k_block_bytes : q5k_block_bytes;
    constexpr std::size_t NibbleOffset = Q4 ? 16 : 48;
    const std::size_t stride = input.size() * BlockBytes;
    const auto mask = _mm256_set1_epi8(15);
    const auto bit1 = _mm256_set1_epi8(1);
    const auto bit2 = _mm256_set1_epi8(2);

    std::size_t row = 0;
    for (; output.size() - row >= 4; row += 4) {
        __m256 scaled_products[4]{_mm256_setzero_ps(), _mm256_setzero_ps(),
                                  _mm256_setzero_ps(), _mm256_setzero_ps()};
        std::array<float, 4> scaled_minima{};
        const std::uint8_t* row_ptr = weights + row * stride;
        for (std::size_t blk = 0; blk < input.size(); ++blk) {
            const auto& activation = input[blk];
            const std::size_t off = blk * BlockBytes;
            const std::uint8_t* b[4]{row_ptr + off, row_ptr + stride + off,
                                     row_ptr + 2 * stride + off, row_ptr + 3 * stride + off};
            __m256i products[4]{_mm256_setzero_si256(), _mm256_setzero_si256(),
                                _mm256_setzero_si256(), _mm256_setzero_si256()};
            int min_sums[4]{};
            __m256i upper[4]{};
            std::uint8_t sc[4][8], mn[4][8];
            for (int r = 0; r < 4; ++r) {
                if (blk + 2 < input.size())
                    _mm_prefetch(reinterpret_cast<const char*>(b[r] + 2 * BlockBytes), _MM_HINT_T0);
                unpack_q45_scales(b[r] + 4, sc[r], mn[r]);
                if constexpr (!Q4)
                    upper[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[r] + 16));
            }
            for (int pair = 0; pair < 4; ++pair) {
                const int group = 2 * pair;
                const auto q8_lo = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(activation.values + group * 32));
                const auto q8_hi = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(activation.values + (group + 1) * 32));
                const int gs0 = activation.group_sum(group);
                const int gs1 = activation.group_sum(group + 1);
                for (int r = 0; r < 4; ++r) {
                    min_sums[r] += mn[r][group] * gs0 + mn[r][group + 1] * gs1;

                    const auto packed = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(b[r] + NibbleOffset + pair * 32));
                    auto lo = _mm256_and_si256(packed, mask);
                    auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                    if constexpr (!Q4) {
                        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(upper[r], bit1), 4));
                        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(upper[r], bit2), 3));
                        upper[r] = _mm256_srli_epi16(upper[r], 2);
                    }
                    const auto dot0 = _mm256_maddubs_epi16(lo, q8_lo);
                    const auto dot1 = _mm256_maddubs_epi16(hi, q8_hi);
                    products[r] = _mm256_add_epi32(products[r], _mm256_add_epi32(
                        _mm256_madd_epi16(dot0, _mm256_set1_epi16(sc[r][group])),
                        _mm256_madd_epi16(dot1, _mm256_set1_epi16(sc[r][group + 1]))));
                }
            }
            for (int r = 0; r < 4; ++r) {
                const float scale = activation.scale * half_to_float(static_cast<std::uint16_t>(b[r][0] | (b[r][1] << 8)));
                const float minimum = -activation.scale * half_to_float(static_cast<std::uint16_t>(b[r][2] | (b[r][3] << 8)));
                scaled_products[r] = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                                                     _mm256_cvtepi32_ps(products[r]), scaled_products[r]);
                scaled_minima[r] = std::fma(minimum, static_cast<float>(min_sums[r]), scaled_minima[r]);
            }
        }
        for (int r = 0; r < 4; ++r)
            output[row + r] = hsum_ps(scaled_products[r]) + scaled_minima[r];
    }

    for (; row < output.size(); ++row) {
        const std::uint8_t* b = weights + row * stride;
        auto scaled_products = _mm256_setzero_ps();
        float scaled_min = 0.0f;
        for (const auto& activation : input) {
            auto products = _mm256_setzero_si256();
            int min_sum = 0;
            __m256i upper{};
            if constexpr (!Q4)
                upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16));
            for (int pair = 0; pair < 4; ++pair) {
                const int group = 2 * pair;
                std::uint8_t scale0, min0, scale1, min1;
                get_scale_min_k4(group, b + 4, scale0, min0);
                get_scale_min_k4(group + 1, b + 4, scale1, min1);
                min_sum += min0 * activation.group_sum(group) + min1 * activation.group_sum(group + 1);
                const auto packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(b + NibbleOffset + pair * 32));
                auto lo = _mm256_and_si256(packed, mask);
                auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                if constexpr (!Q4) {
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(upper, bit1), 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(upper, bit2), 3));
                    upper = _mm256_srli_epi16(upper, 2);
                }
                const auto dot0 = _mm256_maddubs_epi16(lo, _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(activation.values + group * 32)));
                const auto dot1 = _mm256_maddubs_epi16(hi, _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(activation.values + (group + 1) * 32)));
                products = _mm256_add_epi32(products, _mm256_add_epi32(
                    _mm256_madd_epi16(dot0, _mm256_set1_epi16(scale0)),
                    _mm256_madd_epi16(dot1, _mm256_set1_epi16(scale1))));
            }
            const float scale = activation.scale * half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
            const float minimum = -activation.scale * half_to_float(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
            scaled_products = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                                              _mm256_cvtepi32_ps(products), scaled_products);
            scaled_min = std::fma(minimum, static_cast<float>(min_sum), scaled_min);
            b += BlockBytes;
        }
        output[row] = hsum_ps(scaled_products) + scaled_min;
    }
}

// 4-row tiled AVX2+FMA Q6_K x Q8_K. Uses precomputed 16-element activation sums
// to apply the unsigned 6-bit zero point (-32) without unpacking inside the dot loop.
__attribute__((target("avx2,fma")))
void avx2_q6k_q8k_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                       std::span<float> output) {
    const std::size_t stride = input.size() * q6k_block_bytes;
    const auto mask_lo = _mm256_set1_epi8(15);
    const auto mask_hi = _mm256_set1_epi8(3);

    std::size_t row = 0;
    for (; output.size() - row >= 4; row += 4) {
        __m256 scaled_products[4]{_mm256_setzero_ps(), _mm256_setzero_ps(),
                                  _mm256_setzero_ps(), _mm256_setzero_ps()};
        const std::uint8_t* row_ptr = weights + row * stride;
        for (std::size_t blk = 0; blk < input.size(); ++blk) {
            const auto& activation = input[blk];
            const std::size_t off = blk * q6k_block_bytes;
            const std::uint8_t* b[4]{row_ptr + off, row_ptr + stride + off,
                                     row_ptr + 2 * stride + off, row_ptr + 3 * stride + off};
            __m256i products[4]{_mm256_setzero_si256(), _mm256_setzero_si256(),
                                _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int half = 0; half < 2; ++half) {
                __m256i upper[4];
                for (int r = 0; r < 4; ++r) {
                    if (half == 0 && blk + 2 < input.size())
                        _mm_prefetch(reinterpret_cast<const char*>(b[r] + 2 * q6k_block_bytes), _MM_HINT_T0);
                    upper[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[r] + 128 + half * 32));
                }
                for (int group = 0; group < 4; ++group) {
                    const int elem_off = half * 128 + group * 32;
                    const int sc_off = 192 + half * 8 + group * 2;
                    const int ql_off = half * 64 + (group & 1) * 32;
                    const auto q8 = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(activation.values + elem_off));
                    for (int r = 0; r < 4; ++r) {
                        auto lower = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[r] + ql_off));
                        if (group >= 2) lower = _mm256_srli_epi16(lower, 4);
                        const auto lo = _mm256_and_si256(lower, mask_lo);
                        const auto hi = _mm256_slli_epi16(_mm256_and_si256(upper[r], mask_hi), 4);
                        const auto q = _mm256_or_si256(lo, hi);
                        upper[r] = _mm256_srli_epi16(upper[r], 2);
                        const auto dot = _mm256_maddubs_epi16(q, q8);
                        const auto* sc = reinterpret_cast<const std::int8_t*>(b[r] + sc_off);
                        const auto scale_vec = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                        products[r] = _mm256_add_epi32(products[r], _mm256_madd_epi16(dot, scale_vec));
                    }
                }
            }
            const auto bsums = _mm256_load_si256(reinterpret_cast<const __m256i*>(activation.bsums));
            for (int r = 0; r < 4; ++r) {
                const auto sc16 = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[r] + 192)));
                const auto zp = _mm256_madd_epi16(sc16, bsums);
                products[r] = _mm256_sub_epi32(products[r], _mm256_slli_epi32(zp, 5));
                const float scale = activation.scale * half_to_float(static_cast<std::uint16_t>(b[r][208] | (b[r][209] << 8)));
                scaled_products[r] = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                                                     _mm256_cvtepi32_ps(products[r]), scaled_products[r]);
            }
        }
        for (int r = 0; r < 4; ++r)
            output[row + r] = hsum_ps(scaled_products[r]);
    }

    for (; row < output.size(); ++row) {
        const std::uint8_t* b = weights + row * stride;
        auto scaled_products = _mm256_setzero_ps();
        for (const auto& activation : input) {
            auto products = _mm256_setzero_si256();
            for (int half = 0; half < 2; ++half) {
                auto upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 128 + half * 32));
                for (int group = 0; group < 4; ++group) {
                    const int elem_off = half * 128 + group * 32;
                    const int sc_off = 192 + half * 8 + group * 2;
                    const int ql_off = half * 64 + (group & 1) * 32;
                    auto lower = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + ql_off));
                    if (group >= 2) lower = _mm256_srli_epi16(lower, 4);
                    const auto q = _mm256_or_si256(
                        _mm256_and_si256(lower, mask_lo),
                        _mm256_slli_epi16(_mm256_and_si256(upper, mask_hi), 4));
                    upper = _mm256_srli_epi16(upper, 2);
                    const auto q8 = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(activation.values + elem_off));
                    const auto dot = _mm256_maddubs_epi16(q, q8);
                    const auto* sc = reinterpret_cast<const std::int8_t*>(b + sc_off);
                    const auto scale_vec = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                    products = _mm256_add_epi32(products, _mm256_madd_epi16(dot, scale_vec));
                }
            }
            const auto bsums = _mm256_load_si256(reinterpret_cast<const __m256i*>(activation.bsums));
            const auto sc16 = _mm256_cvtepi8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)));
            products = _mm256_sub_epi32(products, _mm256_slli_epi32(_mm256_madd_epi16(sc16, bsums), 5));
            const float scale = activation.scale * half_to_float(static_cast<std::uint16_t>(b[208] | (b[209] << 8)));
            scaled_products = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                                              _mm256_cvtepi32_ps(products), scaled_products);
            b += q6k_block_bytes;
        }
        output[row] = hsum_ps(scaled_products);
    }
}

// Paired 2-token Q4_K / Q5_K x Q8_K: unpacks each weight row once for both tokens.
template<bool Q4>
__attribute__((target("avx2,fma")))
void avx2_q45_q8k_rows_pair(const std::uint8_t* weights,
                            std::span<const Q8KActivationBlock> first_in,
                            std::span<const Q8KActivationBlock> second_in,
                            std::span<float> first_out, std::span<float> second_out) {
    constexpr std::size_t BlockBytes = Q4 ? q4k_block_bytes : q5k_block_bytes;
    constexpr std::size_t NibbleOffset = Q4 ? 16 : 48;
    const auto mask = _mm256_set1_epi8(15);
    const auto bit1 = _mm256_set1_epi8(1);
    const auto bit2 = _mm256_set1_epi8(2);
    const std::uint8_t* b = weights;
    for (std::size_t row = 0; row < first_out.size(); ++row) {
        auto sp0 = _mm256_setzero_ps(), sp1 = _mm256_setzero_ps();
        float sm0 = 0.0f, sm1 = 0.0f;
        for (std::size_t blk = 0; blk < first_in.size(); ++blk) {
            const auto& a0 = first_in[blk];
            const auto& a1 = second_in[blk];
            auto p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
            int ms0 = 0, ms1 = 0;
            __m256i upper{};
            if constexpr (!Q4)
                upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16));
            for (int pair = 0; pair < 4; ++pair) {
                const int group = 2 * pair;
                std::uint8_t scale0, min0, scale1, min1;
                get_scale_min_k4(group, b + 4, scale0, min0);
                get_scale_min_k4(group + 1, b + 4, scale1, min1);
                ms0 += min0 * a0.group_sum(group) + min1 * a0.group_sum(group + 1);
                ms1 += min0 * a1.group_sum(group) + min1 * a1.group_sum(group + 1);
                const auto packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(b + NibbleOffset + pair * 32));
                auto lo = _mm256_and_si256(packed, mask);
                auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                if constexpr (!Q4) {
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(upper, bit1), 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(upper, bit2), 3));
                    upper = _mm256_srli_epi16(upper, 2);
                }
                const auto sv0 = _mm256_set1_epi16(scale0);
                const auto sv1 = _mm256_set1_epi16(scale1);
                const auto d0_lo = _mm256_maddubs_epi16(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.values + group * 32)));
                const auto d0_hi = _mm256_maddubs_epi16(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.values + (group + 1) * 32)));
                const auto d1_lo = _mm256_maddubs_epi16(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.values + group * 32)));
                const auto d1_hi = _mm256_maddubs_epi16(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.values + (group + 1) * 32)));
                p0 = _mm256_add_epi32(p0, _mm256_add_epi32(_mm256_madd_epi16(d0_lo, sv0), _mm256_madd_epi16(d0_hi, sv1)));
                p1 = _mm256_add_epi32(p1, _mm256_add_epi32(_mm256_madd_epi16(d1_lo, sv0), _mm256_madd_epi16(d1_hi, sv1)));
            }
            const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
            const float dm = half_to_float(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
            sp0 = _mm256_fmadd_ps(_mm256_set1_ps(a0.scale * d), _mm256_cvtepi32_ps(p0), sp0);
            sp1 = _mm256_fmadd_ps(_mm256_set1_ps(a1.scale * d), _mm256_cvtepi32_ps(p1), sp1);
            sm0 = std::fma(-a0.scale * dm, static_cast<float>(ms0), sm0);
            sm1 = std::fma(-a1.scale * dm, static_cast<float>(ms1), sm1);
            b += BlockBytes;
        }
        first_out[row] = hsum_ps(sp0) + sm0;
        second_out[row] = hsum_ps(sp1) + sm1;
    }
}

__attribute__((target("avx2,fma")))
void avx2_q6k_q8k_rows_pair(const std::uint8_t* weights,
                            std::span<const Q8KActivationBlock> first_in,
                            std::span<const Q8KActivationBlock> second_in,
                            std::span<float> first_out, std::span<float> second_out) {
    const auto mask_lo = _mm256_set1_epi8(15);
    const auto mask_hi = _mm256_set1_epi8(3);
    const std::uint8_t* b = weights;
    for (std::size_t row = 0; row < first_out.size(); ++row) {
        auto sp0 = _mm256_setzero_ps(), sp1 = _mm256_setzero_ps();
        for (std::size_t blk = 0; blk < first_in.size(); ++blk) {
            const auto& a0 = first_in[blk];
            const auto& a1 = second_in[blk];
            auto p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
            for (int half = 0; half < 2; ++half) {
                auto upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 128 + half * 32));
                for (int group = 0; group < 4; ++group) {
                    const int elem_off = half * 128 + group * 32;
                    const int sc_off = 192 + half * 8 + group * 2;
                    const int ql_off = half * 64 + (group & 1) * 32;
                    auto lower = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + ql_off));
                    if (group >= 2) lower = _mm256_srli_epi16(lower, 4);
                    const auto q = _mm256_or_si256(
                        _mm256_and_si256(lower, mask_lo),
                        _mm256_slli_epi16(_mm256_and_si256(upper, mask_hi), 4));
                    upper = _mm256_srli_epi16(upper, 2);
                    const auto* sc = reinterpret_cast<const std::int8_t*>(b + sc_off);
                    const auto scale_vec = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                    const auto d0 = _mm256_maddubs_epi16(q, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.values + elem_off)));
                    const auto d1 = _mm256_maddubs_epi16(q, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.values + elem_off)));
                    p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(d0, scale_vec));
                    p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(d1, scale_vec));
                }
            }
            const auto sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)));
            p0 = _mm256_sub_epi32(p0, _mm256_slli_epi32(_mm256_madd_epi16(sc16, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.bsums))), 5));
            p1 = _mm256_sub_epi32(p1, _mm256_slli_epi32(_mm256_madd_epi16(sc16, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.bsums))), 5));
            const float d = half_to_float(static_cast<std::uint16_t>(b[208] | (b[209] << 8)));
            sp0 = _mm256_fmadd_ps(_mm256_set1_ps(a0.scale * d), _mm256_cvtepi32_ps(p0), sp0);
            sp1 = _mm256_fmadd_ps(_mm256_set1_ps(a1.scale * d), _mm256_cvtepi32_ps(p1), sp1);
            b += q6k_block_bytes;
        }
        first_out[row] = hsum_ps(sp0);
        second_out[row] = hsum_ps(sp1);
    }
}
#endif

// Workers own disjoint output rows. Both projections of a pair use the same shard.
template<class Project>
void project_weight_shards(std::span<const std::uint8_t> weights, std::size_t rows,
                           std::size_t workers, ThreadPool* pool, Project project,
                           std::size_t max_chunk_rows = 64) {
    if (workers <= 1 || rows < 8) {
        project(weights, 0, rows);
        return;
    }
    const auto row_bytes = weights.size() / rows;
    if (pool && pool->worker_count() > 1) {
        const auto worker_count = std::min(pool->worker_count(), rows);
        const std::size_t raw_chunk = std::max<std::size_t>(4, rows / (worker_count * 4));
        const std::size_t chunk_rows = std::min<std::size_t>(max_chunk_rows, (raw_chunk + 3) & ~std::size_t{3});
        std::atomic<std::size_t> next_row{0};
        pool->parallel_for([&](std::size_t, std::size_t) {
            for (;;) {
                const std::size_t first = next_row.fetch_add(chunk_rows, std::memory_order_relaxed);
                if (first >= rows) break;
                const std::size_t count = std::min(chunk_rows, rows - first);
                project(weights.subspan(first * row_bytes, count * row_bytes), first, count);
            }
        });
        return;
    }
    const auto worker_count = std::min(workers, rows);
    const auto rows_per_worker = 1 + (rows - 1) / worker_count;
    std::vector<std::future<void>> jobs;
    for (std::size_t first = 0; first < rows; first += rows_per_worker) {
        const auto count = std::min(rows_per_worker, rows - first);
        jobs.push_back(std::async(std::launch::async, [&, first, count] {
            project(weights.subspan(first * row_bytes, count * row_bytes), first, count);
        }));
    }
    for (auto& job : jobs) job.get();
}

void record_matvec_compute(const Tensor& tensor, const std::string& name,
                           std::chrono::steady_clock::time_point start, bool paired) {
    if (!profile_enabled) return;
    const auto elapsed = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    for (auto* entry : {static_cast<MatvecProfileEntry*>(&matvec_profile),
                        &matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)],
                        &matvec_profile.by_tensor[name]}) {
        entry->compute_nanoseconds += elapsed;
        entry->calls += paired ? 2 : 1;
        entry->paired_calls += paired ? 1 : 0;
    }
}

#ifdef POCKETFORGE_MATVEC_AVX2
__attribute__((target("avx2,fma"), always_inline))
inline void unpack_q5_block_s8(const std::uint8_t* qh_ptr, const std::uint8_t* qs_ptr,
                               __m256i& out_u8) {
    std::uint32_t qh = 0;
    std::memcpy(&qh, qh_ptr, sizeof(qh));
    const auto qh_v = _mm256_set1_epi32(static_cast<int>(qh));
    const auto byte_idx = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const auto bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const auto sel = _mm256_shuffle_epi8(qh_v, byte_idx);
    const auto xh = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(sel, bit_mask), bit_mask),
        _mm256_set1_epi8(0x10));
    const auto qs128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_ptr));
    const auto mask0f = _mm_set1_epi8(0x0F);
    const auto lo16 = _mm_and_si128(qs128, mask0f);
    const auto hi16 = _mm_and_si128(_mm_srli_epi16(qs128, 4), mask0f);
    out_u8 = _mm256_or_si256(_mm256_set_m128i(hi16, lo16), xh);
}

template<Encoding Enc>
__attribute__((target("avx2,fma"), always_inline))
inline void decode_legacy_block_4x8f(const std::uint8_t* b, __m256 q[4], float& d, float& m) {
    d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
    if constexpr (Enc == Encoding::q8_0) {
        m = 0.0f;
        const auto* qs = b + 2;
        q[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0))));
        q[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
        q[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        q[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
    } else if constexpr (Enc == Encoding::q5_0) {
        m = 0.0f;
        __m256i q5{};
        unpack_q5_block_s8(b + 2, b + 6, q5);
        const auto s8 = _mm256_sub_epi8(q5, _mm256_set1_epi8(16));
        const auto lo = _mm256_castsi256_si128(s8);
        const auto hi = _mm256_extracti128_si256(s8, 1);
        q[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        q[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        q[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        q[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
    } else {
        m = half_to_float(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
        __m256i q5{};
        unpack_q5_block_s8(b + 4, b + 8, q5);
        const auto lo = _mm256_castsi256_si128(q5);
        const auto hi = _mm256_extracti128_si256(q5, 1);
        q[0] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
        q[1] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
        q[2] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
        q[3] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
    }
}

template<Encoding Enc>
__attribute__((target("avx2,fma")))
void avx2_legacy_rows(const std::uint8_t* weights, std::span<const float> input, std::span<float> output) {
    constexpr std::size_t BlockBytes =
        Enc == Encoding::q5_0 ? q5_0_block_bytes :
        Enc == Encoding::q5_1 ? q5_1_block_bytes : q8_0_block_bytes;
    const std::size_t blocks = input.size() / legacy_block_values;
    const std::size_t stride = blocks * BlockBytes;
    const float* in_ptr = input.data();

    std::size_t row = 0;
    for (; output.size() - row >= 4; row += 4) {
        __m256 acc[4]{_mm256_setzero_ps(), _mm256_setzero_ps(),
                      _mm256_setzero_ps(), _mm256_setzero_ps()};
        const std::uint8_t* rp = weights + row * stride;
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            const float* xb = in_ptr + blk * legacy_block_values;
            const auto x0 = _mm256_loadu_ps(xb + 0);
            const auto x1 = _mm256_loadu_ps(xb + 8);
            const auto x2 = _mm256_loadu_ps(xb + 16);
            const auto x3 = _mm256_loadu_ps(xb + 24);
            __m256 x_sum{};
            if constexpr (Enc == Encoding::q5_1)
                x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            const std::size_t off = blk * BlockBytes;
            for (int r = 0; r < 4; ++r) {
                const std::uint8_t* b = rp + r * stride + off;
                if (blk + 2 < blocks)
                    _mm_prefetch(reinterpret_cast<const char*>(b + 2 * BlockBytes), _MM_HINT_T0);
                __m256 q[4];
                float d = 0.0f, m = 0.0f;
                decode_legacy_block_4x8f<Enc>(b, q, d, m);
                auto dot = _mm256_mul_ps(q[3], x3);
                dot = _mm256_fmadd_ps(q[2], x2, dot);
                dot = _mm256_fmadd_ps(q[1], x1, dot);
                dot = _mm256_fmadd_ps(q[0], x0, dot);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), dot, acc[r]);
                if constexpr (Enc == Encoding::q5_1)
                    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(m), x_sum, acc[r]);
            }
        }
        for (int r = 0; r < 4; ++r)
            output[row + static_cast<std::size_t>(r)] = hsum_ps(acc[r]);
    }
    for (; row < output.size(); ++row) {
        __m256 acc = _mm256_setzero_ps();
        const std::uint8_t* b = weights + row * stride;
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            const float* xb = in_ptr + blk * legacy_block_values;
            const auto x0 = _mm256_loadu_ps(xb + 0);
            const auto x1 = _mm256_loadu_ps(xb + 8);
            const auto x2 = _mm256_loadu_ps(xb + 16);
            const auto x3 = _mm256_loadu_ps(xb + 24);
            __m256 q[4];
            float d = 0.0f, m = 0.0f;
            decode_legacy_block_4x8f<Enc>(b, q, d, m);
            auto dot = _mm256_mul_ps(q[3], x3);
            dot = _mm256_fmadd_ps(q[2], x2, dot);
            dot = _mm256_fmadd_ps(q[1], x1, dot);
            dot = _mm256_fmadd_ps(q[0], x0, dot);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), dot, acc);
            if constexpr (Enc == Encoding::q5_1) {
                const auto x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(m), x_sum, acc);
            }
            b += BlockBytes;
        }
        output[row] = hsum_ps(acc);
    }
}

template<Encoding Enc, std::size_t N>
__attribute__((target("avx2,fma")))
void avx2_legacy_rows_ntok(const std::uint8_t* weights, std::size_t input_cols,
                           std::size_t rows, const float* const* in_ptrs,
                           float* const* out_ptrs, std::size_t first_row) {
    constexpr std::size_t BlockBytes =
        Enc == Encoding::q5_0 ? q5_0_block_bytes :
        Enc == Encoding::q5_1 ? q5_1_block_bytes : q8_0_block_bytes;
    const std::size_t blocks = input_cols / legacy_block_values;
    const std::uint8_t* b = weights;
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 acc[N];
        for (std::size_t t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            __m256 q[4];
            float d = 0.0f, m = 0.0f;
            decode_legacy_block_4x8f<Enc>(b, q, d, m);
            const auto vd = _mm256_set1_ps(d);
            const auto vm = _mm256_set1_ps(m);
            const std::size_t col = blk * legacy_block_values;
            for (std::size_t t = 0; t < N; ++t) {
                const float* xb = in_ptrs[t] + col;
                const auto x0 = _mm256_loadu_ps(xb + 0);
                const auto x1 = _mm256_loadu_ps(xb + 8);
                const auto x2 = _mm256_loadu_ps(xb + 16);
                const auto x3 = _mm256_loadu_ps(xb + 24);
                auto dot = _mm256_mul_ps(q[3], x3);
                dot = _mm256_fmadd_ps(q[2], x2, dot);
                dot = _mm256_fmadd_ps(q[1], x1, dot);
                dot = _mm256_fmadd_ps(q[0], x0, dot);
                acc[t] = _mm256_fmadd_ps(vd, dot, acc[t]);
                if constexpr (Enc == Encoding::q5_1) {
                    const auto xs = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                    acc[t] = _mm256_fmadd_ps(vm, xs, acc[t]);
                }
            }
            b += BlockBytes;
        }
        for (std::size_t t = 0; t < N; ++t)
            out_ptrs[t][first_row + r] = hsum_ps(acc[t]);
    }
}
#endif

} // namespace

MatvecKernel q5_0_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested) {
    if (input.empty() || input.size() % legacy_block_values != 0)
        throw std::invalid_argument("Q5_0 input width must be a non-zero multiple of 32");
    const auto row_bytes = input.size() / legacy_block_values * q5_0_block_bytes;
    if (weights.size() / row_bytes != output.size() || weights.size() % row_bytes != 0)
        throw std::invalid_argument("Q5_0 weight bytes do not match dimensions");
#ifdef POCKETFORGE_MATVEC_AVX2
    if (requested == MatvecKernel::avx2 && q4_q8k_avx2_available()) {
        avx2_legacy_rows<Encoding::q5_0>(weights.data(), input, output);
        return MatvecKernel::avx2;
    }
#else
    (void)requested;
#endif
    scalar_rows<q5_0_block_bytes, decode_q5_0_block, legacy_block_values>(weights.data(), input, output);
    return MatvecKernel::scalar;
}

MatvecKernel q5_1_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested) {
    if (input.empty() || input.size() % legacy_block_values != 0)
        throw std::invalid_argument("Q5_1 input width must be a non-zero multiple of 32");
    const auto row_bytes = input.size() / legacy_block_values * q5_1_block_bytes;
    if (weights.size() / row_bytes != output.size() || weights.size() % row_bytes != 0)
        throw std::invalid_argument("Q5_1 weight bytes do not match dimensions");
#ifdef POCKETFORGE_MATVEC_AVX2
    if (requested == MatvecKernel::avx2 && q4_q8k_avx2_available()) {
        avx2_legacy_rows<Encoding::q5_1>(weights.data(), input, output);
        return MatvecKernel::avx2;
    }
#else
    (void)requested;
#endif
    scalar_rows<q5_1_block_bytes, decode_q5_1_block, legacy_block_values>(weights.data(), input, output);
    return MatvecKernel::scalar;
}

MatvecKernel q8_0_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested) {
    if (input.empty() || input.size() % legacy_block_values != 0)
        throw std::invalid_argument("Q8_0 input width must be a non-zero multiple of 32");
    const auto row_bytes = input.size() / legacy_block_values * q8_0_block_bytes;
    if (weights.size() / row_bytes != output.size() || weights.size() % row_bytes != 0)
        throw std::invalid_argument("Q8_0 weight bytes do not match dimensions");
#ifdef POCKETFORGE_MATVEC_AVX2
    if (requested == MatvecKernel::avx2 && q4_q8k_avx2_available()) {
        avx2_legacy_rows<Encoding::q8_0>(weights.data(), input, output);
        return MatvecKernel::avx2;
    }
#else
    (void)requested;
#endif
    scalar_rows<q8_0_block_bytes, decode_q8_0_block, legacy_block_values>(weights.data(), input, output);
    return MatvecKernel::scalar;
}

QuantizedMatrix::QuantizedMatrix(const std::filesystem::path& model_path, const Directory& directory,
                                 const std::string& tensor_name)
    : QuantizedMatrix(model_path, directory, find_quantized_matrix(directory, tensor_name), tensor_name) {}

QuantizedMatrix::QuantizedMatrix(const std::filesystem::path& model_path, const Directory& directory,
                                 const Tensor& tensor, std::string tensor_name)
    : tensor_(tensor), tensor_name_(std::move(tensor_name)) {
    const std::uint64_t columns = tensor.shape[0];
    const std::uint64_t rows = tensor.shape[1];
    const auto profile_index = matvec_profile_index(tensor.encoding);

    const std::uint64_t block_values = is_legacy_32_encoding(tensor.encoding) ? legacy_block_values : q6k_block_values;
    const std::uint64_t block_bytes =
        tensor.encoding == Encoding::q5_0 ? q5_0_block_bytes :
        tensor.encoding == Encoding::q5_1 ? q5_1_block_bytes :
        tensor.encoding == Encoding::q8_0 ? q8_0_block_bytes :
        tensor.encoding == Encoding::q4_k ? q4k_block_bytes :
        tensor.encoding == Encoding::q5_k ? q5k_block_bytes : q6k_block_bytes;
    const std::uint64_t blocks_per_row = columns / block_values;
    if (blocks_per_row > std::numeric_limits<std::uint64_t>::max() / block_bytes)
        throw std::runtime_error("quantized_matvec row byte size overflows");
    const std::uint64_t row_bytes = blocks_per_row * block_bytes;
    if (rows > std::numeric_limits<std::uint64_t>::max() / row_bytes || rows * row_bytes != tensor.bytes)
        throw std::runtime_error("quantized_matvec tensor byte size does not match its row geometry");
    if (tensor.file_offset > directory.file_size || tensor.bytes > directory.file_size - tensor.file_offset ||
        tensor.file_offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        tensor.bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        tensor.bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("quantized_matvec tensor exceeds the file or stream span");

    if (directory.repacked_directory) {
        RepackedTensor rt{};
        const auto rspan = directory.repacked_directory->span(tensor_name_, rt);
        if (!rspan.empty() && rt.cols == columns && rt.rows == rows) {
            repacked_owner_ = directory.repacked_directory->mapped_file;
            repacked_view_ = rspan;
            repacked_encoding_ = rt.encoding;
            repacked_padded_rows_ = rt.padded_rows;
        }
    }

    if (directory.mapped_file) {
        mapped_owner_ = directory.mapped_file;
        view_ = mapped_owner_->span(tensor.file_offset, tensor.bytes);
        return;
    }

    const auto buffer_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // The subsequent checked read overwrites the entire span, so avoid the
    // zero-fill performed by value-initializing a large vector here.
    std::unique_ptr<std::uint8_t[]> bytes(new std::uint8_t[static_cast<std::size_t>(tensor.bytes)]);
    if (profile_enabled) {
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - buffer_start).count());
        matvec_profile.buffer_nanoseconds += elapsed;
        matvec_profile.by_encoding[profile_index].buffer_nanoseconds += elapsed;
    }
    const auto open_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::ifstream file(model_path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open model for quantized_matvec");
    file.seekg(static_cast<std::streamoff>(tensor.file_offset));
    if (profile_enabled) {
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - open_start).count());
        matvec_profile.open_seek_nanoseconds += elapsed;
        matvec_profile.by_encoding[profile_index].open_seek_nanoseconds += elapsed;
    }
    const auto read_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!file || !file.read(reinterpret_cast<char*>(bytes.get()), static_cast<std::streamsize>(tensor.bytes)))
        throw std::runtime_error("cannot read quantized_matvec tensor bytes");
    if (profile_enabled) {
        const auto read_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - read_start).count());
        auto& entry = matvec_profile.by_encoding[profile_index];
        auto& tensor_entry = matvec_profile.by_tensor[tensor_name_];
        matvec_profile.read_nanoseconds += read_ns;
        matvec_profile.bytes_read += tensor.bytes;
        ++matvec_profile.reads;
        entry.read_nanoseconds += read_ns;
        tensor_entry.read_nanoseconds += read_ns;
        entry.bytes_read += tensor.bytes;
        tensor_entry.bytes_read += tensor.bytes;
        ++entry.reads;
        ++tensor_entry.reads;
    }

    bytes_ = std::move(bytes);
    view_ = {bytes_.get(), static_cast<std::size_t>(tensor.bytes)};
}

void quantized_matvec(
    const std::filesystem::path& model_path, const Directory& directory,
    const std::string& tensor_name, std::span<const float> input,
    std::span<float> output, MatvecKernels kernels) {
    const auto& tensor = find_quantized_matrix(directory, tensor_name);
    validate_matvec_dimensions(tensor, input, output);
    quantized_matvec(QuantizedMatrix(model_path, directory, tensor, tensor_name), input, output, kernels);
}

bool q4_q8k_avx2_available() noexcept {
#ifdef POCKETFORGE_MATVEC_AVX2
    return matvec_avx2_available() && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool q8k_avxvnni_available() noexcept {
#ifdef POCKETFORGE_MATVEC_AVX2
    static const bool available = q4_q8k_avx2_available() && detect_cpu_features().avx_vnni;
    return available;
#else
    return false;
#endif
}

#ifdef POCKETFORGE_MATVEC_AVX2
template<bool Q4>
__attribute__((target("avx2,fma,avxvnni")))
void avxvnni_q45_r8_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                         std::span<float> output) {
    constexpr std::size_t BlockBytes = Q4 ? q4k_r8_block_bytes : q5k_r8_block_bytes;
    const std::size_t blocks = input.size();
    const std::size_t group_bytes = blocks * BlockBytes;
    const auto mask15 = _mm256_set1_epi8(15);
    const auto bit1 = _mm256_set1_epi8(1);
    const auto bit2 = _mm256_set1_epi8(2);

    for (std::size_t row = 0; row < output.size(); row += 8) {
        const std::uint8_t* b = weights + (row / 8) * group_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b + BlockBytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b + BlockBytes + 576), _MM_HINT_T0);
            }
            const auto& act = input[blk];
            const auto* d_out = reinterpret_cast<const float*>(b);
            const auto* dm_out = reinterpret_cast<const float*>(b + 32);
            const auto* sc_out = b + 64;
            const auto* mn_out = b + 128;
            const auto* qs_out = b + 192;
            __m256i uh[8]{};
            if constexpr (!Q4) {
                const auto* qh_out = b + 1216;
                for (int c = 0; c < 8; ++c)
                    uh[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_out + c * 32));
            }
            __m256i blk_prod = _mm256_setzero_si256();
            __m256i blk_min = _mm256_setzero_si256();
            for (int pair = 0; pair < 4; ++pair) {
                const int g0 = 2 * pair;
                const int g1 = g0 + 1;
                __m256i dot0_a = _mm256_setzero_si256();
                __m256i dot0_b = _mm256_setzero_si256();
                __m256i dot1_a = _mm256_setzero_si256();
                __m256i dot1_b = _mm256_setzero_si256();
                const auto* q8_0 = reinterpret_cast<const std::int32_t*>(act.values + g0 * 32);
                const auto* q8_1 = reinterpret_cast<const std::int32_t*>(act.values + g1 * 32);
                for (int c = 0; c < 4; ++c) {
                    const auto w = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c) * 32));
                    auto lo = _mm256_and_si256(w, mask15);
                    auto hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask15);
                    if constexpr (!Q4) {
                        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(uh[c], bit1), 4));
                        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(uh[c], bit2), 3));
                        uh[c] = _mm256_srli_epi16(uh[c], 2);
                    }
                    dot0_a = _mm256_dpbusd_epi32(dot0_a, lo, _mm256_set1_epi32(q8_0[c]));
                    dot1_a = _mm256_dpbusd_epi32(dot1_a, hi, _mm256_set1_epi32(q8_1[c]));
                }
                for (int c = 4; c < 8; ++c) {
                    const auto w = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c) * 32));
                    auto lo = _mm256_and_si256(w, mask15);
                    auto hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask15);
                    if constexpr (!Q4) {
                        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(uh[c], bit1), 4));
                        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(uh[c], bit2), 3));
                        uh[c] = _mm256_srli_epi16(uh[c], 2);
                    }
                    dot0_b = _mm256_dpbusd_epi32(dot0_b, lo, _mm256_set1_epi32(q8_0[c]));
                    dot1_b = _mm256_dpbusd_epi32(dot1_b, hi, _mm256_set1_epi32(q8_1[c]));
                }
                const auto sc0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8)));
                const auto sc1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8)));
                if constexpr (Q4) {
                    const auto d0_16 = _mm256_blend_epi16(dot0_a, _mm256_slli_epi32(dot0_b, 16), 0xAA);
                    const auto d1_16 = _mm256_blend_epi16(dot1_a, _mm256_slli_epi32(dot1_b, 16), 0xAA);
                    const auto s0_16 = _mm256_or_si256(sc0, _mm256_slli_epi32(sc0, 16));
                    const auto s1_16 = _mm256_or_si256(sc1, _mm256_slli_epi32(sc1, 16));
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_add_epi32(
                        _mm256_madd_epi16(d0_16, s0_16), _mm256_madd_epi16(d1_16, s1_16)));
                } else {
                    const auto dot0 = _mm256_add_epi32(dot0_a, dot0_b);
                    const auto dot1 = _mm256_add_epi32(dot1_a, dot1_b);
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_add_epi32(
                        _mm256_mullo_epi32(dot0, sc0), _mm256_mullo_epi32(dot1, sc1)));
                }
                const auto mn_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g0 * 8));
                const auto mn_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g1 * 8));
                const auto mn_pair = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn_lo, mn_hi));
                const std::int32_t gsum_packed =
                    (static_cast<std::int32_t>(static_cast<std::int16_t>(act.group_sum(g1))) << 16) |
                    static_cast<std::uint16_t>(static_cast<std::int16_t>(act.group_sum(g0)));
                blk_min = _mm256_add_epi32(blk_min, _mm256_madd_epi16(mn_pair, _mm256_set1_epi32(gsum_packed)));
            }
            const auto ascale = _mm256_set1_ps(act.scale);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, _mm256_loadu_ps(d_out)),
                                  _mm256_cvtepi32_ps(blk_prod), acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, _mm256_loadu_ps(dm_out)),
                                  _mm256_cvtepi32_ps(blk_min), acc);
            b += BlockBytes;
        }
        if (output.size() - row >= 8) {
            _mm256_storeu_ps(output.data() + row, acc);
        } else {
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, acc);
            for (std::size_t r = 0; r < output.size() - row; ++r)
                output[row + r] = tmp[r];
        }
    }
}

__attribute__((target("avx2,fma,avxvnni")))
void avxvnni_q6_r8_rows(const std::uint8_t* weights, std::span<const Q8KActivationBlock> input,
                        std::span<float> output) {
    const std::size_t blocks = input.size();
    const std::size_t group_bytes = blocks * q6k_r8_block_bytes;
    const auto mask15 = _mm256_set1_epi8(15);
    const auto mask3 = _mm256_set1_epi8(3);
    const auto maskC = _mm256_set1_epi8(12);
    const auto mask30 = _mm256_set1_epi8(48);

    for (std::size_t row = 0; row < output.size(); row += 8) {
        const std::uint8_t* b = weights + (row / 8) * group_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b + q6k_r8_block_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b + q6k_r8_block_bytes + 768), _MM_HINT_T0);
            }
            const auto& act = input[blk];
            const auto* d_out = reinterpret_cast<const float*>(b);
            const auto* sc_out = reinterpret_cast<const std::int8_t*>(b + 32);
            const auto* ql_out = b + 160;
            const auto* qh_out = b + 1184;
            __m256i blk_prod = _mm256_setzero_si256();
            __m256i zp_sum = _mm256_setzero_si256();
            for (int half = 0; half < 2; ++half) {
                for (int part = 0; part < 2; ++part) {
                    const int g0 = half * 8 + part;
                    const int g1 = g0 + 2;
                    const int g2 = g0 + 4;
                    const int g3 = g0 + 6;
                    __m256i acc0 = _mm256_setzero_si256();
                    __m256i acc1 = _mm256_setzero_si256();
                    __m256i acc2 = _mm256_setzero_si256();
                    __m256i acc3 = _mm256_setzero_si256();
                    const auto* a0 = reinterpret_cast<const std::int32_t*>(act.values + g0 * 16);
                    const auto* a1 = reinterpret_cast<const std::int32_t*>(act.values + g1 * 16);
                    const auto* a2 = reinterpret_cast<const std::int32_t*>(act.values + g2 * 16);
                    const auto* a3 = reinterpret_cast<const std::int32_t*>(act.values + g3 * 16);
                    for (int c = 0; c < 4; ++c) {
                        const auto uh = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(qh_out + ((half * 2 + part) * 4 + c) * 32));
                        const auto ql0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(ql_out + (((half * 2 + part) * 2 + 0) * 4 + c) * 32));
                        const auto ql1 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(ql_out + (((half * 2 + part) * 2 + 1) * 4 + c) * 32));
                        const auto q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask15),
                                                        _mm256_slli_epi16(_mm256_and_si256(uh, mask3), 4));
                        const auto q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask15),
                                                        _mm256_slli_epi16(_mm256_and_si256(uh, maskC), 2));
                        const auto q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask15),
                                                        _mm256_and_si256(uh, mask30));
                        const auto q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask15),
                                                        _mm256_and_si256(_mm256_srli_epi16(uh, 2), mask30));
                        acc0 = _mm256_dpbusd_epi32(acc0, q0, _mm256_set1_epi32(a0[c]));
                        acc1 = _mm256_dpbusd_epi32(acc1, q1, _mm256_set1_epi32(a1[c]));
                        acc2 = _mm256_dpbusd_epi32(acc2, q2, _mm256_set1_epi32(a2[c]));
                        acc3 = _mm256_dpbusd_epi32(acc3, q3, _mm256_set1_epi32(a3[c]));
                    }
                    const auto sc0_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8));
                    const auto sc1_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8));
                    const auto sc2_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g2 * 8));
                    const auto sc3_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g3 * 8));
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc0_raw), acc0));
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc1_raw), acc1));
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc2_raw), acc2));
                    blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc3_raw), acc3));
                    const auto sc01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc0_raw, sc1_raw));
                    const auto sc23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc2_raw, sc3_raw));
                    const std::int32_t bs01 =
                        (static_cast<std::int32_t>(act.bsums[g1]) << 16) |
                        static_cast<std::uint16_t>(act.bsums[g0]);
                    const std::int32_t bs23 =
                        (static_cast<std::int32_t>(act.bsums[g3]) << 16) |
                        static_cast<std::uint16_t>(act.bsums[g2]);
                    zp_sum = _mm256_add_epi32(zp_sum, _mm256_madd_epi16(sc01, _mm256_set1_epi32(bs01)));
                    zp_sum = _mm256_add_epi32(zp_sum, _mm256_madd_epi16(sc23, _mm256_set1_epi32(bs23)));
                }
            }
            blk_prod = _mm256_sub_epi32(blk_prod, _mm256_slli_epi32(zp_sum, 5));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(act.scale), _mm256_loadu_ps(d_out)),
                                  _mm256_cvtepi32_ps(blk_prod), acc);
            b += q6k_r8_block_bytes;
        }
        if (output.size() - row >= 8) {
            _mm256_storeu_ps(output.data() + row, acc);
        } else {
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, acc);
            for (std::size_t r = 0; r < output.size() - row; ++r)
                output[row + r] = tmp[r];
        }
    }
}

// Up to 64-token single-pass Q4_K / Q5_K R8 micro-kernel: 16-row x 3-token zero-spill GEMM.
template<bool Q4>
__attribute__((target("avx2,fma,avxvnni")))
void avxvnni_q45_r8_ntok(const std::uint8_t* weights,
                         const Q8KActivationBlock* flat_acts, std::size_t blocks,
                         std::size_t stride, std::size_t t_base,
                         std::size_t count, std::size_t rows,
                         float* const* outs, std::size_t first_row) {
    constexpr std::size_t BlockBytes = Q4 ? q4k_r8_block_bytes : q5k_r8_block_bytes;
    const std::size_t group_bytes = blocks * BlockBytes;
    const auto mask15 = _mm256_set1_epi8(15);
    const auto bit1 = _mm256_set1_epi8(1);
    const auto zero_si = _mm256_setzero_si256();
    const auto zero_ps = _mm256_setzero_ps();

    std::size_t row = 0;
    for (; rows - row >= 16; row += 16) {
        const std::uint8_t* b0 = weights + (row / 8) * group_bytes;
        const std::uint8_t* b1 = b0 + group_bytes;
        alignas(32) float acc0_buf[64][8], acc1_buf[64][8];
        for (std::size_t t = 0; t < count; ++t) {
            _mm256_store_ps(acc0_buf[t], zero_ps);
            _mm256_store_ps(acc1_buf[t], zero_ps);
        }

        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b0 + BlockBytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b0 + BlockBytes + 576), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b1 + BlockBytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b1 + BlockBytes + 576), _MM_HINT_T0);
            }
            const auto* sc0_out = b0 + 64;
            const auto* qs0_out = b0 + 192;
            const auto* qh0_out = b0 + 1216;
            const auto* sc1_out = b1 + 64;
            const auto* qs1_out = b1 + 192;
            const auto* qh1_out = b1 + 1216;
            const Q8KActivationBlock* blk_acts = flat_acts + blk * stride + t_base;

            std::size_t t = 0;
            for (; t + 2 <= count; t += 2) {
                const Q8KActivationBlock* a0 = blk_acts + t;
                const Q8KActivationBlock* a1 = blk_acts + t + 1;
                __m256i p00 = zero_si, p01 = zero_si, p10 = zero_si, p11 = zero_si;
                for (int pair = 0; pair < 4; ++pair) {
                    const int g0 = 2 * pair, g1 = g0 + 1;
                    {
                        __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                        for (int c = 0; c < 8; ++c) {
                            const auto raw0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs0_out + (pair * 8 + c) * 32));
                            const auto raw1 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs1_out + (pair * 8 + c) * 32));
                            auto nib0 = _mm256_and_si256(raw0, mask15);
                            auto nib1 = _mm256_and_si256(raw1, mask15);
                            if constexpr (!Q4) {
                                const auto qh0 = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh0_out + c * 32));
                                const auto qh1 = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh1_out + c * 32));
                                nib0 = _mm256_or_si256(nib0, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh0, g0), bit1), 4));
                                nib1 = _mm256_or_si256(nib1, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh1, g0), bit1), 4));
                            }
                            const int off = g0 * 32 + c * 4;
                            const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + off));
                            const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + off));
                            r00 = _mm256_dpbusd_epi32(r00, nib0, av0);
                            r01 = _mm256_dpbusd_epi32(r01, nib0, av1);
                            r10 = _mm256_dpbusd_epi32(r10, nib1, av0);
                            r11 = _mm256_dpbusd_epi32(r11, nib1, av1);
                        }
                        const auto sc0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g0 * 8)));
                        const auto sc1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g0 * 8)));
                        p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(r00, sc0));
                        p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(r01, sc0));
                        p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(r10, sc1));
                        p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(r11, sc1));
                    }
                    {
                        __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                        for (int c = 0; c < 8; ++c) {
                            const auto raw0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs0_out + (pair * 8 + c) * 32));
                            const auto raw1 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs1_out + (pair * 8 + c) * 32));
                            auto nib0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask15);
                            auto nib1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask15);
                            if constexpr (!Q4) {
                                const auto qh0 = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh0_out + c * 32));
                                const auto qh1 = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh1_out + c * 32));
                                nib0 = _mm256_or_si256(nib0, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh0, g1), bit1), 4));
                                nib1 = _mm256_or_si256(nib1, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh1, g1), bit1), 4));
                            }
                            const int off = g1 * 32 + c * 4;
                            const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + off));
                            const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + off));
                            r00 = _mm256_dpbusd_epi32(r00, nib0, av0);
                            r01 = _mm256_dpbusd_epi32(r01, nib0, av1);
                            r10 = _mm256_dpbusd_epi32(r10, nib1, av0);
                            r11 = _mm256_dpbusd_epi32(r11, nib1, av1);
                        }
                        const auto sc0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g1 * 8)));
                        const auto sc1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g1 * 8)));
                        p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(r00, sc0));
                        p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(r01, sc0));
                        p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(r10, sc1));
                        p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(r11, sc1));
                    }
                }
                const auto d0 = _mm256_loadu_ps(reinterpret_cast<const float*>(b0));
                const auto d1 = _mm256_loadu_ps(reinterpret_cast<const float*>(b1));
                const auto as0 = _mm256_set1_ps(a0->scale);
                const auto as1 = _mm256_set1_ps(a1->scale);
                _mm256_store_ps(acc0_buf[t], _mm256_fmadd_ps(_mm256_mul_ps(as0, d0), _mm256_cvtepi32_ps(p00), _mm256_load_ps(acc0_buf[t])));
                _mm256_store_ps(acc0_buf[t + 1], _mm256_fmadd_ps(_mm256_mul_ps(as1, d0), _mm256_cvtepi32_ps(p01), _mm256_load_ps(acc0_buf[t + 1])));
                _mm256_store_ps(acc1_buf[t], _mm256_fmadd_ps(_mm256_mul_ps(as0, d1), _mm256_cvtepi32_ps(p10), _mm256_load_ps(acc1_buf[t])));
                _mm256_store_ps(acc1_buf[t + 1], _mm256_fmadd_ps(_mm256_mul_ps(as1, d1), _mm256_cvtepi32_ps(p11), _mm256_load_ps(acc1_buf[t + 1])));
            }
            if (t < count) {
                const auto& act = blk_acts[t];
                __m256i prod0 = zero_si, prod1 = zero_si;
                for (int pair = 0; pair < 4; ++pair) {
                    const int g0 = 2 * pair, g1 = g0 + 1;
                    __m256i r0_0 = zero_si, r1_0 = zero_si, r0_1 = zero_si, r1_1 = zero_si;
                    for (int c = 0; c < 8; ++c) {
                        const auto raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0_out + (pair * 8 + c) * 32));
                        const auto raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1_out + (pair * 8 + c) * 32));
                        auto lo0 = _mm256_and_si256(raw0, mask15);
                        auto hi0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask15);
                        auto lo1 = _mm256_and_si256(raw1, mask15);
                        auto hi1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask15);
                        if constexpr (!Q4) {
                            const auto qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + c * 32));
                            const auto qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + c * 32));
                            lo0 = _mm256_or_si256(lo0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, g0), bit1), 4));
                            hi0 = _mm256_or_si256(hi0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, g1), bit1), 4));
                            lo1 = _mm256_or_si256(lo1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, g0), bit1), 4));
                            hi1 = _mm256_or_si256(hi1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, g1), bit1), 4));
                        }
                        const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g0 * 32 + c * 4));
                        const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g1 * 32 + c * 4));
                        r0_0 = _mm256_dpbusd_epi32(r0_0, lo0, av0);
                        r1_0 = _mm256_dpbusd_epi32(r1_0, lo1, av0);
                        r0_1 = _mm256_dpbusd_epi32(r0_1, hi0, av1);
                        r1_1 = _mm256_dpbusd_epi32(r1_1, hi1, av1);
                    }
                    const auto sc0_0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g0 * 8)));
                    const auto sc1_0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g0 * 8)));
                    const auto sc0_1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g1 * 8)));
                    const auto sc1_1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g1 * 8)));
                    prod0 = _mm256_add_epi32(prod0, _mm256_add_epi32(_mm256_mullo_epi32(r0_0, sc0_0), _mm256_mullo_epi32(r0_1, sc0_1)));
                    prod1 = _mm256_add_epi32(prod1, _mm256_add_epi32(_mm256_mullo_epi32(r1_0, sc1_0), _mm256_mullo_epi32(r1_1, sc1_1)));
                }
                const auto as = _mm256_set1_ps(act.scale);
                _mm256_store_ps(acc0_buf[t], _mm256_fmadd_ps(_mm256_mul_ps(as, _mm256_loadu_ps(reinterpret_cast<const float*>(b0))), _mm256_cvtepi32_ps(prod0), _mm256_load_ps(acc0_buf[t])));
                _mm256_store_ps(acc1_buf[t], _mm256_fmadd_ps(_mm256_mul_ps(as, _mm256_loadu_ps(reinterpret_cast<const float*>(b1))), _mm256_cvtepi32_ps(prod1), _mm256_load_ps(acc1_buf[t])));
            }

            const auto* mn0_out = b0 + 128;
            const auto* mn1_out = b1 + 128;
            const auto dm0 = _mm256_loadu_ps(reinterpret_cast<const float*>(b0 + 32));
            const auto dm1 = _mm256_loadu_ps(reinterpret_cast<const float*>(b1 + 32));
            __m256i mn0_pair[4], mn1_pair[4];
            for (int pair = 0; pair < 4; ++pair) {
                const int g0 = 2 * pair, g1 = g0 + 1;
                mn0_pair[pair] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn0_out + g0 * 8)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn0_out + g1 * 8))));
                mn1_pair[pair] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn1_out + g0 * 8)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn1_out + g1 * 8))));
            }
            for (std::size_t k = 0; k < count; ++k) {
                const auto& act = blk_acts[k];
                __m256i min0 = zero_si, min1 = zero_si;
                for (int pair = 0; pair < 4; ++pair) {
                    const std::int32_t gsum_packed =
                        (static_cast<std::int32_t>(static_cast<std::int16_t>(act.group_sum(2 * pair + 1))) << 16) |
                        static_cast<std::uint16_t>(static_cast<std::int16_t>(act.group_sum(2 * pair)));
                    const auto gv = _mm256_set1_epi32(gsum_packed);
                    min0 = _mm256_add_epi32(min0, _mm256_madd_epi16(mn0_pair[pair], gv));
                    min1 = _mm256_add_epi32(min1, _mm256_madd_epi16(mn1_pair[pair], gv));
                }
                const auto as = _mm256_set1_ps(act.scale);
                _mm256_store_ps(acc0_buf[k], _mm256_fmadd_ps(_mm256_mul_ps(as, dm0), _mm256_cvtepi32_ps(min0), _mm256_load_ps(acc0_buf[k])));
                _mm256_store_ps(acc1_buf[k], _mm256_fmadd_ps(_mm256_mul_ps(as, dm1), _mm256_cvtepi32_ps(min1), _mm256_load_ps(acc1_buf[k])));
            }
            b0 += BlockBytes;
            b1 += BlockBytes;
        }
        for (std::size_t t = 0; t < count; ++t) {
            _mm256_storeu_ps(outs[t] + first_row + row, _mm256_load_ps(acc0_buf[t]));
            _mm256_storeu_ps(outs[t] + first_row + row + 8, _mm256_load_ps(acc1_buf[t]));
        }
    }

    for (; row < rows; row += 8) {
        const std::uint8_t* b = weights + (row / 8) * group_bytes;
        alignas(32) float acc_buf[64][8];
        for (std::size_t t = 0; t < count; ++t) _mm256_store_ps(acc_buf[t], zero_ps);

        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b + BlockBytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b + BlockBytes + 576), _MM_HINT_T0);
            }
            const auto* d_out = reinterpret_cast<const float*>(b);
            const auto* dm_out = reinterpret_cast<const float*>(b + 32);
            const auto* sc_out = b + 64;
            const auto* mn_out = b + 128;
            const auto* qs_out = b + 192;
            const auto* qh_out = b + 1216;
            const auto d_v = _mm256_loadu_ps(d_out);
            const auto dm_v = _mm256_loadu_ps(dm_out);
            const Q8KActivationBlock* blk_acts = flat_acts + blk * stride + t_base;

            std::size_t t = 0;
            for (; count - t >= 4; t += 4) {
                const Q8KActivationBlock* a[4]{
                    blk_acts + t + 0, blk_acts + t + 1, blk_acts + t + 2, blk_acts + t + 3};
                __m256i blk_prod[4]{zero_si, zero_si, zero_si, zero_si};
                __m256i blk_min[4]{zero_si, zero_si, zero_si, zero_si};
                for (int pair = 0; pair < 4; ++pair) {
                    const int g0 = 2 * pair;
                    const int g1 = g0 + 1;
                    const auto mn_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g0 * 8));
                    const auto mn_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g1 * 8));
                    const auto mn_pair = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn_lo, mn_hi));
                    for (int k = 0; k < 4; ++k) {
                        const std::int32_t gsum_packed =
                            (static_cast<std::int32_t>(static_cast<std::int16_t>(a[k]->group_sum(g1))) << 16) |
                            static_cast<std::uint16_t>(static_cast<std::int16_t>(a[k]->group_sum(g0)));
                        blk_min[k] = _mm256_add_epi32(
                            blk_min[k], _mm256_madd_epi16(mn_pair, _mm256_set1_epi32(gsum_packed)));
                    }
                    const auto sc0_v = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8)));
                    for (int c_base = 0; c_base < 8; c_base += 4) {
                        __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                        for (int c = 0; c < 4; ++c) {
                            const auto raw = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c_base + c) * 32));
                            auto nib = _mm256_and_si256(raw, mask15);
                            if constexpr (!Q4) {
                                const auto qh_v = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (c_base + c) * 32));
                                nib = _mm256_or_si256(nib, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh_v, g0), bit1), 4));
                            }
                            const int off = g0 * 32 + (c_base + c) * 4;
                            for (int k = 0; k < 4; ++k) {
                                const auto av = _mm256_set1_epi32(
                                    *reinterpret_cast<const std::int32_t*>(a[k]->values + off));
                                r[k] = _mm256_dpbusd_epi32(r[k], nib, av);
                            }
                        }
                        for (int k = 0; k < 4; ++k) {
                            if constexpr (Q4) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_madd_epi16(r[k], sc0_v));
                            else blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(r[k], sc0_v));
                        }
                    }
                    const auto sc1_v = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8)));
                    for (int c_base = 0; c_base < 8; c_base += 4) {
                        __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                        for (int c = 0; c < 4; ++c) {
                            const auto raw = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c_base + c) * 32));
                            auto nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask15);
                            if constexpr (!Q4) {
                                const auto qh_v = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (c_base + c) * 32));
                                nib = _mm256_or_si256(nib, _mm256_slli_epi16(
                                    _mm256_and_si256(_mm256_srli_epi16(qh_v, g1), bit1), 4));
                            }
                            const int off = g1 * 32 + (c_base + c) * 4;
                            for (int k = 0; k < 4; ++k) {
                                const auto av = _mm256_set1_epi32(
                                    *reinterpret_cast<const std::int32_t*>(a[k]->values + off));
                                r[k] = _mm256_dpbusd_epi32(r[k], nib, av);
                            }
                        }
                        for (int k = 0; k < 4; ++k) {
                            if constexpr (Q4) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_madd_epi16(r[k], sc1_v));
                            else blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(r[k], sc1_v));
                        }
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    const auto ascale = _mm256_set1_ps(a[k]->scale);
                    auto acc = _mm256_load_ps(acc_buf[t + k]);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, d_v), _mm256_cvtepi32_ps(blk_prod[k]), acc);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, dm_v), _mm256_cvtepi32_ps(blk_min[k]), acc);
                    _mm256_store_ps(acc_buf[t + k], acc);
                }
            }
            for (; t < count; ++t) {
                const auto& act = blk_acts[t];
                __m256i blk_prod = zero_si, blk_min = zero_si;
                for (int pair = 0; pair < 4; ++pair) {
                    const int g0 = 2 * pair;
                    const int g1 = g0 + 1;
                    const auto mn_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g0 * 8));
                    const auto mn_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn_out + g1 * 8));
                    const auto mn_pair = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn_lo, mn_hi));
                    const std::int32_t gsum_packed =
                        (static_cast<std::int32_t>(static_cast<std::int16_t>(act.group_sum(g1))) << 16) |
                        static_cast<std::uint16_t>(static_cast<std::int16_t>(act.group_sum(g0)));
                    blk_min = _mm256_add_epi32(
                        blk_min, _mm256_madd_epi16(mn_pair, _mm256_set1_epi32(gsum_packed)));
                    const auto sc0_v = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8)));
                    const auto sc1_v = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8)));
                    __m256i d0_a = zero_si, d0_b = zero_si, d1_a = zero_si, d1_b = zero_si;
                    const auto* q8_0 = reinterpret_cast<const std::int32_t*>(act.values + g0 * 32);
                    const auto* q8_1 = reinterpret_cast<const std::int32_t*>(act.values + g1 * 32);
                    for (int c = 0; c < 4; ++c) {
                        const auto raw = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c) * 32));
                        auto lo = _mm256_and_si256(raw, mask15);
                        auto hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask15);
                        if constexpr (!Q4) {
                            const auto qh_v = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qh_out + c * 32));
                            lo = _mm256_or_si256(lo, _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, g0), bit1), 4));
                            hi = _mm256_or_si256(hi, _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, g1), bit1), 4));
                        }
                        d0_a = _mm256_dpbusd_epi32(d0_a, lo, _mm256_set1_epi32(q8_0[c]));
                        d1_a = _mm256_dpbusd_epi32(d1_a, hi, _mm256_set1_epi32(q8_1[c]));
                    }
                    for (int c = 4; c < 8; ++c) {
                        const auto raw = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(qs_out + (pair * 8 + c) * 32));
                        auto lo = _mm256_and_si256(raw, mask15);
                        auto hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask15);
                        if constexpr (!Q4) {
                            const auto qh_v = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qh_out + c * 32));
                            lo = _mm256_or_si256(lo, _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, g0), bit1), 4));
                            hi = _mm256_or_si256(hi, _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, g1), bit1), 4));
                        }
                        d0_b = _mm256_dpbusd_epi32(d0_b, lo, _mm256_set1_epi32(q8_0[c]));
                        d1_b = _mm256_dpbusd_epi32(d1_b, hi, _mm256_set1_epi32(q8_1[c]));
                    }
                    if constexpr (Q4) {
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_add_epi32(
                            _mm256_madd_epi16(d0_a, sc0_v), _mm256_madd_epi16(d0_b, sc0_v)));
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_add_epi32(
                            _mm256_madd_epi16(d1_a, sc1_v), _mm256_madd_epi16(d1_b, sc1_v)));
                    } else {
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_add_epi32(
                            _mm256_mullo_epi32(_mm256_add_epi32(d0_a, d0_b), sc0_v),
                            _mm256_mullo_epi32(_mm256_add_epi32(d1_a, d1_b), sc1_v)));
                    }
                }
                const auto ascale = _mm256_set1_ps(act.scale);
                auto acc = _mm256_load_ps(acc_buf[t]);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, d_v), _mm256_cvtepi32_ps(blk_prod), acc);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(ascale, dm_v), _mm256_cvtepi32_ps(blk_min), acc);
                _mm256_store_ps(acc_buf[t], acc);
            }
            b += BlockBytes;
        }
        const std::size_t valid = std::min<std::size_t>(8, rows - row);
        for (std::size_t t = 0; t < count; ++t) {
            if (valid == 8) {
                _mm256_storeu_ps(outs[t] + first_row + row, _mm256_load_ps(acc_buf[t]));
            } else {
                for (std::size_t r = 0; r < valid; ++r)
                    outs[t][first_row + row + r] = acc_buf[t][r];
            }
        }
    }
}

__attribute__((target("avx2,fma,avxvnni")))
void avxvnni_q6_r8_ntok(const std::uint8_t* weights,
                        const Q8KActivationBlock* flat_acts, std::size_t blocks,
                        std::size_t stride, std::size_t t_base,
                        std::size_t count, std::size_t rows,
                        float* const* outs, std::size_t first_row) {
    const std::size_t group_bytes = blocks * q6k_r8_block_bytes;
    const auto mask15 = _mm256_set1_epi8(15);
    const auto mask3 = _mm256_set1_epi8(3);
    const auto maskC = _mm256_set1_epi8(12);
    const auto mask30 = _mm256_set1_epi8(48);
    const auto zero_si = _mm256_setzero_si256();
    const auto zero_ps = _mm256_setzero_ps();

    std::size_t row = 0;
    for (; rows - row >= 16; row += 16) {
        const std::uint8_t* b0 = weights + (row / 8) * group_bytes;
        const std::uint8_t* b1 = b0 + group_bytes;
        alignas(32) float acc0_buf[64][8], acc1_buf[64][8];
        alignas(32) std::int32_t prod0_buf[64][8], prod1_buf[64][8];
        for (std::size_t t = 0; t < count; ++t) {
            _mm256_store_ps(acc0_buf[t], zero_ps);
            _mm256_store_ps(acc1_buf[t], zero_ps);
        }

        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b0 + q6k_r8_block_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b0 + q6k_r8_block_bytes + 768), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b1 + q6k_r8_block_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b1 + q6k_r8_block_bytes + 768), _MM_HINT_T0);
            }
            const auto* d0_out = reinterpret_cast<const float*>(b0);
            const auto* sc0_out = reinterpret_cast<const std::int8_t*>(b0 + 32);
            const auto* ql0_out = b0 + 160;
            const auto* qh0_out = b0 + 1184;
            const auto* d1_out = reinterpret_cast<const float*>(b1);
            const auto* sc1_out = reinterpret_cast<const std::int8_t*>(b1 + 32);
            const auto* ql1_out = b1 + 160;
            const auto* qh1_out = b1 + 1184;
            const Q8KActivationBlock* blk_acts = flat_acts + blk * stride + t_base;

            std::size_t t = 0;
            for (; t + 2 <= count; t += 2) {
                const Q8KActivationBlock* a0 = blk_acts + t;
                const Q8KActivationBlock* a1 = blk_acts + t + 1;
                __m256i p00 = zero_si, p01 = zero_si, p10 = zero_si, p11 = zero_si;
                for (int half = 0; half < 2; ++half) {
                    for (int part = 0; part < 2; ++part) {
                        const int hp = half * 2 + part;
                        const int g0 = half * 8 + part, g1 = g0 + 2, g2 = g0 + 4, g3 = g0 + 6;
                        {
                            __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                            for (int c = 0; c < 4; ++c) {
                                const auto uh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + (hp * 4 + c) * 32));
                                const auto ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + c) * 32));
                                const auto uh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + (hp * 4 + c) * 32));
                                const auto ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + c) * 32));
                                const auto q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask15), _mm256_slli_epi16(_mm256_and_si256(uh0, mask3), 4));
                                const auto q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask15), _mm256_slli_epi16(_mm256_and_si256(uh1, mask3), 4));
                                const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + g0 * 16 + c * 4));
                                const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + g0 * 16 + c * 4));
                                r00 = _mm256_dpbusd_epi32(r00, q0, av0); r01 = _mm256_dpbusd_epi32(r01, q0, av1);
                                r10 = _mm256_dpbusd_epi32(r10, q1, av0); r11 = _mm256_dpbusd_epi32(r11, q1, av1);
                            }
                            const auto sc0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g0 * 8)));
                            const auto sc1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g0 * 8)));
                            p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(sc0, r00));
                            p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(sc0, r01));
                            p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(sc1, r10));
                            p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(sc1, r11));
                        }
                        {
                            __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                            for (int c = 0; c < 4; ++c) {
                                const auto uh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + (hp * 4 + c) * 32));
                                const auto ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + 4 + c) * 32));
                                const auto uh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + (hp * 4 + c) * 32));
                                const auto ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + 4 + c) * 32));
                                const auto q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask15), _mm256_slli_epi16(_mm256_and_si256(uh0, maskC), 2));
                                const auto q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask15), _mm256_slli_epi16(_mm256_and_si256(uh1, maskC), 2));
                                const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + g1 * 16 + c * 4));
                                const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + g1 * 16 + c * 4));
                                r00 = _mm256_dpbusd_epi32(r00, q0, av0); r01 = _mm256_dpbusd_epi32(r01, q0, av1);
                                r10 = _mm256_dpbusd_epi32(r10, q1, av0); r11 = _mm256_dpbusd_epi32(r11, q1, av1);
                            }
                            const auto sc0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g1 * 8)));
                            const auto sc1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g1 * 8)));
                            p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(sc0, r00));
                            p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(sc0, r01));
                            p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(sc1, r10));
                            p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(sc1, r11));
                        }
                        {
                            __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                            for (int c = 0; c < 4; ++c) {
                                const auto uh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + (hp * 4 + c) * 32));
                                const auto ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + c) * 32));
                                const auto uh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + (hp * 4 + c) * 32));
                                const auto ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + c) * 32));
                                const auto q0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask15), _mm256_and_si256(uh0, mask30));
                                const auto q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask15), _mm256_and_si256(uh1, mask30));
                                const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + g2 * 16 + c * 4));
                                const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + g2 * 16 + c * 4));
                                r00 = _mm256_dpbusd_epi32(r00, q0, av0); r01 = _mm256_dpbusd_epi32(r01, q0, av1);
                                r10 = _mm256_dpbusd_epi32(r10, q1, av0); r11 = _mm256_dpbusd_epi32(r11, q1, av1);
                            }
                            const auto sc0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g2 * 8)));
                            const auto sc1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g2 * 8)));
                            p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(sc0, r00));
                            p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(sc0, r01));
                            p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(sc1, r10));
                            p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(sc1, r11));
                        }
                        {
                            __m256i r00 = zero_si, r01 = zero_si, r10 = zero_si, r11 = zero_si;
                            for (int c = 0; c < 4; ++c) {
                                const auto uh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + (hp * 4 + c) * 32));
                                const auto ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + 4 + c) * 32));
                                const auto uh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + (hp * 4 + c) * 32));
                                const auto ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + 4 + c) * 32));
                                const auto q0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask15), _mm256_and_si256(_mm256_srli_epi16(uh0, 2), mask30));
                                const auto q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask15), _mm256_and_si256(_mm256_srli_epi16(uh1, 2), mask30));
                                const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a0->values + g3 * 16 + c * 4));
                                const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(a1->values + g3 * 16 + c * 4));
                                r00 = _mm256_dpbusd_epi32(r00, q0, av0); r01 = _mm256_dpbusd_epi32(r01, q0, av1);
                                r10 = _mm256_dpbusd_epi32(r10, q1, av0); r11 = _mm256_dpbusd_epi32(r11, q1, av1);
                            }
                            const auto sc0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g3 * 8)));
                            const auto sc1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g3 * 8)));
                            p00 = _mm256_add_epi32(p00, _mm256_mullo_epi32(sc0, r00));
                            p01 = _mm256_add_epi32(p01, _mm256_mullo_epi32(sc0, r01));
                            p10 = _mm256_add_epi32(p10, _mm256_mullo_epi32(sc1, r10));
                            p11 = _mm256_add_epi32(p11, _mm256_mullo_epi32(sc1, r11));
                        }
                    }
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod0_buf[t]), p00);
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod0_buf[t + 1]), p01);
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod1_buf[t]), p10);
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod1_buf[t + 1]), p11);
            }
            if (t < count) {
                const auto& act = blk_acts[t];
                __m256i prod0 = zero_si, prod1 = zero_si;
                for (int half = 0; half < 2; ++half) {
                    for (int part = 0; part < 2; ++part) {
                        const int hp = half * 2 + part;
                        const int g0 = half * 8 + part, g1 = g0 + 2, g2 = g0 + 4, g3 = g0 + 6;
                        __m256i a0 = zero_si, a1 = zero_si, a2 = zero_si, a3 = zero_si;
                        __m256i b0_r = zero_si, b1_r = zero_si, b2_r = zero_si, b3_r = zero_si;
                        for (int c = 0; c < 4; ++c) {
                            const auto uh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0_out + (hp * 4 + c) * 32));
                            const auto ql00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + c) * 32));
                            const auto ql01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0_out + (hp * 8 + 4 + c) * 32));
                            const auto uh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1_out + (hp * 4 + c) * 32));
                            const auto ql10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + c) * 32));
                            const auto ql11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1_out + (hp * 8 + 4 + c) * 32));
                            const auto av0 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g0 * 16 + c * 4));
                            const auto av1 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g1 * 16 + c * 4));
                            const auto av2 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g2 * 16 + c * 4));
                            const auto av3 = _mm256_set1_epi32(*reinterpret_cast<const std::int32_t*>(act.values + g3 * 16 + c * 4));
                            a0 = _mm256_dpbusd_epi32(a0, _mm256_or_si256(_mm256_and_si256(ql00, mask15), _mm256_slli_epi16(_mm256_and_si256(uh0, mask3), 4)), av0);
                            b0_r = _mm256_dpbusd_epi32(b0_r, _mm256_or_si256(_mm256_and_si256(ql10, mask15), _mm256_slli_epi16(_mm256_and_si256(uh1, mask3), 4)), av0);
                            a1 = _mm256_dpbusd_epi32(a1, _mm256_or_si256(_mm256_and_si256(ql01, mask15), _mm256_slli_epi16(_mm256_and_si256(uh0, maskC), 2)), av1);
                            b1_r = _mm256_dpbusd_epi32(b1_r, _mm256_or_si256(_mm256_and_si256(ql11, mask15), _mm256_slli_epi16(_mm256_and_si256(uh1, maskC), 2)), av1);
                            a2 = _mm256_dpbusd_epi32(a2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql00, 4), mask15), _mm256_and_si256(uh0, mask30)), av2);
                            b2_r = _mm256_dpbusd_epi32(b2_r, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql10, 4), mask15), _mm256_and_si256(uh1, mask30)), av2);
                            a3 = _mm256_dpbusd_epi32(a3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql01, 4), mask15), _mm256_and_si256(_mm256_srli_epi16(uh0, 2), mask30)), av3);
                            b3_r = _mm256_dpbusd_epi32(b3_r, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql11, 4), mask15), _mm256_and_si256(_mm256_srli_epi16(uh1, 2), mask30)), av3);
                        }
                        prod0 = _mm256_add_epi32(prod0, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g0 * 8))), a0));
                        prod0 = _mm256_add_epi32(prod0, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g1 * 8))), a1));
                        prod0 = _mm256_add_epi32(prod0, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g2 * 8))), a2));
                        prod0 = _mm256_add_epi32(prod0, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g3 * 8))), a3));
                        prod1 = _mm256_add_epi32(prod1, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g0 * 8))), b0_r));
                        prod1 = _mm256_add_epi32(prod1, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g1 * 8))), b1_r));
                        prod1 = _mm256_add_epi32(prod1, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g2 * 8))), b2_r));
                        prod1 = _mm256_add_epi32(prod1, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g3 * 8))), b3_r));
                    }
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod0_buf[t]), prod0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(prod1_buf[t]), prod1);
            }

            const auto d0_v = _mm256_loadu_ps(d0_out);
            const auto d1_v = _mm256_loadu_ps(d1_out);
            __m256i s0_p[8], s1_p[8];
            for (int p = 0; p < 8; ++p) {
                const int g0 = 2 * p, g1 = g0 + 1;
                s0_p[p] = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g0 * 8)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0_out + g1 * 8))));
                s1_p[p] = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g0 * 8)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1_out + g1 * 8))));
            }
            for (std::size_t k = 0; k < count; ++k) {
                const auto& act = blk_acts[k];
                __m256i zp0 = zero_si, zp1 = zero_si;
                for (int p = 0; p < 8; ++p) {
                    const std::int32_t bs01 =
                        (static_cast<std::int32_t>(act.bsums[2 * p + 1]) << 16) |
                        static_cast<std::uint16_t>(act.bsums[2 * p]);
                    const auto bs01_v = _mm256_set1_epi32(bs01);
                    zp0 = _mm256_add_epi32(zp0, _mm256_madd_epi16(s0_p[p], bs01_v));
                    zp1 = _mm256_add_epi32(zp1, _mm256_madd_epi16(s1_p[p], bs01_v));
                }
                const auto p0 = _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(prod0_buf[k])), _mm256_slli_epi32(zp0, 5));
                const auto p1 = _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(prod1_buf[k])), _mm256_slli_epi32(zp1, 5));
                const auto as = _mm256_set1_ps(act.scale);
                _mm256_store_ps(acc0_buf[k], _mm256_fmadd_ps(_mm256_mul_ps(as, d0_v), _mm256_cvtepi32_ps(p0), _mm256_load_ps(acc0_buf[k])));
                _mm256_store_ps(acc1_buf[k], _mm256_fmadd_ps(_mm256_mul_ps(as, d1_v), _mm256_cvtepi32_ps(p1), _mm256_load_ps(acc1_buf[k])));
            }
            b0 += q6k_r8_block_bytes;
            b1 += q6k_r8_block_bytes;
        }
        for (std::size_t t = 0; t < count; ++t) {
            _mm256_storeu_ps(outs[t] + first_row + row, _mm256_load_ps(acc0_buf[t]));
            _mm256_storeu_ps(outs[t] + first_row + row + 8, _mm256_load_ps(acc1_buf[t]));
        }
    }

    for (; row < rows; row += 8) {
        const std::uint8_t* b = weights + (row / 8) * group_bytes;
        alignas(32) float acc_buf[64][8];
        for (std::size_t t = 0; t < count; ++t) _mm256_store_ps(acc_buf[t], zero_ps);

        for (std::size_t blk = 0; blk < blocks; ++blk) {
            if (blk + 1 < blocks) {
                _mm_prefetch(reinterpret_cast<const char*>(b + q6k_r8_block_bytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(b + q6k_r8_block_bytes + 768), _MM_HINT_T0);
            }
            const auto* d_out = reinterpret_cast<const float*>(b);
            const auto* sc_out = reinterpret_cast<const std::int8_t*>(b + 32);
            const auto* ql_out = b + 160;
            const auto* qh_out = b + 1184;
            const auto d_v = _mm256_loadu_ps(d_out);
            const Q8KActivationBlock* blk_acts = flat_acts + blk * stride + t_base;

            std::size_t t = 0;
            for (; count - t >= 4; t += 4) {
                const Q8KActivationBlock* a[4]{
                    blk_acts + t + 0, blk_acts + t + 1, blk_acts + t + 2, blk_acts + t + 3};
                __m256i blk_prod[4]{zero_si, zero_si, zero_si, zero_si};
                __m256i blk_zp[4]{zero_si, zero_si, zero_si, zero_si};
                for (int half = 0; half < 2; ++half) {
                    for (int part = 0; part < 2; ++part) {
                        const int hp = half * 2 + part;
                        const int g0 = half * 8 + part, g1 = g0 + 2, g2 = g0 + 4, g3 = g0 + 6;
                        const auto sc0_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8));
                        const auto sc1_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8));
                        const auto sc2_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g2 * 8));
                        const auto sc3_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g3 * 8));
                        const auto sc01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc0_raw, sc1_raw));
                        const auto sc23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc2_raw, sc3_raw));
                        for (int k = 0; k < 4; ++k) {
                            const std::int32_t bs01 =
                                (static_cast<std::int32_t>(a[k]->bsums[g1]) << 16) |
                                static_cast<std::uint16_t>(a[k]->bsums[g0]);
                            const std::int32_t bs23 =
                                (static_cast<std::int32_t>(a[k]->bsums[g3]) << 16) |
                                static_cast<std::uint16_t>(a[k]->bsums[g2]);
                            blk_zp[k] = _mm256_add_epi32(blk_zp[k], _mm256_madd_epi16(sc01, _mm256_set1_epi32(bs01)));
                            blk_zp[k] = _mm256_add_epi32(blk_zp[k], _mm256_madd_epi16(sc23, _mm256_set1_epi32(bs23)));
                        }

                        {
                            __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                            for (int c = 0; c < 4; ++c) {
                                const auto uh = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (hp * 4 + c) * 32));
                                const auto ql = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + c) * 32));
                                const auto q = _mm256_or_si256(_mm256_and_si256(ql, mask15),
                                                               _mm256_slli_epi16(_mm256_and_si256(uh, mask3), 4));
                                for (int k = 0; k < 4; ++k) {
                                    const auto av = _mm256_set1_epi32(
                                        *reinterpret_cast<const std::int32_t*>(a[k]->values + g0 * 16 + c * 4));
                                    r[k] = _mm256_dpbusd_epi32(r[k], q, av);
                                }
                            }
                            const auto sc0 = _mm256_cvtepi8_epi32(sc0_raw);
                            for (int k = 0; k < 4; ++k) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(sc0, r[k]));
                        }
                        {
                            __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                            for (int c = 0; c < 4; ++c) {
                                const auto uh = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (hp * 4 + c) * 32));
                                const auto ql = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + 4 + c) * 32));
                                const auto q = _mm256_or_si256(_mm256_and_si256(ql, mask15),
                                                               _mm256_slli_epi16(_mm256_and_si256(uh, maskC), 2));
                                for (int k = 0; k < 4; ++k) {
                                    const auto av = _mm256_set1_epi32(
                                        *reinterpret_cast<const std::int32_t*>(a[k]->values + g1 * 16 + c * 4));
                                    r[k] = _mm256_dpbusd_epi32(r[k], q, av);
                                }
                            }
                            const auto sc1 = _mm256_cvtepi8_epi32(sc1_raw);
                            for (int k = 0; k < 4; ++k) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(sc1, r[k]));
                        }
                        {
                            __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                            for (int c = 0; c < 4; ++c) {
                                const auto uh = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (hp * 4 + c) * 32));
                                const auto ql = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + c) * 32));
                                const auto q = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask15),
                                                               _mm256_and_si256(uh, mask30));
                                for (int k = 0; k < 4; ++k) {
                                    const auto av = _mm256_set1_epi32(
                                        *reinterpret_cast<const std::int32_t*>(a[k]->values + g2 * 16 + c * 4));
                                    r[k] = _mm256_dpbusd_epi32(r[k], q, av);
                                }
                            }
                            const auto sc2 = _mm256_cvtepi8_epi32(sc2_raw);
                            for (int k = 0; k < 4; ++k) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(sc2, r[k]));
                        }
                        {
                            __m256i r[4]{zero_si, zero_si, zero_si, zero_si};
                            for (int c = 0; c < 4; ++c) {
                                const auto uh = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(qh_out + (hp * 4 + c) * 32));
                                const auto ql = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + 4 + c) * 32));
                                const auto q = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask15),
                                                               _mm256_and_si256(_mm256_srli_epi16(uh, 2), mask30));
                                for (int k = 0; k < 4; ++k) {
                                    const auto av = _mm256_set1_epi32(
                                        *reinterpret_cast<const std::int32_t*>(a[k]->values + g3 * 16 + c * 4));
                                    r[k] = _mm256_dpbusd_epi32(r[k], q, av);
                                }
                            }
                            const auto sc3 = _mm256_cvtepi8_epi32(sc3_raw);
                            for (int k = 0; k < 4; ++k) blk_prod[k] = _mm256_add_epi32(blk_prod[k], _mm256_mullo_epi32(sc3, r[k]));
                        }
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    const auto prod = _mm256_sub_epi32(blk_prod[k], _mm256_slli_epi32(blk_zp[k], 5));
                    auto acc = _mm256_load_ps(acc_buf[t + k]);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(a[k]->scale), d_v),
                                          _mm256_cvtepi32_ps(prod), acc);
                    _mm256_store_ps(acc_buf[t + k], acc);
                }
            }
            for (; t < count; ++t) {
                const auto& act = blk_acts[t];
                __m256i blk_prod = zero_si, blk_zp = zero_si;
                for (int half = 0; half < 2; ++half) {
                    for (int part = 0; part < 2; ++part) {
                        const int hp = half * 2 + part;
                        const int g0 = half * 8 + part, g1 = g0 + 2, g2 = g0 + 4, g3 = g0 + 6;
                        const auto sc0_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g0 * 8));
                        const auto sc1_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g1 * 8));
                        const auto sc2_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g2 * 8));
                        const auto sc3_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc_out + g3 * 8));
                        const std::int32_t bs01 =
                            (static_cast<std::int32_t>(act.bsums[g1]) << 16) |
                            static_cast<std::uint16_t>(act.bsums[g0]);
                        const std::int32_t bs23 =
                            (static_cast<std::int32_t>(act.bsums[g3]) << 16) |
                            static_cast<std::uint16_t>(act.bsums[g2]);
                        blk_zp = _mm256_add_epi32(blk_zp, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc0_raw, sc1_raw)), _mm256_set1_epi32(bs01)));
                        blk_zp = _mm256_add_epi32(blk_zp, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(sc2_raw, sc3_raw)), _mm256_set1_epi32(bs23)));

                        __m256i acc0 = zero_si, acc1 = zero_si, acc2 = zero_si, acc3 = zero_si;
                        for (int c = 0; c < 4; ++c) {
                            const auto uh = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qh_out + (hp * 4 + c) * 32));
                            const auto ql0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + c) * 32));
                            const auto ql1 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(ql_out + (hp * 8 + 4 + c) * 32));
                            const auto q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask15),
                                                            _mm256_slli_epi16(_mm256_and_si256(uh, mask3), 4));
                            const auto q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask15),
                                                            _mm256_slli_epi16(_mm256_and_si256(uh, maskC), 2));
                            const auto q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask15),
                                                            _mm256_and_si256(uh, mask30));
                            const auto q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask15),
                                                            _mm256_and_si256(_mm256_srli_epi16(uh, 2), mask30));
                            acc0 = _mm256_dpbusd_epi32(acc0, q0, _mm256_set1_epi32(
                                *reinterpret_cast<const std::int32_t*>(act.values + g0 * 16 + c * 4)));
                            acc1 = _mm256_dpbusd_epi32(acc1, q1, _mm256_set1_epi32(
                                *reinterpret_cast<const std::int32_t*>(act.values + g1 * 16 + c * 4)));
                            acc2 = _mm256_dpbusd_epi32(acc2, q2, _mm256_set1_epi32(
                                *reinterpret_cast<const std::int32_t*>(act.values + g2 * 16 + c * 4)));
                            acc3 = _mm256_dpbusd_epi32(acc3, q3, _mm256_set1_epi32(
                                *reinterpret_cast<const std::int32_t*>(act.values + g3 * 16 + c * 4)));
                        }
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc0_raw), acc0));
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc1_raw), acc1));
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc2_raw), acc2));
                        blk_prod = _mm256_add_epi32(blk_prod, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(sc3_raw), acc3));
                    }
                }
                const auto prod = _mm256_sub_epi32(blk_prod, _mm256_slli_epi32(blk_zp, 5));
                auto a = _mm256_load_ps(acc_buf[t]);
                a = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(act.scale), d_v),
                                    _mm256_cvtepi32_ps(prod), a);
                _mm256_store_ps(acc_buf[t], a);
            }
            b += q6k_r8_block_bytes;
        }
        const std::size_t valid = std::min<std::size_t>(8, rows - row);
        for (std::size_t t = 0; t < count; ++t) {
            if (valid == 8) {
                _mm256_storeu_ps(outs[t] + first_row + row, _mm256_load_ps(acc_buf[t]));
            } else {
                for (std::size_t r = 0; r < valid; ++r)
                    outs[t][first_row + row + r] = acc_buf[t][r];
            }
        }
    }
}

template<class Project>
void project_r8_shards(std::span<const std::uint8_t> weights, std::size_t rows,
                       std::size_t group_bytes, std::size_t workers, ThreadPool* pool,
                       Project project, std::size_t max_chunk_rows = 64) {
    if (workers <= 1 || rows <= 8) {
        project(weights.data(), 0, rows);
        return;
    }
    if (pool && pool->worker_count() > 1) {
        const auto worker_count = std::min(pool->worker_count(), (rows + 7) / 8);
        const std::size_t cap = rows >= 65536 ? std::max<std::size_t>(max_chunk_rows, 256) : max_chunk_rows;
        const std::size_t raw_chunk = std::max<std::size_t>(8, rows / (worker_count * 4));
        const std::size_t chunk_rows = std::min<std::size_t>(cap, (raw_chunk + 7) & ~std::size_t{7});
        std::atomic<std::size_t> next_row{0};
        pool->parallel_for([&](std::size_t, std::size_t) {
            for (;;) {
                const std::size_t first = next_row.fetch_add(chunk_rows, std::memory_order_relaxed);
                if (first >= rows) break;
                const std::size_t count = std::min(chunk_rows, rows - first);
                project(weights.data() + (first / 8) * group_bytes, first, count);
            }
        });
        return;
    }
    project(weights.data(), 0, rows);
}
#endif

void quantized_matvec(const QuantizedMatrix& matrix, std::span<const float> input,
                      std::span<float> output, MatvecKernels kernels) {
    const auto& tensor = matrix.tensor_;
    validate_matvec_dimensions(tensor, input, output);

    const std::span<const std::uint8_t> weight_bytes = matrix.view_;
    const bool q4_q8k = tensor.encoding == Encoding::q4_k && kernels.q4_q8k;
    const bool q5_q8k = tensor.encoding == Encoding::q5_k && kernels.q5_q8k;
    const bool q6_q8k = tensor.encoding == Encoding::q6_k && kernels.q6_q8k;
    if (q4_q8k || q5_q8k || q6_q8k) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        thread_local std::vector<Q8KActivationBlock> activation_buf;
        quantize_q8k_activation(input, activation_buf);
        const std::span<const Q8KActivationBlock> activation(activation_buf);
#ifdef POCKETFORGE_MATVEC_AVX2
        if (!matrix.repacked_view_.empty() && q8k_avxvnni_available() &&
            ((q4_q8k && kernels.q4 == MatvecKernel::avx2) ||
             (q5_q8k && kernels.q5 == MatvecKernel::avx2) ||
             (q6_q8k && kernels.q6 == MatvecKernel::avx2))) {
            const std::size_t blk_bytes = q4_q8k ? q4k_r8_block_bytes :
                q5_q8k ? q5k_r8_block_bytes : q6k_r8_block_bytes;
            const std::size_t group_bytes = activation.size() * blk_bytes;
            project_r8_shards(matrix.repacked_view_, output.size(), group_bytes, kernels.workers, kernels.pool,
                [&](const std::uint8_t* ptr, std::size_t first, std::size_t count) {
                    auto rows = output.subspan(first, count);
                    if (q4_q8k) avxvnni_q45_r8_rows<true>(ptr, activation, rows);
                    else if (q5_q8k) avxvnni_q45_r8_rows<false>(ptr, activation, rows);
                    else avxvnni_q6_r8_rows(ptr, activation, rows);
                });
            record_matvec_compute(tensor, matrix.tensor_name_, compute_start, false);
            return;
        }
#endif
        const bool use_avx2 = q4_q8k_avx2_available();
        project_weight_shards(weight_bytes, output.size(), kernels.workers, kernels.pool,
            [&](std::span<const std::uint8_t> weights, std::size_t first, std::size_t count) {
                auto rows = output.subspan(first, count);
#ifdef POCKETFORGE_MATVEC_AVX2
                if (use_avx2) {
                    if (q4_q8k && kernels.q4 == MatvecKernel::avx2) {
                        avx2_q45_q8k_rows<true>(weights.data(), activation, rows);
                        return;
                    }
                    if (q5_q8k && kernels.q5 == MatvecKernel::avx2) {
                        avx2_q45_q8k_rows<false>(weights.data(), activation, rows);
                        return;
                    }
                    if (q6_q8k && kernels.q6 == MatvecKernel::avx2) {
                        avx2_q6k_q8k_rows(weights.data(), activation, rows);
                        return;
                    }
                }
#else
                (void)use_avx2;
#endif
                if (q4_q8k) q45_q8k_rows<true>(weights.data(), activation, rows);
                else if (q5_q8k) q45_q8k_rows<false>(weights.data(), activation, rows);
                else q6_q8k_rows(weights.data(), activation, rows);
            });
        record_matvec_compute(tensor, matrix.tensor_name_, compute_start, false);
        return;
    }

    const auto buffer_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const std::vector<float> input_copy(input.begin(), input.end());
    if (profile_enabled) {
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - buffer_start).count());
        matvec_profile.buffer_nanoseconds += elapsed;
        matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)].buffer_nanoseconds += elapsed;
    }
    const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto legacy_req = (kernels.q4 == MatvecKernel::avx2 || kernels.q5 == MatvecKernel::avx2 ||
                             kernels.q6 == MatvecKernel::avx2)
                                ? MatvecKernel::avx2
                                : MatvecKernel::scalar;
    project_weight_shards(weight_bytes, output.size(), kernels.workers, kernels.pool,
        [&](std::span<const std::uint8_t> weights, std::size_t first, std::size_t count) {
            auto rows = output.subspan(first, count);
            if (tensor.encoding == Encoding::q6_k) q6k_matvec(weights, input_copy, rows, kernels.q6);
            else if (tensor.encoding == Encoding::q4_k) q4k_matvec(weights, input_copy, rows, kernels.q4);
            else if (tensor.encoding == Encoding::q5_k) q5k_matvec(weights, input_copy, rows, kernels.q5);
            else if (tensor.encoding == Encoding::q5_0) q5_0_matvec(weights, input_copy, rows, legacy_req);
            else if (tensor.encoding == Encoding::q5_1) q5_1_matvec(weights, input_copy, rows, legacy_req);
            else q8_0_matvec(weights, input_copy, rows, legacy_req);
        });
    record_matvec_compute(tensor, matrix.tensor_name_, compute_start, false);
}

void quantized_matvec_pair(const QuantizedMatrix& matrix,
    const std::array<std::span<const float>, 2>& inputs,
    const std::array<std::span<float>, 2>& outputs, MatvecKernels kernels) {
    const auto& tensor = matrix.tensor_;
    for (std::size_t i = 0; i < inputs.size(); ++i)
        validate_matvec_dimensions(tensor, inputs[i], outputs[i]);
#ifdef POCKETFORGE_MATVEC_AVX2
    const bool q4_q8k = tensor.encoding == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2;
    const bool q5_q8k = tensor.encoding == Encoding::q5_k && kernels.q5_q8k && kernels.q5 == MatvecKernel::avx2;
    const bool q6_q8k = tensor.encoding == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2;
    if ((q4_q8k || q5_q8k || q6_q8k) && q4_q8k_avx2_available()) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        thread_local std::vector<Q8KActivationBlock> first_act_buf, second_act_buf;
        quantize_q8k_activation(inputs[0], first_act_buf);
        quantize_q8k_activation(inputs[1], second_act_buf);
        const std::span<const Q8KActivationBlock> first_act(first_act_buf);
        const std::span<const Q8KActivationBlock> second_act(second_act_buf);
        const std::span<const std::uint8_t> weights = matrix.view_;
        project_weight_shards(weights, outputs[0].size(), kernels.workers, kernels.pool,
            [&](std::span<const std::uint8_t> shard, std::size_t first, std::size_t count) {
                const auto first_rows = outputs[0].subspan(first, count);
                const auto second_rows = outputs[1].subspan(first, count);
                if (q6_q8k) avx2_q6k_q8k_rows_pair(shard.data(), first_act, second_act, first_rows, second_rows);
                else if (q5_q8k) avx2_q45_q8k_rows_pair<false>(shard.data(), first_act, second_act, first_rows, second_rows);
                else avx2_q45_q8k_rows_pair<true>(shard.data(), first_act, second_act, first_rows, second_rows);
            });
        record_matvec_compute(tensor, matrix.tensor_name_, compute_start, true);
        return;
    }
    const bool q4 = tensor.encoding == Encoding::q4_k && !kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2;
    const bool q5 = tensor.encoding == Encoding::q5_k && !kernels.q5_q8k && kernels.q5 == MatvecKernel::avx2;
    const bool q6 = tensor.encoding == Encoding::q6_k && !kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2;
    if ((q4 || q5 || q6) && matvec_avx2_available()) {
        // Like the single projection, keep input buffers safe even if aliased by output.
        const auto buffer_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::vector<float> first_input(inputs[0].begin(), inputs[0].end());
        const std::vector<float> second_input(inputs[1].begin(), inputs[1].end());
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - buffer_start).count());
            matvec_profile.buffer_nanoseconds += elapsed;
            matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)].buffer_nanoseconds += elapsed;
        }
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::span<const std::uint8_t> weights = matrix.view_;
        project_weight_shards(weights, outputs[0].size(), kernels.workers, kernels.pool,
            [&](std::span<const std::uint8_t> shard, std::size_t first, std::size_t count) {
                const auto first_rows = outputs[0].subspan(first, count);
                const auto second_rows = outputs[1].subspan(first, count);
                if (q6)
                    avx2_q6_rows<true>(shard.data(), first_input, first_rows, second_input, second_rows);
                else if (q5)
                    avx2_q45_rows<q5k_block_bytes, decode_q5k_block, true>(
                        shard.data(), first_input, first_rows, second_input, second_rows);
                else
                    avx2_q45_rows<q4k_block_bytes, decode_q4k_block, true>(
                        shard.data(), first_input, first_rows, second_input, second_rows);
            });
        record_matvec_compute(tensor, matrix.tensor_name_, compute_start, true);
        return;
    }
#endif
    const std::vector<float> second_input(inputs[1].begin(), inputs[1].end());
    quantized_matvec(matrix, inputs[0], outputs[0], kernels);
    quantized_matvec(matrix, second_input, outputs[1], kernels);
}
#ifdef POCKETFORGE_MATVEC_AVX2
// 4-token x 1-row micro-kernel for Q4_K / Q5_K x Q8_K: unpacks each weight block once for 4 tokens.
template<bool Q4>
__attribute__((target("avx2,fma")))
void avx2_q45_q8k_rows_4tok(const std::uint8_t* weights,
                            const Q8KActivationBlock* acts[4], std::size_t blocks,
                            std::size_t rows, float* outs[4], std::size_t first_row) {
    constexpr std::size_t BlockBytes = Q4 ? q4k_block_bytes : q5k_block_bytes;
    constexpr std::size_t NibbleOffset = Q4 ? 16 : 48;
    const auto mask = _mm256_set1_epi8(15);
    const auto bit1 = _mm256_set1_epi8(1);
    const auto bit2 = _mm256_set1_epi8(2);
    const std::uint8_t* b = weights;
    for (std::size_t row = 0; row < rows; ++row) {
        __m256 sp[4]{_mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps(), _mm256_setzero_ps()};
        float sm[4]{};
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            __m256i p[4]{_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};
            int ms[4]{};
            __m256i upper{};
            if constexpr (!Q4)
                upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16));
            for (int pair = 0; pair < 4; ++pair) {
                const int group = 2 * pair;
                std::uint8_t scale0, min0, scale1, min1;
                get_scale_min_k4(group, b + 4, scale0, min0);
                get_scale_min_k4(group + 1, b + 4, scale1, min1);
                const auto packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(b + NibbleOffset + pair * 32));
                auto lo = _mm256_and_si256(packed, mask);
                auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                if constexpr (!Q4) {
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(upper, bit1), 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(upper, bit2), 3));
                    upper = _mm256_srli_epi16(upper, 2);
                }
                const auto sv0 = _mm256_set1_epi16(scale0);
                const auto sv1 = _mm256_set1_epi16(scale1);
                for (int t = 0; t < 4; ++t) {
                    const auto& act = acts[t][blk];
                    ms[t] += min0 * act.group_sum(group) + min1 * act.group_sum(group + 1);
                    const auto d_lo = _mm256_maddubs_epi16(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(act.values + group * 32)));
                    const auto d_hi = _mm256_maddubs_epi16(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(act.values + (group + 1) * 32)));
                    p[t] = _mm256_add_epi32(p[t], _mm256_add_epi32(_mm256_madd_epi16(d_lo, sv0), _mm256_madd_epi16(d_hi, sv1)));
                }
            }
            const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
            const float dm = half_to_float(static_cast<std::uint16_t>(b[2] | (b[3] << 8)));
            for (int t = 0; t < 4; ++t) {
                const float ascale = acts[t][blk].scale;
                sp[t] = _mm256_fmadd_ps(_mm256_set1_ps(ascale * d), _mm256_cvtepi32_ps(p[t]), sp[t]);
                sm[t] = std::fma(-ascale * dm, static_cast<float>(ms[t]), sm[t]);
            }
            b += BlockBytes;
        }
        for (int t = 0; t < 4; ++t)
            outs[t][first_row + row] = hsum_ps(sp[t]) + sm[t];
    }
}

__attribute__((target("avx2,fma")))
void avx2_q6k_q8k_rows_4tok(const std::uint8_t* weights,
                            const Q8KActivationBlock* acts[4], std::size_t blocks,
                            std::size_t rows, float* outs[4], std::size_t first_row) {
    const auto mask_lo = _mm256_set1_epi8(15);
    const auto mask_hi = _mm256_set1_epi8(3);
    const std::uint8_t* b = weights;
    for (std::size_t row = 0; row < rows; ++row) {
        __m256 sp[4]{_mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (std::size_t blk = 0; blk < blocks; ++blk) {
            __m256i p[4]{_mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int half = 0; half < 2; ++half) {
                auto upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 128 + half * 32));
                for (int group = 0; group < 4; ++group) {
                    const int elem_off = half * 128 + group * 32;
                    const int sc_off = 192 + half * 8 + group * 2;
                    const int ql_off = half * 64 + (group & 1) * 32;
                    auto lower = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + ql_off));
                    if (group >= 2) lower = _mm256_srli_epi16(lower, 4);
                    const auto q = _mm256_or_si256(
                        _mm256_and_si256(lower, mask_lo),
                        _mm256_slli_epi16(_mm256_and_si256(upper, mask_hi), 4));
                    upper = _mm256_srli_epi16(upper, 2);
                    const auto* sc = reinterpret_cast<const std::int8_t*>(b + sc_off);
                    const auto scale_vec = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
                    for (int t = 0; t < 4; ++t) {
                        const auto d0 = _mm256_maddubs_epi16(q, _mm256_load_si256(reinterpret_cast<const __m256i*>(acts[t][blk].values + elem_off)));
                        p[t] = _mm256_add_epi32(p[t], _mm256_madd_epi16(d0, scale_vec));
                    }
                }
            }
            const auto sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)));
            const float d = half_to_float(static_cast<std::uint16_t>(b[208] | (b[209] << 8)));
            for (int t = 0; t < 4; ++t) {
                const auto bsums = _mm256_load_si256(reinterpret_cast<const __m256i*>(acts[t][blk].bsums));
                p[t] = _mm256_sub_epi32(p[t], _mm256_slli_epi32(_mm256_madd_epi16(sc16, bsums), 5));
                sp[t] = _mm256_fmadd_ps(_mm256_set1_ps(acts[t][blk].scale * d), _mm256_cvtepi32_ps(p[t]), sp[t]);
            }
            b += q6k_block_bytes;
        }
        for (int t = 0; t < 4; ++t)
            outs[t][first_row + row] = hsum_ps(sp[t]);
    }
}
#endif

void quantized_matvec_batch(const QuantizedMatrix& matrix,
    std::span<const std::span<const float>> inputs,
    std::span<const std::span<float>> outputs, MatvecKernels kernels) {
    if (inputs.size() != outputs.size())
        throw std::invalid_argument("quantized_matvec_batch input/output count mismatch");
    const std::size_t count = inputs.size();
    if (count == 0) return;
    if (count == 1) {
        quantized_matvec(matrix, inputs[0], outputs[0], kernels);
        return;
    }
    if (count == 2) {
        quantized_matvec_pair(matrix, {inputs[0], inputs[1]}, {outputs[0], outputs[1]}, kernels);
        return;
    }
    const auto& tensor = matrix.tensor_;
    for (std::size_t i = 0; i < count; ++i)
        validate_matvec_dimensions(tensor, inputs[i], outputs[i]);
#ifdef POCKETFORGE_MATVEC_AVX2
    const bool q4_q8k = tensor.encoding == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2;
    const bool q5_q8k = tensor.encoding == Encoding::q5_k && kernels.q5_q8k && kernels.q5 == MatvecKernel::avx2;
    const bool q6_q8k = tensor.encoding == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2;
    if ((q4_q8k || q5_q8k || q6_q8k) && q4_q8k_avx2_available()) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::size_t blocks = inputs[0].size() / q6k_block_values;
        thread_local std::vector<Q8KActivationBlock> flat_buf;
        thread_local std::vector<Q8KActivationBlock> single_buf;
        flat_buf.resize(count * blocks);
#ifdef POCKETFORGE_MATVEC_AVX2
        if (!matrix.repacked_view_.empty() && q8k_avxvnni_available()) {
            // Store Q8_K blocks block-major (`[blk][t]`) so all tokens for a weight block sit contiguously in L1D.
            quantize_q8k_block_major(inputs, blocks, flat_buf, kernels.workers, kernels.pool);
            const std::span<const Q8KActivationBlock> flat(flat_buf);
            const std::size_t blk_bytes = q4_q8k ? q4k_r8_block_bytes :
                q5_q8k ? q5k_r8_block_bytes : q6k_r8_block_bytes;
            const std::size_t group_bytes = blocks * blk_bytes;
            thread_local std::vector<float*> out_ptrs;
            out_ptrs.resize(count);
            for (std::size_t t = 0; t < count; ++t) out_ptrs[t] = outputs[t].data();
            const std::span<float* const> out_span(out_ptrs);
            project_r8_shards(matrix.repacked_view_, outputs[0].size(), group_bytes, kernels.workers, kernels.pool,
                [&](const std::uint8_t* ptr, std::size_t first, std::size_t rows) {
                    for (std::size_t t_base = 0; t_base < count; t_base += 64) {
                        const std::size_t batch = std::min<std::size_t>(64, count - t_base);
                        if (q6_q8k) avxvnni_q6_r8_ntok(ptr, flat.data(), blocks, count, t_base, batch, rows, out_span.data() + t_base, first);
                        else if (q5_q8k) avxvnni_q45_r8_ntok<false>(ptr, flat.data(), blocks, count, t_base, batch, rows, out_span.data() + t_base, first);
                        else avxvnni_q45_r8_ntok<true>(ptr, flat.data(), blocks, count, t_base, batch, rows, out_span.data() + t_base, first);
                    }
                }, 64);
            if (profile_enabled) {
                const auto elapsed = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
                for (auto* entry : {static_cast<MatvecProfileEntry*>(&matvec_profile),
                                    &matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)],
                                    &matvec_profile.by_tensor[matrix.tensor_name_]}) {
                    entry->compute_nanoseconds += elapsed;
                    entry->calls += count;
                }
            }
            return;
        }
#endif
        for (std::size_t t = 0; t < count; ++t) {
            quantize_q8k_activation(inputs[t], single_buf);
            std::copy(single_buf.begin(), single_buf.end(), flat_buf.begin() + static_cast<std::ptrdiff_t>(t * blocks));
        }
        const std::span<const Q8KActivationBlock> flat(flat_buf);
        const std::span<const std::uint8_t> weights = matrix.view_;
        project_weight_shards(weights, outputs[0].size(), kernels.workers, kernels.pool,
            [&](std::span<const std::uint8_t> shard, std::size_t first, std::size_t rows) {
                std::size_t t = 0;
                for (; count - t >= 4; t += 4) {
                    const Q8KActivationBlock* acts[4]{
                        flat.data() + t * blocks, flat.data() + (t + 1) * blocks,
                        flat.data() + (t + 2) * blocks, flat.data() + (t + 3) * blocks};
                    float* outs[4]{outputs[t].data(), outputs[t + 1].data(),
                                   outputs[t + 2].data(), outputs[t + 3].data()};
                    if (q6_q8k) avx2_q6k_q8k_rows_4tok(shard.data(), acts, blocks, rows, outs, first);
                    else if (q5_q8k) avx2_q45_q8k_rows_4tok<false>(shard.data(), acts, blocks, rows, outs, first);
                    else avx2_q45_q8k_rows_4tok<true>(shard.data(), acts, blocks, rows, outs, first);
                }
                if (count - t >= 2) {
                    const auto a0 = flat.subspan(t * blocks, blocks);
                    const auto a1 = flat.subspan((t + 1) * blocks, blocks);
                    const auto o0 = outputs[t].subspan(first, rows);
                    const auto o1 = outputs[t + 1].subspan(first, rows);
                    if (q6_q8k) avx2_q6k_q8k_rows_pair(shard.data(), a0, a1, o0, o1);
                    else if (q5_q8k) avx2_q45_q8k_rows_pair<false>(shard.data(), a0, a1, o0, o1);
                    else avx2_q45_q8k_rows_pair<true>(shard.data(), a0, a1, o0, o1);
                    t += 2;
                }
                for (; t < count; ++t) {
                    const auto a0 = flat.subspan(t * blocks, blocks);
                    const auto o0 = outputs[t].subspan(first, rows);
                    if (q6_q8k) avx2_q6k_q8k_rows(shard.data(), a0, o0);
                    else if (q5_q8k) avx2_q45_q8k_rows<false>(shard.data(), a0, o0);
                    else avx2_q45_q8k_rows<true>(shard.data(), a0, o0);
                }
            }, 64);
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
            for (auto* entry : {static_cast<MatvecProfileEntry*>(&matvec_profile),
                                &matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)],
                                &matvec_profile.by_tensor[matrix.tensor_name_]}) {
                entry->compute_nanoseconds += elapsed;
                entry->calls += count;
            }
        }
        return;
    }
    const bool legacy_avx2 = is_legacy_32_encoding(tensor.encoding) && q4_q8k_avx2_available() &&
        (kernels.q4 == MatvecKernel::avx2 || kernels.q5 == MatvecKernel::avx2 || kernels.q6 == MatvecKernel::avx2);
    if (legacy_avx2) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        thread_local std::vector<const float*> in_ptrs;
        thread_local std::vector<float*> out_ptrs;
        in_ptrs.resize(count);
        out_ptrs.resize(count);
        for (std::size_t t = 0; t < count; ++t) {
            in_ptrs[t] = inputs[t].data();
            out_ptrs[t] = outputs[t].data();
        }
        const std::size_t input_cols = inputs[0].size();
        const std::span<const float* const> in_span(in_ptrs);
        const std::span<float* const> out_span(out_ptrs);
        project_weight_shards(matrix.view_, outputs[0].size(), kernels.workers, kernels.pool,
            [&](std::span<const std::uint8_t> shard, std::size_t first, std::size_t rows) {
                std::size_t t = 0;
                for (; count - t >= 4; t += 4) {
                    if (tensor.encoding == Encoding::q5_0)
                        avx2_legacy_rows_ntok<Encoding::q5_0, 4>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                    else if (tensor.encoding == Encoding::q5_1)
                        avx2_legacy_rows_ntok<Encoding::q5_1, 4>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                    else
                        avx2_legacy_rows_ntok<Encoding::q8_0, 4>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                }
                if (count - t >= 2) {
                    if (tensor.encoding == Encoding::q5_0)
                        avx2_legacy_rows_ntok<Encoding::q5_0, 2>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                    else if (tensor.encoding == Encoding::q5_1)
                        avx2_legacy_rows_ntok<Encoding::q5_1, 2>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                    else
                        avx2_legacy_rows_ntok<Encoding::q8_0, 2>(shard.data(), input_cols, rows, in_span.data() + t, out_span.data() + t, first);
                    t += 2;
                }
                for (; t < count; ++t) {
                    const auto o = outputs[t].subspan(first, rows);
                    if (tensor.encoding == Encoding::q5_0) avx2_legacy_rows<Encoding::q5_0>(shard.data(), inputs[t], o);
                    else if (tensor.encoding == Encoding::q5_1) avx2_legacy_rows<Encoding::q5_1>(shard.data(), inputs[t], o);
                    else avx2_legacy_rows<Encoding::q8_0>(shard.data(), inputs[t], o);
                }
            }, 64);
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
            for (auto* entry : {static_cast<MatvecProfileEntry*>(&matvec_profile),
                                &matvec_profile.by_encoding[matvec_profile_index(tensor.encoding)],
                                &matvec_profile.by_tensor[matrix.tensor_name_]}) {
                entry->compute_nanoseconds += elapsed;
                entry->calls += count;
            }
        }
        return;
    }
#endif
    std::size_t i = 0;
    for (; count - i >= 2; i += 2)
        quantized_matvec_pair(matrix, {inputs[i], inputs[i + 1]}, {outputs[i], outputs[i + 1]}, kernels);
    for (; i < count; ++i)
        quantized_matvec(matrix, inputs[i], outputs[i], kernels);
}

bool quantized_ffn_gate_up_swiglu(const QuantizedMatrix& gate, const QuantizedMatrix& up,
    std::span<const float> input, std::span<float> activated, MatvecKernels kernels) {
#ifdef POCKETFORGE_MATVEC_AVX2
    const auto& gt = gate.tensor_;
    const auto& ut = up.tensor_;
    if (gt.encoding != Encoding::q4_k || ut.encoding != Encoding::q4_k ||
        !kernels.q4_q8k || kernels.q4 != MatvecKernel::avx2 || !q4_q8k_avx2_available())
        return false;
    validate_matvec_dimensions(gt, input, activated);
    validate_matvec_dimensions(ut, input, activated);
    const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    thread_local std::vector<Q8KActivationBlock> act_buf;
    quantize_q8k_activation(input, act_buf);
    const std::span<const Q8KActivationBlock> activation(act_buf);
    const std::size_t rows = activated.size();
    const std::size_t row_bytes = activation.size() * q4k_block_bytes;
    const std::uint8_t* gate_ptr = gate.view_.data();
    const std::uint8_t* up_ptr = up.view_.data();
    const bool use_r8 = !gate.repacked_view_.empty() && !up.repacked_view_.empty() && q8k_avxvnni_available();
    const std::size_t r8_group_bytes = activation.size() * q4k_r8_block_bytes;
    const auto run_slice = [&](std::size_t first, std::size_t count) {
        alignas(32) float g_buf[256], u_buf[256];
        for (std::size_t off = 0; off < count; off += 256) {
            const std::size_t n = std::min<std::size_t>(256, count - off);
            const std::size_t r0 = first + off;
            if (use_r8) {
                avxvnni_q45_r8_rows<true>(gate.repacked_view_.data() + (r0 / 8) * r8_group_bytes, activation, {g_buf, n});
                avxvnni_q45_r8_rows<true>(up.repacked_view_.data() + (r0 / 8) * r8_group_bytes, activation, {u_buf, n});
            } else {
                avx2_q45_q8k_rows<true>(gate_ptr + r0 * row_bytes, activation, {g_buf, n});
                avx2_q45_q8k_rows<true>(up_ptr + r0 * row_bytes, activation, {u_buf, n});
            }
            for (std::size_t k = 0; k < n; ++k)
                activated[r0 + k] = (g_buf[k] / (1.0f + ::expf(-g_buf[k]))) * u_buf[k];
        }
    };
    if (kernels.pool && kernels.workers > 1 && rows >= 8) {
        const auto worker_count = std::min(kernels.pool->worker_count(), rows);
        const std::size_t raw_chunk = std::max<std::size_t>(8, rows / (worker_count * 4));
        const std::size_t chunk_rows = std::min<std::size_t>(64, (raw_chunk + 7) & ~std::size_t{7});
        std::atomic<std::size_t> next_row{0};
        kernels.pool->parallel_for([&](std::size_t, std::size_t) {
            for (;;) {
                const std::size_t first = next_row.fetch_add(chunk_rows, std::memory_order_relaxed);
                if (first >= rows) break;
                run_slice(first, std::min(chunk_rows, rows - first));
            }
        });
    } else {
        run_slice(0, rows);
    }
    if (profile_enabled) {
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
        const auto idx = matvec_profile_index(Encoding::q4_k);
        matvec_profile.compute_nanoseconds += elapsed;
        matvec_profile.calls += 2;
        matvec_profile.by_encoding[idx].compute_nanoseconds += elapsed;
        matvec_profile.by_encoding[idx].calls += 2;
        matvec_profile.by_tensor[gate.tensor_name_].compute_nanoseconds += elapsed / 2;
        ++matvec_profile.by_tensor[gate.tensor_name_].calls;
        matvec_profile.by_tensor[up.tensor_name_].compute_nanoseconds += elapsed - elapsed / 2;
        ++matvec_profile.by_tensor[up.tensor_name_].calls;
    }
    return true;
#else
    (void)gate; (void)up; (void)input; (void)activated; (void)kernels;
    return false;
#endif
}

void quantized_matvec_multi(std::span<const float> input,
    std::span<const std::pair<const QuantizedMatrix*, std::span<float>>> targets,
    MatvecKernels kernels) {
    if (targets.empty()) return;
    if (targets.size() == 1) {
        quantized_matvec(*targets[0].first, input, targets[0].second, kernels);
        return;
    }
#ifdef POCKETFORGE_MATVEC_AVX2
    bool all_q8k_avx2 = q4_q8k_avx2_available();
    for (const auto& [mat, out] : targets) {
        validate_matvec_dimensions(mat->tensor_, input, out);
        const auto enc = mat->tensor_.encoding;
        if (!((enc == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2) ||
              (enc == Encoding::q5_k && kernels.q5_q8k && kernels.q5 == MatvecKernel::avx2) ||
              (enc == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2))) {
            all_q8k_avx2 = false;
        }
    }
    if (all_q8k_avx2) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        thread_local std::vector<Q8KActivationBlock> act_buf;
        quantize_q8k_activation(input, act_buf);
        const std::span<const Q8KActivationBlock> activation(act_buf);

        struct ChunkJob {
            const QuantizedMatrix* mat;
            float* out;
            std::size_t first_row;
            std::size_t row_count;
            std::size_t row_bytes;
        };
        thread_local std::vector<ChunkJob> jobs;
        jobs.clear();
        const std::size_t worker_count = (kernels.pool && kernels.workers > 1) ? kernels.pool->worker_count() : 1;
        const bool use_vnni = q8k_avxvnni_available();
        const auto add_target = [&](const QuantizedMatrix* mat, std::span<float> out) {
            const std::size_t rows = out.size();
            const bool r8 = use_vnni && !mat->repacked_view_.empty();
            const std::size_t block_bytes = r8
                ? (mat->tensor_.encoding == Encoding::q4_k ? q4k_r8_block_bytes :
                   mat->tensor_.encoding == Encoding::q5_k ? q5k_r8_block_bytes : q6k_r8_block_bytes)
                : (mat->tensor_.encoding == Encoding::q4_k ? q4k_block_bytes :
                   mat->tensor_.encoding == Encoding::q5_k ? q5k_block_bytes : q6k_block_bytes);
            const std::size_t row_bytes = activation.size() * block_bytes;
            if (worker_count <= 1 || rows < 64) {
                jobs.push_back({mat, out.data(), 0, rows, row_bytes});
            } else {
                const std::size_t raw_chunk = std::max<std::size_t>(8, rows / (worker_count * 4));
                const std::size_t chunk_rows = std::min<std::size_t>(32, (raw_chunk + 7) & ~std::size_t{7});
                for (std::size_t r = 0; r < rows; r += chunk_rows)
                    jobs.push_back({mat, out.data(), r, std::min(chunk_rows, rows - r), row_bytes});
            }
        };
        for (const auto& [mat, out] : targets) add_target(mat, out);
        // Bind the caller thread's storage to a local span; referencing `jobs` directly inside
        // worker lambdas would resolve to each worker's own empty thread_local vector.
        const std::span<const ChunkJob> job_span(jobs);
        const auto exec_job = [&](const ChunkJob& j) {
            const std::span<float> out(j.out + j.first_row, j.row_count);
            if (use_vnni && !j.mat->repacked_view_.empty()) {
                const std::uint8_t* ptr = j.mat->repacked_view_.data() + (j.first_row / 8) * j.row_bytes;
                switch (j.mat->tensor_.encoding) {
                case Encoding::q4_k: avxvnni_q45_r8_rows<true>(ptr, activation, out); break;
                case Encoding::q5_k: avxvnni_q45_r8_rows<false>(ptr, activation, out); break;
                case Encoding::q6_k: avxvnni_q6_r8_rows(ptr, activation, out); break;
                default: break;
                }
                return;
            }
            const std::uint8_t* ptr = j.mat->view_.data() + j.first_row * j.row_bytes;
            switch (j.mat->tensor_.encoding) {
            case Encoding::q4_k: avx2_q45_q8k_rows<true>(ptr, activation, out); break;
            case Encoding::q5_k: avx2_q45_q8k_rows<false>(ptr, activation, out); break;
            case Encoding::q6_k: avx2_q6k_q8k_rows(ptr, activation, out); break;
            default: break;
            }
        };
        if (worker_count > 1 && job_span.size() > 1) {
            std::atomic<std::size_t> next_job{0};
            kernels.pool->parallel_for([&](std::size_t, std::size_t) {
                for (;;) {
                    const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= job_span.size()) break;
                    exec_job(job_span[idx]);
                }
            });
        } else {
            for (const auto& j : job_span) exec_job(j);
        }
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
            matvec_profile.compute_nanoseconds += elapsed;
            const auto per_target = elapsed / targets.size();
            for (const auto& [mat, _] : targets) {
                ++matvec_profile.calls;
                const auto idx = matvec_profile_index(mat->tensor_.encoding);
                ++matvec_profile.by_encoding[idx].calls;
                matvec_profile.by_encoding[idx].compute_nanoseconds += per_target;
                ++matvec_profile.by_tensor[mat->tensor_name_].calls;
                matvec_profile.by_tensor[mat->tensor_name_].compute_nanoseconds += per_target;
            }
        }
        return;
    }
    bool all_legacy_avx2 = q4_q8k_avx2_available() &&
        (kernels.q4 == MatvecKernel::avx2 || kernels.q5 == MatvecKernel::avx2 || kernels.q6 == MatvecKernel::avx2);
    for (const auto& [mat, out] : targets) {
        if (!is_legacy_32_encoding(mat->tensor_.encoding)) {
            all_legacy_avx2 = false;
            break;
        }
    }
    if (all_legacy_avx2) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        struct LegacyJob {
            const QuantizedMatrix* mat;
            float* out;
            std::size_t first_row;
            std::size_t row_count;
            std::size_t row_bytes;
        };
        thread_local std::vector<LegacyJob> jobs;
        jobs.clear();
        const std::size_t blocks = input.size() / legacy_block_values;
        const std::size_t worker_count = (kernels.pool && kernels.workers > 1) ? kernels.pool->worker_count() : 1;
        for (const auto& [mat, out] : targets) {
            const std::size_t rows = out.size();
            const std::size_t bbytes = mat->tensor_.encoding == Encoding::q5_0 ? q5_0_block_bytes :
                mat->tensor_.encoding == Encoding::q5_1 ? q5_1_block_bytes : q8_0_block_bytes;
            const std::size_t row_bytes = blocks * bbytes;
            if (worker_count <= 1 || rows < 64) {
                jobs.push_back({mat, out.data(), 0, rows, row_bytes});
            } else {
                const std::size_t raw_chunk = std::max<std::size_t>(8, rows / (worker_count * 4));
                const std::size_t chunk_rows = std::min<std::size_t>(32, (raw_chunk + 7) & ~std::size_t{7});
                for (std::size_t r = 0; r < rows; r += chunk_rows)
                    jobs.push_back({mat, out.data(), r, std::min(chunk_rows, rows - r), row_bytes});
            }
        }
        const std::span<const LegacyJob> job_span(jobs);
        const auto exec_job = [&](const LegacyJob& j) {
            const std::span<float> out(j.out + j.first_row, j.row_count);
            const std::uint8_t* ptr = j.mat->view_.data() + j.first_row * j.row_bytes;
            if (j.mat->tensor_.encoding == Encoding::q5_0) avx2_legacy_rows<Encoding::q5_0>(ptr, input, out);
            else if (j.mat->tensor_.encoding == Encoding::q5_1) avx2_legacy_rows<Encoding::q5_1>(ptr, input, out);
            else avx2_legacy_rows<Encoding::q8_0>(ptr, input, out);
        };
        if (worker_count > 1 && job_span.size() > 1) {
            std::atomic<std::size_t> next_job{0};
            kernels.pool->parallel_for([&](std::size_t, std::size_t) {
                for (;;) {
                    const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= job_span.size()) break;
                    exec_job(job_span[idx]);
                }
            });
        } else {
            for (const auto& j : job_span) exec_job(j);
        }
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
            matvec_profile.compute_nanoseconds += elapsed;
            const auto per_target = elapsed / targets.size();
            for (const auto& [mat, _] : targets) {
                ++matvec_profile.calls;
                const auto idx = matvec_profile_index(mat->tensor_.encoding);
                ++matvec_profile.by_encoding[idx].calls;
                matvec_profile.by_encoding[idx].compute_nanoseconds += per_target;
                ++matvec_profile.by_tensor[mat->tensor_name_].calls;
                matvec_profile.by_tensor[mat->tensor_name_].compute_nanoseconds += per_target;
            }
        }
        return;
    }
#endif
    for (const auto& [mat, out] : targets)
        quantized_matvec(*mat, input, out, kernels);
}

void quantized_matvec_batch_multi(
    std::span<const std::span<const float>> inputs,
    std::span<const std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>> targets,
    MatvecKernels kernels) {
    if (targets.empty() || inputs.empty()) return;
    if (targets.size() == 1) {
        quantized_matvec_batch(*targets[0].first, inputs, targets[0].second, kernels);
        return;
    }
    const std::size_t count = inputs.size();
    if (count == 1) {
        std::vector<std::pair<const QuantizedMatrix*, std::span<float>>> single_targets;
        single_targets.reserve(targets.size());
        for (const auto& [mat, outs] : targets) {
            if (outs.size() != 1)
                throw std::invalid_argument("quantized_matvec_batch_multi output count mismatch");
            single_targets.emplace_back(mat, outs[0]);
        }
        quantized_matvec_multi(inputs[0], single_targets, kernels);
        return;
    }
#ifdef POCKETFORGE_MATVEC_AVX2
    bool all_r8_vnni = q4_q8k_avx2_available() && q8k_avxvnni_available();
    std::size_t total_outs = 0;
    for (const auto& [mat, outs] : targets) {
        if (outs.size() != count)
            throw std::invalid_argument("quantized_matvec_batch_multi output count mismatch");
        for (std::size_t t = 0; t < count; ++t)
            validate_matvec_dimensions(mat->tensor_, inputs[t], outs[t]);
        const auto enc = mat->tensor_.encoding;
        const bool ok_enc = (enc == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2) ||
                            (enc == Encoding::q5_k && kernels.q5_q8k && kernels.q5 == MatvecKernel::avx2) ||
                            (enc == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2);
        if (!ok_enc || mat->repacked_view_.empty()) all_r8_vnni = false;
        total_outs += count;
    }
    if (all_r8_vnni) {
        const auto compute_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::size_t blocks = inputs[0].size() / q6k_block_values;
        thread_local std::vector<Q8KActivationBlock> flat_buf;
        quantize_q8k_block_major(inputs, blocks, flat_buf, kernels.workers, kernels.pool);
        const std::span<const Q8KActivationBlock> flat(flat_buf);

        thread_local std::vector<float*> out_ptrs;
        out_ptrs.resize(total_outs);
        struct BatchJob {
            const QuantizedMatrix* mat;
            float* const* outs;
            std::size_t first_row;
            std::size_t row_count;
            std::size_t group_bytes;
        };
        thread_local std::vector<BatchJob> jobs;
        jobs.clear();
        const std::size_t worker_count = (kernels.pool && kernels.workers > 1) ? kernels.pool->worker_count() : 1;
        std::size_t ptr_offset = 0;
        for (const auto& [mat, outs] : targets) {
            float* const* base_ptr = out_ptrs.data() + ptr_offset;
            for (std::size_t t = 0; t < count; ++t) out_ptrs[ptr_offset + t] = outs[t].data();
            ptr_offset += count;
            const std::size_t rows = outs[0].size();
            const std::size_t blk_bytes = mat->tensor_.encoding == Encoding::q4_k ? q4k_r8_block_bytes :
                mat->tensor_.encoding == Encoding::q5_k ? q5k_r8_block_bytes : q6k_r8_block_bytes;
            const std::size_t group_bytes = blocks * blk_bytes;
            if (worker_count <= 1 || rows < 64) {
                jobs.push_back({mat, base_ptr, 0, rows, group_bytes});
            } else {
                const std::size_t raw_chunk = std::max<std::size_t>(8, rows / (worker_count * 4));
                const std::size_t chunk_rows = std::min<std::size_t>(64, (raw_chunk + 7) & ~std::size_t{7});
                for (std::size_t r = 0; r < rows; r += chunk_rows)
                    jobs.push_back({mat, base_ptr, r, std::min(chunk_rows, rows - r), group_bytes});
            }
        }
        const std::span<const BatchJob> job_span(jobs);
        const auto exec_job = [&](const BatchJob& j) {
            const std::uint8_t* ptr = j.mat->repacked_view_.data() + (j.first_row / 8) * j.group_bytes;
            for (std::size_t t_base = 0; t_base < count; t_base += 64) {
                const std::size_t batch = std::min<std::size_t>(64, count - t_base);
                switch (j.mat->tensor_.encoding) {
                case Encoding::q4_k:
                    avxvnni_q45_r8_ntok<true>(ptr, flat.data(), blocks, count, t_base, batch, j.row_count, j.outs + t_base, j.first_row);
                    break;
                case Encoding::q5_k:
                    avxvnni_q45_r8_ntok<false>(ptr, flat.data(), blocks, count, t_base, batch, j.row_count, j.outs + t_base, j.first_row);
                    break;
                case Encoding::q6_k:
                    avxvnni_q6_r8_ntok(ptr, flat.data(), blocks, count, t_base, batch, j.row_count, j.outs + t_base, j.first_row);
                    break;
                default: break;
                }
            }
        };
        if (worker_count > 1 && job_span.size() > 1) {
            std::atomic<std::size_t> next_job{0};
            kernels.pool->parallel_for([&](std::size_t, std::size_t) {
                for (;;) {
                    const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= job_span.size()) break;
                    exec_job(job_span[idx]);
                }
            });
        } else {
            for (const auto& j : job_span) exec_job(j);
        }
        if (profile_enabled) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
            matvec_profile.compute_nanoseconds += elapsed;
            const auto per_target = elapsed / targets.size();
            for (const auto& [mat, _] : targets) {
                matvec_profile.calls += count;
                const auto idx = matvec_profile_index(mat->tensor_.encoding);
                matvec_profile.by_encoding[idx].calls += count;
                matvec_profile.by_encoding[idx].compute_nanoseconds += per_target;
                matvec_profile.by_tensor[mat->tensor_name_].calls += count;
                matvec_profile.by_tensor[mat->tensor_name_].compute_nanoseconds += per_target;
            }
        }
        return;
    }
#endif
    for (const auto& [mat, outs] : targets)
        quantized_matvec_batch(*mat, inputs, outs, kernels);
}

} // namespace pocketforge
