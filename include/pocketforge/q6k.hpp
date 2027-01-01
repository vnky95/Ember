#pragma once

#include "pocketforge/gguf.hpp"
#include "pocketforge/repack.hpp"
#include "pocketforge/thread_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace pocketforge {

inline constexpr std::size_t q6k_block_values = 256;
inline constexpr std::size_t q6k_block_bytes = 210;
inline constexpr std::size_t q4k_block_bytes = 144;
inline constexpr std::size_t q5k_block_bytes = 176;
inline constexpr std::size_t legacy_block_values = 32;
inline constexpr std::size_t q5_0_block_bytes = 22;
inline constexpr std::size_t q5_1_block_bytes = 24;
inline constexpr std::size_t q8_0_block_bytes = 34;

enum class MatvecKernel { scalar, avx2 };
using Q6Kernel = MatvecKernel;

struct MatvecKernels {
    MatvecKernel q4 = MatvecKernel::scalar;
    MatvecKernel q5 = MatvecKernel::scalar;
    MatvecKernel q6 = MatvecKernel::scalar;
    std::size_t workers = 1;
    WorkerPlacement placement = WorkerPlacement::os;
    ThreadPool* pool = nullptr;
    bool pair_prefill_ffn_q4 = false;
    bool pair_prefill_ffn_q6 = false;
    bool pair_prefill_ffn_q4_down = false;
    bool pair_prefill_qkv_q5 = false;
    bool q4_q8k = false; // Use Q8_K activations for Q4_K projections.
    bool q5_q8k = false; // Use Q8_K activations for Q5_K projections.
    bool q6_q8k = false; // Use Q8_K activations for Q6_K projections.

    constexpr MatvecKernels() = default;
    // Preserve the original single-argument Q6_K selection.
    constexpr MatvecKernels(Q6Kernel selected) : q6(selected) {}
};
struct MatvecProfileEntry {
    std::uint64_t calls = 0, reads = 0, bytes_read = 0;
    std::uint64_t paired_calls = 0; // One dispatch per pair, two logical projections.
    std::uint64_t buffer_nanoseconds = 0, open_seek_nanoseconds = 0;
    std::uint64_t read_nanoseconds = 0, compute_nanoseconds = 0;
};
struct MatvecProfile : MatvecProfileEntry {
    std::array<MatvecProfileEntry, 6> by_encoding{};
    std::map<std::string, MatvecProfileEntry> by_tensor;
};
void start_matvec_profile() noexcept;
MatvecProfile stop_matvec_profile() noexcept;
bool matvec_avx2_available() noexcept;
bool q4_q8k_avx2_available() noexcept;
bool q8k_avxvnni_available() noexcept;
inline bool q6k_avx2_available() noexcept { return matvec_avx2_available(); }

// In-memory projections. The three spans must be disjoint. Returns the
// kernel used, falling back to scalar if AVX2 is unavailable.
MatvecKernel q4k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                        std::span<float> output, MatvecKernel requested);
MatvecKernel q5k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                        std::span<float> output, MatvecKernel requested);
Q6Kernel q6k_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                    std::span<float> output, Q6Kernel requested);
MatvecKernel q5_0_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested);
MatvecKernel q5_1_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested);
MatvecKernel q8_0_matvec(std::span<const std::uint8_t> weights, std::span<const float> input,
                         std::span<float> output, MatvecKernel requested);

// Decodes one GGML Q6_K block (ql, qh, signed scales, little-endian f16 d).
void decode_q6k_block(const std::uint8_t* block, float* output);

// Decodes one GGML K-quant or legacy 32-value block.
void decode_q4k_block(const std::uint8_t* block, float* output);
void decode_q5k_block(const std::uint8_t* block, float* output);
void decode_q5_0_block(const std::uint8_t* block, float* output);
void decode_q5_1_block(const std::uint8_t* block, float* output);
void decode_q8_0_block(const std::uint8_t* block, float* output);

// Reads and decodes one row from Qwen3.5 token_embd.weight (Q4_K/Q5_K/Q6_K).
// Tensor dimensions use GGUF order: row width is shape[0] and rows are indexed by shape[1].
std::vector<float> read_qwen35_embedding(
    const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t token_id);

// Reads one row from any rank-1 or rank-2 Q4_K/Q5_K/Q6_K tensor in the directory.
std::vector<float> read_quantized_tensor_row(
    const std::filesystem::path& model_path, const Directory& directory,
    const std::string& tensor_name, std::uint64_t row_index);

// Q4_K/Q5_K/Q6_K matrix-vector product. Matrix rows follow GGUF dimensions
// [input_width, output_rows]. The optional Q8_K activation paths use blocked accumulation.
void quantized_matvec(
    const std::filesystem::path& model_path, const Directory& directory,
    const std::string& tensor_name, std::span<const float> input,
    std::span<float> output, MatvecKernels kernels = {});

// Owns one checked compressed matrix. Reuse its bytes for multiple projections.
class QuantizedMatrix {
public:
    QuantizedMatrix(const std::filesystem::path& model_path, const Directory& directory,
                    const std::string& tensor_name);
    QuantizedMatrix(const QuantizedMatrix&) = delete;
    QuantizedMatrix& operator=(const QuantizedMatrix&) = delete;

private:
    QuantizedMatrix(const std::filesystem::path&, const Directory&, const Tensor&, std::string);
    friend void quantized_matvec(const std::filesystem::path&, const Directory&, const std::string&,
                                 std::span<const float>, std::span<float>, MatvecKernels);
    friend void quantized_matvec(const QuantizedMatrix&, std::span<const float>,
                                 std::span<float>, MatvecKernels);

    friend void quantized_matvec_pair(const QuantizedMatrix&,
        const std::array<std::span<const float>, 2>&, const std::array<std::span<float>, 2>&, MatvecKernels);

    friend void quantized_matvec_batch(const QuantizedMatrix&,
        std::span<const std::span<const float>>, std::span<const std::span<float>>, MatvecKernels);

    friend bool quantized_ffn_gate_up_swiglu(const QuantizedMatrix& gate, const QuantizedMatrix& up,
        std::span<const float> input, std::span<float> activated, MatvecKernels kernels);

    friend void quantized_matvec_multi(std::span<const float> input,
        std::span<const std::pair<const QuantizedMatrix*, std::span<float>>> targets,
        MatvecKernels kernels);

    friend void quantized_matvec_batch_multi(
        std::span<const std::span<const float>> inputs,
        std::span<const std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>> targets,
        MatvecKernels kernels);

    Tensor tensor_;
    std::string tensor_name_;
    std::shared_ptr<const MappedFile> mapped_owner_;
    std::unique_ptr<std::uint8_t[]> bytes_;
    std::span<const std::uint8_t> view_;
    std::shared_ptr<const MappedFile> repacked_owner_;
    std::span<const std::uint8_t> repacked_view_;
    RepackedEncoding repacked_encoding_ = RepackedEncoding::none;
    std::uint64_t repacked_padded_rows_ = 0;
};

void quantized_matvec(const QuantizedMatrix& matrix, std::span<const float> input,
                      std::span<float> output, MatvecKernels kernels = {});

// Projects two independent inputs through one matrix. AVX2 Q4_K, Q5_K and Q6_K
// share decoded weights. Output spans must be disjoint.
void quantized_matvec_pair(const QuantizedMatrix& matrix,
    const std::array<std::span<const float>, 2>& inputs,
    const std::array<std::span<float>, 2>& outputs, MatvecKernels kernels);

// Projects N independent inputs through one matrix, keeping each weight shard
// resident in L2 cache while processing 4-token Q8_K micro-batches.
void quantized_matvec_batch(const QuantizedMatrix& matrix,
    std::span<const std::span<const float>> inputs,
    std::span<const std::span<float>> outputs, MatvecKernels kernels);

// Fused gate + up + SwiGLU (SiLU(gate) * up) on a shared input for Q4_K x Q8_K AVX2.
// Returns false if the fused Q8_K path is inapplicable (caller falls back).
bool quantized_ffn_gate_up_swiglu(const QuantizedMatrix& gate, const QuantizedMatrix& up,
    std::span<const float> input, std::span<float> activated, MatvecKernels kernels);

// Projects one shared input across multiple matrices using one Q8_K quantization and one pool barrier.
void quantized_matvec_multi(std::span<const float> input,
    std::span<const std::pair<const QuantizedMatrix*, std::span<float>>> targets,
    MatvecKernels kernels);

// Projects N independent shared inputs across multiple matrices using one block-major Q8_K
// quantization and one pool barrier.
void quantized_matvec_batch_multi(
    std::span<const std::span<const float>> inputs,
    std::span<const std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>> targets,
    MatvecKernels kernels);

} // namespace pocketforge
