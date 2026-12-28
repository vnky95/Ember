#pragma once

#include "pocketforge/q6k.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace pocketforge {

struct Qwen35FfnTrace {
    std::vector<float> normalized;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> activated;
    std::vector<float> down;
    std::vector<float> output;
};

// Runs the dense Qwen3.5 FFN sublayer for one residual vector, exposing
// intermediate tensors for numerical comparison. The attention sublayer is excluded.
// A non-null cached_down must hold this model and layer's down weights.
Qwen35FfnTrace qwen35_ffn(
    const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<const float> residual_input,
    MatvecKernels kernels = {}, const QuantizedMatrix* cached_down = nullptr,
    const QuantizedMatrix* cached_gate = nullptr, const QuantizedMatrix* cached_up = nullptr);
// Allocation-free decode fast path updating `residual` in-place.
void qwen35_ffn_step(
    const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<float> residual, MatvecKernels kernels,
    const QuantizedMatrix* gate, const QuantizedMatrix* up, const QuantizedMatrix* down);
// Updates caller-owned scratch rows. False means cancellation interrupted the chunk.
// A non-null down_cache must belong to this model and layer.
bool qwen35_ffn_chunk(const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<std::vector<float>> rows, MatvecKernels kernels,
    const std::atomic_bool* cancel, std::unique_ptr<QuantizedMatrix>* down_cache = nullptr,
    std::array<std::unique_ptr<QuantizedMatrix>, 2>* gate_up_cache = nullptr);

} // namespace pocketforge
