#pragma once
#include <cstddef>
#include <span>
namespace pocketforge {
// Scalar reference operation. Weights are row-major.
void dense_matvec_f32(std::span<const float> weights, std::span<const float> input,
                      std::span<float> output, std::size_t rows, std::size_t columns);

// Scalar GGML-style RMS normalization (without the separate learned weight multiply).
void rms_norm_f32(std::span<const float> input, std::span<float> output, float epsilon);

// Elementwise F32 operations. Exact in-place output aliasing is supported.
void multiply_f32(std::span<const float> left, std::span<const float> right,
                  std::span<float> output);
void silu_f32(std::span<const float> input, std::span<float> output);
// Qwen3.5 parallel-gate FFN: SiLU(gate) multiplied elementwise by up.
void swiglu_f32(std::span<const float> gate, std::span<const float> up,
                std::span<float> output);
}
