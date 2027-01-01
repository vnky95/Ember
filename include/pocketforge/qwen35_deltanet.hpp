#pragma once

#include "pocketforge/q6k.hpp"

#include <optional>
#include <span>

namespace pocketforge {

struct Qwen35DeltaNetTrace {
    std::vector<float> normalized, raw_qkv, z, alpha, beta_logits, beta, log_decay, decay;
    std::vector<float> convolution, activated, query, key, prediction, delta, core;
    std::vector<float> output_norm, gated, projected, output;
};

// One recurrent layer and sequence. A sequence must use one model throughout.
class Qwen35DeltaNet {
public:
    Qwen35DeltaNet(std::uint32_t layer, std::size_t capacity);
    Qwen35DeltaNet(const Qwen35DeltaNet&) = delete;
    Qwen35DeltaNet& operator=(const Qwen35DeltaNet&) = delete;

    Qwen35DeltaNetTrace evaluate(const std::filesystem::path& model, const Directory& directory,
        std::size_t position, std::span<const float> residual,
        MatvecKernels kernels = {});
    void evaluate_step(const std::filesystem::path& model, const Directory& directory,
        std::size_t position, std::span<float> residual,
        MatvecKernels kernels = {});
    void commit();
    void discard() noexcept { pending_ = false; }
    void reset() noexcept;
    std::size_t committed_length() const noexcept { return length_; }

    // Views are valid until the next mutation. Unavailable pending state yields empty spans.
    std::span<const float> history() const noexcept { return history_; }
    std::span<const float> matrix() const noexcept { return matrix_; }
    std::span<const float> pending_history() const noexcept;
    std::span<const float> pending_matrix() const noexcept;

private:
    friend class Qwen35Decoder;
    struct ProjectionWeights {
        ProjectionWeights(const std::filesystem::path&, const Directory&, const std::string& prefix,
                          bool include_alpha_beta);
        QuantizedMatrix qkv, gate, output;
        std::unique_ptr<QuantizedMatrix> alpha, beta;
    };
    struct F32Weights {
        std::vector<float> input_norm, dt_bias, decay, convolution, output_norm;
    };
    static std::uint64_t state_bytes() noexcept;
    static std::uint64_t f32_weight_bytes(std::size_t hidden) noexcept;
    std::uint64_t projection_weight_bytes(const Directory&) const;
    void load_projection_weights(const std::filesystem::path&, const Directory&);
    void load_f32_weights(const std::filesystem::path&, const Directory&);
    void stage_chunk(const std::filesystem::path&, const Directory&,
                     std::span<std::vector<float>> rows, MatvecKernels, bool cache_alpha_beta);
    std::vector<float> normalize_input(const std::filesystem::path&, const Directory&,
        const std::string& prefix, std::span<const float> residual, float epsilon) const;
    Qwen35DeltaNetTrace evaluate_row(const std::filesystem::path&, const Directory&,
        std::span<const float> residual, MatvecKernels,
        std::span<const float> history, std::span<const float> matrix,
        const ProjectionWeights* weights = nullptr, Qwen35DeltaNetTrace trace = {},
        bool skip_output_projection = false);
    void commit_pending(std::size_t count = 1) noexcept;

    std::uint32_t layer_;
    std::size_t capacity_;
    std::size_t length_ = 0;
    bool pending_ = false;
    std::optional<F32Weights> f32_weights_;
    // Immutable GGUF payload shared by prefill and decode for this layer.
    std::optional<ProjectionWeights> projection_weights_;
    std::vector<float> history_, matrix_, next_history_, next_matrix_;
};
} // namespace pocketforge
