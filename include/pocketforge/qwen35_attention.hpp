#pragma once

#include "pocketforge/q6k.hpp"

#include <array>
#include <memory>
#include <span>

namespace pocketforge {

struct Qwen35AttentionTrace {
    std::vector<float> normalized, packed_qg, query, gate, key, value;
    std::vector<float> query_norm, key_norm, query_rot, key_rot;
    std::vector<float> scores, probabilities; // Head-major, with position + 1 entries per head.
    std::vector<float> context, gate_sigmoid, gated, projected, output;
};

// Owns F32 KV for one full-attention layer and one sequence. The caller must
// use the same model file and matching directory throughout that sequence.
class Qwen35Attention {
public:
    Qwen35Attention(std::uint32_t layer, std::size_t capacity);
    Qwen35Attention(const Qwen35Attention&) = delete;
    Qwen35Attention& operator=(const Qwen35Attention&) = delete;

    // Reads committed history and stages the next row only after successful evaluation.
    Qwen35AttentionTrace evaluate(const std::filesystem::path& model_path,
        const Directory& directory, std::size_t position, std::span<const float> residual,
        MatvecKernels kernels = {});
    void evaluate_step(const std::filesystem::path& model_path,
        const Directory& directory, std::size_t position, std::span<float> residual,
        MatvecKernels kernels = {});
    void commit();
    void discard() noexcept { pending_ = false; }
    void reset() noexcept;
    std::size_t committed_length() const noexcept { return length_; }

private:
    friend class Qwen35Decoder;
    friend struct Qwen35PrefillCheck;
    struct ChunkWeights;
    void load_mapped_weights(const std::filesystem::path&, const Directory&);
    void stage_chunk(const std::filesystem::path&, const Directory&,
                     std::span<std::vector<float>> rows, MatvecKernels);
    Qwen35AttentionTrace evaluate_row(const std::filesystem::path&, const Directory&,
        std::size_t position, std::span<const float>, MatvecKernels,
        const ChunkWeights* weights = nullptr, Qwen35AttentionTrace* precomputed = nullptr,
        bool skip_output_projection = false);
    void store_pending(std::size_t position) noexcept;
    void commit_pending(std::size_t count = 1) noexcept;

    static constexpr std::size_t row_width = 1024;
    static constexpr std::uint64_t state_bytes(std::uint32_t capacity) noexcept {
        // Two KV tables and two pending rows.
        return (std::uint64_t{capacity} + 1) * 2 * row_width * sizeof(float);
    }
    std::uint32_t layer_;
    std::size_t capacity_;
    std::size_t length_ = 0;
    bool pending_ = false;
    std::vector<float> keys_, values_;
    std::array<float, row_width> pending_key_{}, pending_value_{};
    std::shared_ptr<const ChunkWeights> mapped_weights_;
};

} // namespace pocketforge
