#pragma once

#include "pocketforge/q6k.hpp"
#include "pocketforge/qwen2.hpp"
#include "pocketforge/thread_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace pocketforge {

class Qwen2Decoder {
public:
    Qwen2Decoder(std::filesystem::path model, std::size_t capacity,
                 MatvecKernels kernels = {}, std::filesystem::path repacked_path = {});
    Qwen2Decoder(const Qwen2Decoder&) = delete;
    Qwen2Decoder& operator=(const Qwen2Decoder&) = delete;

    static constexpr std::size_t max_chunk = 64;

    std::vector<float> step(std::uint32_t token_id);
    std::vector<std::vector<float>> prefill_chunk(std::span<const std::uint32_t> tokens,
                                                  const std::atomic_bool* cancel = nullptr);
    std::vector<float> prefill(std::span<const std::uint32_t> tokens,
                               std::size_t chunk_size = 1,
                               const std::atomic_bool* cancel = nullptr);

    std::size_t committed_length() const noexcept { return length_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t vocab_size() const noexcept { return cfg_.vocabulary; }
    const MatvecKernels& kernels() const noexcept { return kernels_; }
    const ThreadPool* thread_pool() const noexcept { return pool_.get(); }
    const Qwen2Config& config() const noexcept { return cfg_; }

    void reset() noexcept { length_ = 0; }
    void set_workers(std::size_t workers, WorkerPlacement placement);

private:
    struct Layer {
        std::vector<float> attn_norm;
        std::unique_ptr<QuantizedMatrix> wq, wk, wv, wo;
        std::vector<float> bq, bk, bv, bo;
        std::vector<float> ffn_norm;
        std::unique_ptr<QuantizedMatrix> ffn_gate, ffn_up, ffn_down;
        std::vector<float> k_cache;
        std::vector<float> v_cache;
    };

    void validate_tokens(std::span<const std::uint32_t> tokens) const;
    void apply_rope_neox(std::span<float> vec, std::size_t n_heads, std::size_t pos) const;
    void gqa_attention(const Layer& layer, std::size_t pos, std::span<const float> q,
                       std::span<float> attn_out, std::vector<float>& scores) const;
    std::vector<float> evaluate_step_internal(std::uint32_t token_id, bool return_logits);
    std::vector<std::vector<float>> evaluate_chunk_internal(
        std::span<const std::uint32_t> tokens, std::size_t logit_rows,
        const std::atomic_bool* cancel);

    std::filesystem::path model_;
    Directory directory_;
    Qwen2Config cfg_{};
    std::size_t capacity_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    MatvecKernels kernels_{};
    std::size_t length_ = 0;

    std::vector<float> inv_freq_;
    std::unique_ptr<QuantizedMatrix> token_embd_weights_;
    std::vector<float> output_norm_;
    std::unique_ptr<QuantizedMatrix> separate_output_weights_;
    const QuantizedMatrix* output_weights_ = nullptr;
    std::vector<Layer> layers_;

    // Reusable single-step scratch buffers (zero heap churn during decode).
    std::vector<float> step_hidden_;
    std::vector<float> step_norm_;
    std::vector<float> step_q_;
    std::vector<float> step_attn_out_;
    std::vector<float> step_proj_;
    std::vector<float> step_gate_;
    std::vector<float> step_up_;
    std::vector<float> step_scores_;
};

} // namespace pocketforge
