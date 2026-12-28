#pragma once

#include "pocketforge/qwen35.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/qwen35_attention.hpp"
#include "pocketforge/qwen35_deltanet.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>

namespace pocketforge {
struct DecoderStageProfile {
    std::uint64_t embedding_ns = 0, deltanet_ns = 0, attention_ns = 0;
    std::uint64_t deltanet_recurrence_ns = 0;
    std::uint64_t ffn_ns = 0, logits_ns = 0, publish_ns = 0;
};
void start_decoder_stage_profile() noexcept;
DecoderStageProfile stop_decoder_stage_profile() noexcept;
void record_deltanet_recurrence_time(std::uint64_t nanoseconds) noexcept;

// Single sequence, single caller. Each successful step returns vocabulary
// logits in token ID order and advances the sequence by one position.
class Qwen35Decoder {
public:
    struct GateUpCacheBudget {
        std::uint64_t available_bytes;
    };
    // A bool selects the cache explicitly. A budget requests automatic admission.
    using GateUpCachePolicy = std::variant<bool, GateUpCacheBudget>;
    struct GateUpCacheAdmission {
        std::uint64_t state_bytes;
        std::uint64_t required_bytes;
        bool enabled;
    };

    Qwen35Decoder(std::filesystem::path model, std::size_t capacity,
                  MatvecKernels kernels = {}, bool cache_prefill_ffn_down = false,
                  bool cache_deltanet_f32 = false, bool cache_deltanet_alpha_beta = true,
                  GateUpCachePolicy gate_up_cache = false, bool cache_deltanet_quantized = false,
                  std::filesystem::path repacked_path = {});
    Qwen35Decoder(const Qwen35Decoder&) = delete;
    Qwen35Decoder& operator=(const Qwen35Decoder&) = delete;

    std::uint64_t deltanet_quantized_cache_bytes() const noexcept { return deltanet_quantized_cache_bytes_; }

    std::optional<GateUpCacheAdmission> gate_up_cache_admission() const noexcept {
        return gate_up_cache_admission_;
    }
    const ThreadPool* thread_pool() const noexcept { return pool_.get(); }

    std::vector<float> step(std::uint32_t token_id);
    // At most 64 rows per chunk (~60 MiB max if all vocab rows requested). A chunk commits as a unit.
    static constexpr std::size_t max_chunk = 64;
    std::vector<std::vector<float>> prefill_chunk(std::span<const std::uint32_t> tokens,
        const std::atomic_bool* cancel = nullptr);
    // Returns the last prompt row. Cancellation returns an empty result from
    // either prefill API. Earlier complete chunks remain committed.
    std::vector<float> prefill(std::span<const std::uint32_t> tokens,
        std::size_t chunk_size = 1, const std::atomic_bool* cancel = nullptr);
    // Encodes raw UTF-8 and evaluates all resulting IDs in order.
    std::vector<float> evaluate_text(std::string_view utf8, std::size_t chunk_size = 1);
    std::size_t committed_length() const noexcept { return length_; }
    std::size_t capacity() const noexcept { return capacity_; }
    const MatvecKernels& kernels() const noexcept { return kernels_; }
    void reset() noexcept;
    void set_workers(std::size_t workers, WorkerPlacement placement);

private:
    friend struct Qwen35PrefillCheck;
    using Mixer = std::variant<std::unique_ptr<Qwen35Attention>, std::unique_ptr<Qwen35DeltaNet>>;
    std::vector<float> step(std::uint32_t token_id, bool return_logits);
    std::optional<std::vector<std::vector<float>>> evaluate_chunk(
        std::span<const std::uint32_t> tokens, std::size_t logit_rows,
        const std::atomic_bool* cancel);
    GateUpCacheAdmission estimate_gate_up_cache(GateUpCacheBudget budget, bool cache_deltanet_f32) const;
    void validate_tokens(std::span<const std::uint32_t>) const;
    std::vector<float> project_logits(std::span<const float>);
    void discard_pending() noexcept;
    void publish(std::size_t count);

    std::filesystem::path model_;
    Directory directory_;
    std::size_t capacity_;
    std::unique_ptr<ThreadPool> pool_;
    MatvecKernels kernels_;
    std::size_t length_ = 0;
    std::array<Mixer, Qwen35Layout::layers> layers_;
    std::vector<float> output_gain_;
    std::unique_ptr<QuantizedMatrix> output_weights_;
    // Immutable compressed weights, independent of the sequence commit cursor.
    bool cache_prefill_ffn_down_;
    bool cache_deltanet_alpha_beta_;
    bool cache_prefill_ffn_gate_up_ = false;
    std::uint64_t deltanet_quantized_cache_bytes_ = 0;
    std::optional<GateUpCacheAdmission> gate_up_cache_admission_;
    std::array<std::unique_ptr<QuantizedMatrix>, Qwen35Layout::layers> prefill_ffn_down_;
    std::array<std::array<std::unique_ptr<QuantizedMatrix>, 2>, Qwen35Layout::layers> prefill_ffn_gate_up_;
    // Zero-RAM mapped FFN views when directory_.mapped_file is active.
    std::array<std::array<std::unique_ptr<QuantizedMatrix>, 3>, Qwen35Layout::layers> mapped_ffn_views_;
};
} // namespace pocketforge
