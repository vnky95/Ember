#include "pocketforge/qwen35_decoder.hpp"

#include "pocketforge/dense.hpp"
#include "pocketforge/mapped_file.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/repack.hpp"
#include "pocketforge/qwen35_ffn.hpp"
#include "pocketforge/qwen35_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace pocketforge {
namespace {
thread_local bool stage_profile_active = false;
thread_local DecoderStageProfile stage_profile{};
void add_stage_time(std::uint64_t& target, std::chrono::steady_clock::time_point start) {
    if (stage_profile_active)
        target += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
}
}
void start_decoder_stage_profile() noexcept { stage_profile = {}; stage_profile_active = true; }
DecoderStageProfile stop_decoder_stage_profile() noexcept { stage_profile_active = false; return stage_profile; }
void record_deltanet_recurrence_time(std::uint64_t nanoseconds) noexcept {
    if (stage_profile_active) stage_profile.deltanet_recurrence_ns += nanoseconds;
}

Qwen35Decoder::Qwen35Decoder(std::filesystem::path model, std::size_t capacity,
                             MatvecKernels kernels, bool cache_prefill_ffn_down, bool cache_deltanet_f32,
                             bool cache_deltanet_alpha_beta, GateUpCachePolicy gate_up_cache,
                             bool cache_deltanet_quantized, std::filesystem::path repacked_path)
    : model_(std::move(model)), directory_(read_gguf(model_)),
      config_(Qwen35Config::from_directory(directory_)), capacity_(capacity), kernels_(kernels),
      layers_(config_.layers),
      cache_prefill_ffn_down_(cache_prefill_ffn_down),
      cache_deltanet_alpha_beta_(cache_deltanet_alpha_beta),
      prefill_ffn_down_(config_.layers),
      prefill_ffn_gate_up_(config_.layers),
      mapped_ffn_views_(config_.layers) {
    directory_.layout_validated = true;
    directory_.mapped_file = MappedFile::open(model_);
    if (!repacked_path.empty()) {
        directory_.repacked_directory = std::make_shared<RepackedDirectory>(
            open_repacked_r8(repacked_path, directory_));
    }
    if (!kernels_.pool && (kernels_.workers > 1 || kernels_.placement != WorkerPlacement::os)) {
        pool_ = std::make_unique<ThreadPool>(kernels_.workers, kernels_.placement);
        kernels_.pool = pool_.get();
    }
    if (capacity_ == 0 || capacity_ > config_.context_length)
        throw std::invalid_argument("decoder capacity must fit the model context");
    output_gain_ = read_f32_vector(model_, directory_, "output_norm.weight", config_.hidden);
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        if (directory_.mapped_file) {
            mapped_ffn_views_[layer][0] = std::make_unique<QuantizedMatrix>(model_, directory_, prefix + "ffn_gate.weight");
            mapped_ffn_views_[layer][1] = std::make_unique<QuantizedMatrix>(model_, directory_, prefix + "ffn_up.weight");
            mapped_ffn_views_[layer][2] = std::make_unique<QuantizedMatrix>(model_, directory_, prefix + "ffn_down.weight");
        }
        if (config_.recurrent(layer)) {
            auto mixer = std::make_unique<Qwen35DeltaNet>(layer, capacity_);
            if (cache_deltanet_f32) mixer->load_f32_weights(model_, directory_);
            if (cache_deltanet_quantized) {
                deltanet_quantized_cache_bytes_ += mixer->projection_weight_bytes(directory_);
                mixer->load_projection_weights(model_, directory_);
            } else if (directory_.mapped_file) {
                mixer->load_projection_weights(model_, directory_);
            }
            layers_[layer] = std::move(mixer);
        } else {
            auto mixer = std::make_unique<Qwen35Attention>(layer, capacity_);
            if (directory_.mapped_file) mixer->load_mapped_weights(model_, directory_);
            layers_[layer] = std::move(mixer);
        }
    }
    if (const auto* budget = std::get_if<GateUpCacheBudget>(&gate_up_cache)) {
        gate_up_cache_admission_ = estimate_gate_up_cache(*budget, cache_deltanet_f32);
        cache_prefill_ffn_gate_up_ = gate_up_cache_admission_->enabled;
    } else {
        cache_prefill_ffn_gate_up_ = std::get<bool>(gate_up_cache);
    }
}

Qwen35Decoder::GateUpCacheAdmission Qwen35Decoder::estimate_gate_up_cache(
    GateUpCacheBudget budget, bool cache_deltanet_f32) const {
    // The constructor has checked capacity against the uint32_t model limit.
    const auto attention_bytes = Qwen35Attention::state_bytes(static_cast<std::uint32_t>(capacity_));
    constexpr std::uint64_t reserve_bytes = std::uint64_t{1} << 30;
    const auto& tensors = directory_.tensors;
    std::uint64_t state_bytes = 0;
    std::uint64_t weight_bytes = tensors.at("output_norm.weight").bytes +
                                 tensors.at("token_embd.weight").bytes +
                                 (config_.has_output_weight ? tensors.at("output.weight").bytes : 0);
    for (unsigned layer = 0; layer < config_.layers; ++layer) {
        if (config_.recurrent(layer)) {
            state_bytes += Qwen35DeltaNet::state_bytes();
            if (cache_deltanet_f32) weight_bytes += Qwen35DeltaNet::f32_weight_bytes(config_.hidden);
        } else {
            state_bytes += attention_bytes;
        }
        const auto prefix = "blk." + std::to_string(layer) + ".";
        weight_bytes += tensors.at(prefix + "ffn_gate.weight").bytes;
        weight_bytes += tensors.at(prefix + "ffn_up.weight").bytes;
        if (cache_prefill_ffn_down_)
            weight_bytes += tensors.at(prefix + "ffn_down.weight").bytes;
    }
    const auto required_bytes = state_bytes + weight_bytes + deltanet_quantized_cache_bytes_ + reserve_bytes;
    return {state_bytes, required_bytes, budget.available_bytes >= required_bytes};
}

std::vector<float> Qwen35Decoder::project_logits(std::span<const float> residual) {
    thread_local std::vector<float> normalized;
    normalized.resize(config_.hidden);
    rms_norm_f32(residual, normalized, config_.rms_epsilon);
    multiply_f32(normalized, output_gain_, normalized);
    std::vector<float> logits(config_.vocabulary);
    if (!output_weights_) {
        output_weights_ = std::make_unique<QuantizedMatrix>(
            model_, directory_, config_.has_output_weight ? "output.weight" : "token_embd.weight");
    }
    quantized_matvec(*output_weights_, normalized, logits, kernels_);
    if (!std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("non-finite decoder logits");
    return logits;
}

void Qwen35Decoder::discard_pending() noexcept {
    for (auto& layer : layers_)
        std::visit([](auto& mixer) noexcept { mixer->discard(); }, layer);
}

void Qwen35Decoder::publish(std::size_t count) {
    // Every mixer must have finished before the first non-throwing commit.
    for (const auto& layer : layers_) {
        const bool ready = std::visit([&](const auto& mixer) {
            return mixer->pending_ && mixer->committed_length() == length_;
        }, layer);
        if (!ready) throw std::logic_error("decoder layer state is out of sync");
    }
    for (auto& layer : layers_)
        std::visit([count](auto& mixer) noexcept { mixer->commit_pending(count); }, layer);
    length_ += count;
}

std::vector<float> Qwen35Decoder::step(std::uint32_t token_id) {
    return step(token_id, true);
}

std::vector<float> Qwen35Decoder::step(std::uint32_t token_id, bool return_logits) {
    if (token_id >= config_.vocabulary) throw std::out_of_range("token ID is outside the vocabulary");
    if (length_ == capacity_) throw std::out_of_range("decoder context is full");
    const auto embedding_start = std::chrono::steady_clock::now();
    const auto embedding = read_qwen35_embedding(model_, directory_, token_id);
    add_stage_time(stage_profile.embedding_ns, embedding_start);
    thread_local std::vector<float> residual;
    residual.resize(config_.hidden);
    std::copy(embedding.begin(), embedding.end(), residual.begin());
    try {
        for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
            const auto mixer_start = std::chrono::steady_clock::now();
            std::visit([&](auto& mixer) {
                mixer->evaluate_step(model_, directory_, length_, residual, kernels_);
            }, layers_[layer]);
            if (config_.recurrent(layer))
                add_stage_time(stage_profile.deltanet_ns, mixer_start);
            else
                add_stage_time(stage_profile.attention_ns, mixer_start);
            const auto ffn_start = std::chrono::steady_clock::now();
            const auto* gate = prefill_ffn_gate_up_[layer][0] ? prefill_ffn_gate_up_[layer][0].get() : mapped_ffn_views_[layer][0].get();
            const auto* up = prefill_ffn_gate_up_[layer][1] ? prefill_ffn_gate_up_[layer][1].get() : mapped_ffn_views_[layer][1].get();
            const auto* down = prefill_ffn_down_[layer] ? prefill_ffn_down_[layer].get() : mapped_ffn_views_[layer][2].get();
            qwen35_ffn_step(model_, directory_, layer, residual, kernels_, gate, up, down);
            add_stage_time(stage_profile.ffn_ns, ffn_start);
        }
        std::vector<float> logits;
        if (return_logits) {
            const auto logits_start = std::chrono::steady_clock::now();
            logits = project_logits(residual);
            add_stage_time(stage_profile.logits_ns, logits_start);
        }
        const auto publish_start = std::chrono::steady_clock::now();
        publish(1);
        add_stage_time(stage_profile.publish_ns, publish_start);
        return logits;
    } catch (...) {
        discard_pending();
        throw;
    }
}

void Qwen35Decoder::validate_tokens(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty()) throw std::invalid_argument("prefill requires at least one token");
    if (tokens.size() > capacity_ - length_)
        throw std::out_of_range("prompt exceeds remaining decoder context");
    for (const auto token : tokens)
        if (token >= config_.vocabulary) throw std::out_of_range("token ID is outside the vocabulary");
}

std::vector<std::vector<float>> Qwen35Decoder::prefill_chunk(
    std::span<const std::uint32_t> tokens, const std::atomic_bool* cancel) {
    if (tokens.size() > max_chunk) throw std::invalid_argument("prefill chunk exceeds 64 tokens");
    validate_tokens(tokens);
    auto logits = evaluate_chunk(tokens, tokens.size(), cancel);
    return logits ? std::move(*logits) : std::vector<std::vector<float>>{};
}

std::optional<std::vector<std::vector<float>>> Qwen35Decoder::evaluate_chunk(
    std::span<const std::uint32_t> tokens, std::size_t logit_rows,
    const std::atomic_bool* cancel) {
    const auto cancelled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    std::vector<std::vector<float>> rows;
    rows.reserve(tokens.size());
    for (const auto token : tokens) {
        if (cancelled()) return {};
        const auto embedding_start = std::chrono::steady_clock::now();
        const auto embedding = read_qwen35_embedding(model_, directory_, token);
        rows.emplace_back(embedding.begin(), embedding.end());
        add_stage_time(stage_profile.embedding_ns, embedding_start);
    }
    try {
        for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
            const auto mixer_start = std::chrono::steady_clock::now();
            std::visit([&](auto& mixer) {
                using MixerType = typename std::decay_t<decltype(mixer)>::element_type;
                if constexpr (std::is_same_v<MixerType, Qwen35DeltaNet>)
                    mixer->stage_chunk(model_, directory_, rows, kernels_, cache_deltanet_alpha_beta_);
                else
                    mixer->stage_chunk(model_, directory_, rows, kernels_);
            }, layers_[layer]);
            if (config_.recurrent(layer))
                add_stage_time(stage_profile.deltanet_ns, mixer_start);
            else
                add_stage_time(stage_profile.attention_ns, mixer_start);
            auto* down_cache = cache_prefill_ffn_down_ ? &prefill_ffn_down_[layer] : nullptr;
            auto* gate_up_cache = cache_prefill_ffn_gate_up_ ? &prefill_ffn_gate_up_[layer] : nullptr;
            const auto ffn_start = std::chrono::steady_clock::now();
            if (!qwen35_ffn_chunk(model_, directory_, layer, rows, kernels_, cancel, down_cache, gate_up_cache)) {
                discard_pending();
                return {};
            }
            add_stage_time(stage_profile.ffn_ns, ffn_start);
        }
        // Only the requested suffix needs vocabulary scores. All prompt rows
        // still contribute to the tentative state of every layer.
        rows.erase(rows.begin(), rows.begin() + (rows.size() - logit_rows));
        for (auto& row : rows) {
            if (cancelled()) {
                discard_pending();
                return {};
            }
            const auto logits_start = std::chrono::steady_clock::now();
            row = project_logits(row);
            add_stage_time(stage_profile.logits_ns, logits_start);
        }
        if (cancelled()) {
            discard_pending();
            return {};
        }
        const auto publish_start = std::chrono::steady_clock::now();
        publish(tokens.size());
        add_stage_time(stage_profile.publish_ns, publish_start);
        return std::optional{std::move(rows)};
    } catch (...) {
        discard_pending();
        throw;
    }
}

std::vector<float> Qwen35Decoder::prefill(std::span<const std::uint32_t> tokens,
    std::size_t chunk_size, const std::atomic_bool* cancel) {
    if (!chunk_size || chunk_size > max_chunk)
        throw std::invalid_argument("prefill chunk size must be 1 through 64");
    validate_tokens(tokens);
    std::vector<float> logits;
    while (!tokens.empty()) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return {};
        const auto chunk = tokens.first(std::min(tokens.size(), chunk_size));
        const bool final_chunk = chunk.size() == tokens.size();
        if (chunk_size == 1) {
            logits = step(chunk.front(), final_chunk);
        } else {
            auto rows = evaluate_chunk(chunk, final_chunk ? 1 : 0, cancel);
            if (!rows) return {};
            if (final_chunk) logits = std::move(rows->back());
        }
        tokens = tokens.subspan(chunk.size());
    }
    return logits;
}

std::vector<float> Qwen35Decoder::evaluate_text(std::string_view utf8, std::size_t chunk_size) {
    const auto tokens = Qwen35Tokenizer(model_).encode(utf8);
    return prefill(tokens, chunk_size);
}

void Qwen35Decoder::reset() noexcept {
    discard_pending();
    for (auto& layer : layers_) {
        std::visit([](auto& mixer) { mixer->reset(); }, layer);
    }
    length_ = 0;
}

void Qwen35Decoder::set_workers(std::size_t workers, WorkerPlacement placement) {
    kernels_.workers = workers;
    kernels_.placement = placement;
    if (workers > 1 || placement != WorkerPlacement::os) {
        pool_ = std::make_unique<ThreadPool>(workers, placement);
        kernels_.pool = pool_.get();
    } else {
        pool_.reset();
        kernels_.pool = nullptr;
    }
}
} // namespace pocketforge



