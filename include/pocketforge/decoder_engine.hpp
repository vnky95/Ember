#pragma once

#include "pocketforge/qwen2_decoder.hpp"
#include "pocketforge/qwen35_decoder.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace pocketforge {

struct DecoderEngineOptions {
    bool cache_prefill_ffn_down = false;
    bool cache_deltanet_f32 = false;
    bool cache_deltanet_alpha_beta = true;
    bool cache_deltanet_quantized = false;
    Qwen35Decoder::GateUpCachePolicy gate_up_cache = false;
    std::filesystem::path repacked_path;
};

// Thin architecture-dispatch wrapper over Qwen35Decoder and Qwen2Decoder.
class DecoderEngine {
public:
    explicit DecoderEngine(std::unique_ptr<Qwen35Decoder> q35)
        : arch_("qwen35"), impl_(std::move(q35)) {}
    explicit DecoderEngine(std::unique_ptr<Qwen2Decoder> q2)
        : arch_("qwen2"), impl_(std::move(q2)) {}

    static std::unique_ptr<DecoderEngine> open(const std::filesystem::path& model,
                                               std::size_t capacity,
                                               MatvecKernels kernels,
                                               const DecoderEngineOptions& opts = {}) {
        const auto dir = read_gguf(model);
        const auto it = dir.strings.find("general.architecture");
        const std::string arch = (it == dir.strings.end()) ? std::string{} : it->second;
        if (arch == "qwen35") {
            return std::make_unique<DecoderEngine>(std::make_unique<Qwen35Decoder>(
                model, capacity, kernels, opts.cache_prefill_ffn_down,
                opts.cache_deltanet_f32, opts.cache_deltanet_alpha_beta,
                opts.gate_up_cache, opts.cache_deltanet_quantized, opts.repacked_path));
        }
        if (arch == "qwen2") {
            return std::make_unique<DecoderEngine>(std::make_unique<Qwen2Decoder>(
                model, capacity, kernels, opts.repacked_path));
        }
        throw std::runtime_error("unsupported GGUF architecture: " + (arch.empty() ? "<missing>" : arch));
    }

    const std::string& architecture() const noexcept { return arch_; }

    std::vector<float> step(std::uint32_t token_id) {
        return std::visit([&](auto& ptr) { return ptr->step(token_id); }, impl_);
    }

    std::vector<float> prefill(std::span<const std::uint32_t> tokens,
                               std::size_t chunk_size = 1,
                               const std::atomic_bool* cancel = nullptr) {
        return std::visit([&](auto& ptr) { return ptr->prefill(tokens, chunk_size, cancel); }, impl_);
    }

    std::size_t committed_length() const noexcept {
        return std::visit([](const auto& ptr) { return ptr->committed_length(); }, impl_);
    }

    std::size_t capacity() const noexcept {
        return std::visit([](const auto& ptr) { return ptr->capacity(); }, impl_);
    }

    const MatvecKernels& kernels() const noexcept {
        return std::visit([](const auto& ptr) -> const MatvecKernels& { return ptr->kernels(); }, impl_);
    }

    const ThreadPool* thread_pool() const noexcept {
        return std::visit([](const auto& ptr) { return ptr->thread_pool(); }, impl_);
    }

    void reset() noexcept {
        std::visit([](auto& ptr) { ptr->reset(); }, impl_);
    }

    void set_workers(std::size_t workers, WorkerPlacement placement) {
        std::visit([&](auto& ptr) { ptr->set_workers(workers, placement); }, impl_);
    }

    const Qwen35Decoder* as_qwen35() const noexcept {
        const auto* p = std::get_if<std::unique_ptr<Qwen35Decoder>>(&impl_);
        return p ? p->get() : nullptr;
    }

private:
    std::string arch_;
    std::variant<std::unique_ptr<Qwen35Decoder>, std::unique_ptr<Qwen2Decoder>> impl_;
};

} // namespace pocketforge
