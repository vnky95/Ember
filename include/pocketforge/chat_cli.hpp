#pragma once

#include "pocketforge/decoder_engine.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace pocketforge {

struct ChatCliConfig {
    std::filesystem::path model_path;
    std::filesystem::path repacked_path;
    std::filesystem::path sessions_dir; // Empty selects the platform default.
    std::size_t capacity = 2048;
    std::size_t max_new_tokens = 512;
    std::size_t chunk_size = 1;
    std::optional<std::size_t> initial_session_id;
    MatvecKernels kernels{};
    bool cache_prefill_ffn_down = false;
    bool cache_deltanet_f32 = false;
    bool cache_deltanet_alpha_beta = true;
    bool cache_deltanet_quantized = false;
    bool gate_up_cache_forced = false;
    bool gate_up_cache_auto = false;
    std::optional<std::uint64_t> available_cache_bytes;
    bool raw_mode = false;
    bool show_thinking = false;
    bool show_timing = true;
    bool trace_tokens = false;
};

// Runs the interactive terminal session UI with persistent chat management and /compact.
void run_chat_cli(const ChatCliConfig& config, std::atomic_bool& cancel_requested);

} // namespace pocketforge
