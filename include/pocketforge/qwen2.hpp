#pragma once

#include "pocketforge/gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace pocketforge {

struct Qwen2Config {
    std::uint32_t layers = 0;
    std::uint32_t hidden = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t context_length = 0;
    std::uint32_t n_head = 0;
    std::uint32_t n_head_kv = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t vocabulary = 0;
    float rope_freq_base = 10000.0f;
    float rms_eps = 1e-6f;
    bool tied_embeddings = false;
};

struct Qwen2Layout {
    // Validates `general.architecture == "qwen2"` metadata, tokenizer, and tensor shapes/encodings.
    static Qwen2Config parse_and_validate(const Directory& model);
};

} // namespace pocketforge
