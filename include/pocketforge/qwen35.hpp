#pragma once
#include "pocketforge/gguf.hpp"

#include <cstdint>

namespace pocketforge {

struct Qwen35Config {
    unsigned layers = 32;
    unsigned hidden = 2560;
    unsigned intermediate = 9216;
    unsigned vocabulary = 248320;
    unsigned interval = 4;
    std::uint64_t context_length = 0;
    float rope_freq_base = 10000000.0f;
    float rms_epsilon = 1e-6f;
    bool has_output_weight = false;

    bool recurrent(unsigned layer) const noexcept { return (layer + 1) % interval != 0; }

    static Qwen35Config from_directory(const Directory& model);
};

// The Qwen3.5 4B text layout constants retained for 4B-specific test fixtures.
// Runtime validation accepts any supported Qwen3.5 text size (e.g. 4B, 9B).
struct Qwen35Layout {
    static constexpr unsigned layers = 32;
    static constexpr unsigned hidden = 2560;
    static constexpr unsigned intermediate = 9216;
    static constexpr unsigned vocabulary = 248320;
    static constexpr unsigned interval = 4;
    static constexpr bool recurrent(unsigned layer) { return (layer + 1) % interval != 0; }

    // Throws on a mismatched header, tensor role or shape. Does not enable inference.
    static void validate(const Directory& model);
};

} // namespace pocketforge
