#pragma once
#include "pocketforge/gguf.hpp"

namespace pocketforge {

// The Qwen3.5 4B text layout with separate recurrent gate and QKV projections.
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
