#pragma once

#include "pocketforge/qwen35_tokenizer.hpp"

#include <cstdint>
#include <span>

namespace pocketforge {

struct GreedyChoice {
    std::uint32_t token_id;
    bool ends_generation;
};

// Selects the highest logit, preferring the lowest ID on ties, and marks EOS/EOG IDs.
GreedyChoice choose_greedy_token(std::span<const float> logits, const Qwen35Tokenizer& tokenizer);

} // namespace pocketforge
