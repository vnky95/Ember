#include "pocketforge/generation.hpp"

#include <stdexcept>

namespace pocketforge {

GreedyChoice choose_greedy_token(std::span<const float> logits, const Qwen35Tokenizer& tokenizer) {
    if (logits.empty()) throw std::invalid_argument("cannot choose from empty logits");
    std::uint32_t best = 0;
    for (std::uint32_t id = 1; id < logits.size(); ++id)
        if (logits[id] > logits[best]) best = id;
    return {best, tokenizer.is_end_token(best)};
}

} // namespace pocketforge
