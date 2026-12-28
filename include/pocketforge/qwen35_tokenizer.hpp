#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pocketforge {
class Qwen35Tokenizer {
public:
    explicit Qwen35Tokenizer(const std::filesystem::path& model);

    // Raw text path. No template, automatic BOS/EOS, or interpretation of control markers.
    std::vector<std::uint32_t> encode(std::string_view utf8) const;
    // Returns the original bytes for ordinary tokens. Render control or unused IDs only by request.
    std::string decode(std::span<const std::uint32_t> tokens, bool render_special = false) const;
    bool is_end_token(std::uint32_t token_id) const noexcept;
    std::optional<std::uint32_t> find_token(std::string_view piece) const noexcept;

private:
    struct Merge {
        std::uint32_t rank;
        std::uint32_t result;
    };
    std::vector<std::string> pieces_;
    std::vector<bool> special_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<std::uint32_t> bytes_;
    std::vector<std::uint32_t> user_defined_;
    std::vector<std::uint32_t> end_tokens_;
};
} // namespace pocketforge
