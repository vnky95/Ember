#include "pocketforge/qwen35_tokenizer.hpp"

#include "pocketforge/gguf.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace pocketforge {
namespace {
constexpr std::uint32_t missing = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t input_limit = 1U << 20;
constexpr unsigned number = 2, letter = 4, mark = 16;
constexpr std::pair<std::uint32_t, unsigned> categories[] = {
#include "qwen35_unicode_ranges.inc"
};

struct Rune {
    std::uint32_t cp;
    std::size_t offset;
    unsigned category;
};

std::vector<Rune> utf8_runes(std::string_view text) {
    std::vector<Rune> runes;
    for (std::size_t offset = 0; offset < text.size();) {
        const auto begin = offset;
        const auto lead = static_cast<unsigned char>(text[offset++]);
        unsigned trailing = 0;
        std::uint32_t cp = lead;
        if (lead >= 0xc2 && lead <= 0xdf) { trailing = 1; cp &= 0x1f; }
        else if (lead >= 0xe0 && lead <= 0xef) { trailing = 2; cp &= 0x0f; }
        else if (lead >= 0xf0 && lead <= 0xf4) { trailing = 3; cp &= 0x07; }
        else if (lead >= 0x80) throw std::invalid_argument("invalid UTF-8 leading byte");
        if (trailing > text.size() - offset) throw std::invalid_argument("truncated UTF-8");
        for (unsigned i = 0; i < trailing; ++i) {
            const auto byte = static_cast<unsigned char>(text[offset++]);
            if ((byte & 0xc0) != 0x80) throw std::invalid_argument("invalid UTF-8 continuation byte");
            cp = (cp << 6) | (byte & 0x3f);
        }
        constexpr std::array minimum{0U, 0x80U, 0x800U, 0x10000U};
        if (cp < minimum[trailing] || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
            throw std::invalid_argument("invalid UTF-8 code point");
        const auto range = std::upper_bound(std::begin(categories), std::end(categories), cp,
            [](auto value, const auto& entry) { return value < entry.first; });
        runes.push_back({cp, begin, std::prev(range)->second});
    }
    return runes;
}

bool space(std::uint32_t c) {
    return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f ||
           c == 0x205f || c == 0x3000;
}

bool newline(std::uint32_t c) { return c == '\r' || c == '\n'; }

std::uint32_t lower_ascii(std::uint32_t c) {
    return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
}

std::size_t end_of_piece(std::span<const Rune> text, std::size_t p) {
    const auto n = text.size();
    const auto cp = text[p].cp;
    const auto type = text[p].category;
    if (cp == '\'' && p + 1 < n) {
        const auto a = lower_ascii(text[p + 1].cp);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return p + 2;
        if (p + 2 < n) {
            const auto b = lower_ascii(text[p + 2].cp);
            if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l')) return p + 3;
        }
    }
    const auto word = [&](std::size_t i) { return i < n && (text[i].category & (letter | mark)); };
    if (!newline(cp) && !(type & number) && (word(p) || word(p + 1))) {
        auto end = p + 1;
        while (word(end)) ++end;
        return end;
    }
    if (type & number) return p + 1;
    const auto symbol = [&](std::size_t i) {
        return i < n && !space(text[i].cp) && !(text[i].category & (letter | mark | number));
    };
    auto end = p + (cp == ' ');
    if (symbol(end)) {
        while (symbol(end)) ++end;
        while (end < n && newline(text[end].cp)) ++end;
        return end;
    }
    end = p;
    std::size_t last_newline = p;
    while (end < n && space(text[end].cp)) {
        if (newline(text[end].cp)) last_newline = end + 1;
        ++end;
    }
    if (last_newline > p) return last_newline;
    if (end > p + 1 && end < n) return end - 1;
    return std::max(end, p + 1);
}

std::array<int, 324> inverse_byte_alphabet() {
    std::array<int, 324> result;
    result.fill(-1);
    unsigned extra = 256;
    for (unsigned b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        result[direct ? b : extra++] = static_cast<int>(b);
    }
    return result;
}

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
    return (std::uint64_t{left} << 32) | right;
}
} // namespace

Qwen35Tokenizer::Qwen35Tokenizer(const std::filesystem::path& model) {
    GgufVocabulary vocabulary;
    const auto directory = read_gguf(model, vocabulary);
    const auto kind = directory.strings.find("tokenizer.ggml.model");
    const auto pre = directory.strings.find("tokenizer.ggml.pre");
    if (kind == directory.strings.end() || kind->second != "gpt2" ||
        pre == directory.strings.end() || (pre->second != "qwen35" && pre->second != "qwen2"))
        throw std::invalid_argument("expected Qwen byte-level BPE metadata");
    if (vocabulary.tokens.empty() || vocabulary.types.size() != vocabulary.tokens.size() ||
        vocabulary.merges.empty())
        throw std::invalid_argument("incomplete Qwen3.5 vocabulary");
    const auto eos = directory.integers.find("tokenizer.ggml.eos_token_id");
    if (eos == directory.integers.end() || eos->second >= vocabulary.tokens.size())
        throw std::invalid_argument("missing or invalid Qwen3.5 EOS token ID");
    end_tokens_.push_back(eos->second);
    if (const auto eog = directory.arrays.find("tokenizer.ggml.eog_token_ids");
        eog != directory.arrays.end()) {
        if (eog->second.element_type != 5 || eog->second.small_i32.empty())
            throw std::invalid_argument("invalid Qwen3.5 end-of-generation token IDs");
        for (const auto id : eog->second.small_i32) {
            if (id < 0 || static_cast<std::size_t>(id) >= vocabulary.tokens.size())
                throw std::invalid_argument("Qwen3.5 end-of-generation token ID is out of range");
            end_tokens_.push_back(static_cast<std::uint32_t>(id));
        }
    }
    std::ranges::sort(end_tokens_);
    end_tokens_.erase(std::unique(end_tokens_.begin(), end_tokens_.end()), end_tokens_.end());

    const auto alphabet = inverse_byte_alphabet();
    std::unordered_map<std::string_view, std::uint32_t> ids;
    ids.reserve(vocabulary.tokens.size());
    pieces_.resize(vocabulary.tokens.size());
    special_.resize(vocabulary.tokens.size());
    bytes_.assign(256, missing);
    for (std::uint32_t id = 0; id < vocabulary.tokens.size(); ++id) {
        const auto& token = vocabulary.tokens[id];
        const auto type = vocabulary.types[id];
        if (type < 1 || type > 5 || token.empty())
            throw std::invalid_argument("unsupported Qwen3.5 token entry");
        if (type != 1) {
            pieces_[id] = token;
            special_[id] = type != 4;
            if (type == 3 || type == 4) {
                utf8_runes(token);
                user_defined_.push_back(id);
            }
            continue;
        }
        if (!ids.emplace(token, id).second) throw std::invalid_argument("duplicate ordinary token");
        auto& piece = pieces_[id];
        for (const auto rune : utf8_runes(token)) {
            if (rune.cp >= alphabet.size() || alphabet[rune.cp] < 0)
                throw std::invalid_argument("token is outside the Qwen3.5 byte alphabet");
            piece.push_back(static_cast<char>(alphabet[rune.cp]));
        }
        if (piece.size() == 1) bytes_[static_cast<unsigned char>(piece[0])] = id;
    }
    if (std::ranges::find(bytes_, missing) != bytes_.end())
        throw std::invalid_argument("Qwen3.5 vocabulary lacks single-byte coverage");

    merges_.reserve(vocabulary.merges.size());
    for (std::uint32_t rank = 0; rank < vocabulary.merges.size(); ++rank) {
        const std::string_view merge = vocabulary.merges[rank];
        const auto separator = merge.find(' ');
        if (separator == std::string_view::npos || separator == 0 || separator + 1 == merge.size() ||
            merge.find(' ', separator + 1) != std::string_view::npos)
            throw std::invalid_argument("invalid Qwen3.5 BPE merge");
        const auto left = ids.find(merge.substr(0, separator));
        const auto right = ids.find(merge.substr(separator + 1));
        const auto result = ids.find(std::string(merge.substr(0, separator)) + std::string(merge.substr(separator + 1)));
        if (left == ids.end() || right == ids.end() || result == ids.end())
            throw std::invalid_argument("BPE merge references an unknown ordinary token");
        merges_.try_emplace(pair_key(left->second, right->second), Merge{rank, result->second});
    }
    std::stable_sort(user_defined_.begin(), user_defined_.end(), [&](auto a, auto b) {
        return pieces_[a].size() > pieces_[b].size();
    });
}

std::vector<std::uint32_t> Qwen35Tokenizer::encode(std::string_view text) const {
    if (text.size() > input_limit) throw std::invalid_argument("tokenizer input exceeds 1 MiB");
    const auto runes = utf8_runes(text);
    std::vector<std::uint32_t> output;
    const auto encode_piece = [&](std::string_view piece) {
        struct Node { std::uint32_t token, previous, next; };
        struct Candidate {
            std::uint32_t rank, left, right, left_token, right_token, result;
            bool operator<(const Candidate& other) const {
                return rank > other.rank || (rank == other.rank && left > other.left);
            }
        };
        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        for (std::uint32_t i = 0; i < piece.size(); ++i)
            nodes.push_back({bytes_[static_cast<unsigned char>(piece[i])],
                i == 0 ? missing : i - 1, i + 1 < piece.size() ? i + 1 : missing});
        std::priority_queue<Candidate> queue;
        const auto offer = [&](std::uint32_t left, std::uint32_t right) {
            if (left == missing || right == missing) return;
            const auto a = nodes[left].token, b = nodes[right].token;
            const auto merge = merges_.find(pair_key(a, b));
            if (merge != merges_.end())
                queue.push({merge->second.rank, left, right, a, b, merge->second.result});
        };
        for (std::uint32_t i = 1; i < nodes.size(); ++i) offer(i - 1, i);
        while (!queue.empty()) {
            const auto candidate = queue.top();
            queue.pop();
            auto& left = nodes[candidate.left];
            auto& right = nodes[candidate.right];
            if (left.next != candidate.right || left.token != candidate.left_token ||
                right.token != candidate.right_token) continue;
            left.token = candidate.result;
            left.next = right.next;
            right.token = missing;
            if (left.next != missing) nodes[left.next].previous = candidate.left;
            offer(left.previous, candidate.left);
            offer(candidate.left, left.next);
        }
        for (std::uint32_t i = 0; i != missing; i = nodes[i].next)
            output.push_back(nodes[i].token);
    };

    struct Fragment { std::size_t start, end; std::uint32_t token; };
    std::vector<Fragment> fragments{{0, text.size(), missing}};
    for (const auto id : user_defined_) {
        std::vector<Fragment> split;
        for (const auto& fragment : fragments) {
            if (fragment.token != missing) {
                split.push_back(fragment);
                continue;
            }
            auto start = fragment.start;
            const auto& marker = pieces_[id];
            const auto find_marker = [&](std::size_t from) {
                const auto found = text.substr(from, fragment.end - from).find(marker);
                return found == std::string_view::npos ? found : from + found;
            };
            for (auto at = find_marker(start); at != std::string_view::npos; at = find_marker(start)) {
                if (at > start) split.push_back({start, at, missing});
                split.push_back({at, at + marker.size(), id});
                start = at + marker.size();
            }
            if (start < fragment.end) split.push_back({start, fragment.end, missing});
        }
        fragments = std::move(split);
    }
    std::size_t index = 0;
    for (const auto& fragment : fragments) {
        if (fragment.token != missing) {
            output.push_back(fragment.token);
            while (index < runes.size() && runes[index].offset < fragment.end) ++index;
            continue;
        }
        auto end = index;
        while (end < runes.size() && runes[end].offset < fragment.end) ++end;
        const auto section = std::span<const Rune>(runes).subspan(index, end - index);
        for (std::size_t p = 0; p < section.size();) {
            const auto next = end_of_piece(section, p);
            const auto stop = next == section.size() ? fragment.end : section[next].offset;
            encode_piece(text.substr(section[p].offset, stop - section[p].offset));
            p = next;
        }
        index = end;
    }
    return output;
}

std::string Qwen35Tokenizer::decode(std::span<const std::uint32_t> tokens, bool render_special) const {
    std::string text;
    for (const auto id : tokens) {
        if (id >= pieces_.size()) throw std::out_of_range("token ID is outside the tokenizer vocabulary");
        if (!special_[id] || render_special) text += pieces_[id];
    }
    return text;
}

bool Qwen35Tokenizer::is_end_token(std::uint32_t token_id) const noexcept {
    return std::binary_search(end_tokens_.begin(), end_tokens_.end(), token_id);
}

std::optional<std::uint32_t> Qwen35Tokenizer::find_token(std::string_view piece) const noexcept {
    for (std::uint32_t id = 0; id < pieces_.size(); ++id) {
        if (pieces_[id] == piece) return id;
    }
    return std::nullopt;
}
} // namespace pocketforge
