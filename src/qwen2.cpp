#include "pocketforge/qwen2.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace pocketforge {
namespace {

template<class T, class Key>
const T& required(const std::map<std::string, T>& values, const Key& key) {
    auto it = values.find(key);
    if (it == values.end()) throw std::runtime_error(std::string("missing or mistyped ") + key);
    return it->second;
}

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("unsupported Qwen2 layout at " + what);
}

bool is_supported_matrix_encoding(Encoding enc) noexcept {
    return enc == Encoding::q4_k || enc == Encoding::q5_k || enc == Encoding::q6_k ||
           enc == Encoding::q5_0 || enc == Encoding::q5_1 || enc == Encoding::q8_0;
}

} // namespace

Qwen2Config Qwen2Layout::parse_and_validate(const Directory& m) {
    check(required(m.strings, "general.architecture") == "qwen2", "general.architecture");

    Qwen2Config cfg{};
    cfg.layers = required(m.integers, "qwen2.block_count");
    cfg.hidden = required(m.integers, "qwen2.embedding_length");
    cfg.intermediate = required(m.integers, "qwen2.feed_forward_length");
    cfg.context_length = required(m.integers, "qwen2.context_length");
    cfg.n_head = required(m.integers, "qwen2.attention.head_count");
    cfg.n_head_kv = required(m.integers, "qwen2.attention.head_count_kv");

    check(cfg.layers > 0 && cfg.layers <= 256, "qwen2.block_count");
    check(cfg.hidden > 0 && cfg.intermediate > 0 && cfg.context_length > 0, "dimensions");
    check(cfg.n_head > 0 && cfg.n_head_kv > 0 && (cfg.n_head % cfg.n_head_kv) == 0, "attention heads");

    if (const auto it = m.integers.find("qwen2.attention.key_length"); it != m.integers.end()) {
        cfg.head_dim = it->second;
    } else {
        check((cfg.hidden % cfg.n_head) == 0, "hidden % n_head");
        cfg.head_dim = cfg.hidden / cfg.n_head;
    }
    if (const auto it = m.integers.find("qwen2.attention.value_length"); it != m.integers.end()) {
        check(it->second == cfg.head_dim, "qwen2.attention.value_length");
    }
    check(cfg.head_dim > 0 && (cfg.head_dim % 2) == 0 && (cfg.head_dim % 8) == 0, "head_dim");

    if (const auto it = m.floats.find("qwen2.rope.freq_base"); it != m.floats.end()) {
        check(it->second > 0.0f, "qwen2.rope.freq_base");
        cfg.rope_freq_base = it->second;
    }
    if (const auto it = m.floats.find("qwen2.attention.layer_norm_rms_epsilon"); it != m.floats.end()) {
        check(it->second > 0.0f, "qwen2.attention.layer_norm_rms_epsilon");
        cfg.rms_eps = it->second;
    }

    check(required(m.strings, "tokenizer.ggml.model") == "gpt2", "tokenizer model");
    const auto& pre = required(m.strings, "tokenizer.ggml.pre");
    check(pre == "qwen2" || pre == "qwen35", "tokenizer pre");

    const auto& tokens = required(m.arrays, "tokenizer.ggml.tokens");
    const auto& token_types = required(m.arrays, "tokenizer.ggml.token_type");
    const auto& merges = required(m.arrays, "tokenizer.ggml.merges");
    check(tokens.count > 0 && tokens.count <= 1'000'000 && tokens.element_type == 8, "token list");
    check(token_types.count == tokens.count && token_types.element_type == 5, "token types");
    check(merges.count > 0 && merges.element_type == 8, "BPE merges");
    cfg.vocabulary = static_cast<std::uint32_t>(tokens.count);
    check(required(m.integers, "tokenizer.ggml.eos_token_id") < cfg.vocabulary, "EOS token");

    const std::uint64_t q_dim = static_cast<std::uint64_t>(cfg.n_head) * cfg.head_dim;
    const std::uint64_t kv_dim = static_cast<std::uint64_t>(cfg.n_head_kv) * cfg.head_dim;

    std::size_t seen = 0;
    const auto bind_f32 = [&](const std::string& name, std::initializer_list<std::uint64_t> dims) {
        const auto& t = required(m.tensors, name);
        check(t.shape == std::vector<std::uint64_t>(dims), name + " dimensions");
        check(t.encoding == Encoding::f32, name + " encoding");
        ++seen;
    };
    const auto bind_f32_opt = [&](const std::string& name, std::initializer_list<std::uint64_t> dims) {
        const auto it = m.tensors.find(name);
        if (it == m.tensors.end()) return;
        check(it->second.shape == std::vector<std::uint64_t>(dims), name + " dimensions");
        check(it->second.encoding == Encoding::f32, name + " encoding");
        ++seen;
    };
    const auto bind_mat = [&](const std::string& name, std::uint64_t in_dim, std::uint64_t out_dim) {
        const auto& t = required(m.tensors, name);
        check(t.shape == std::vector<std::uint64_t>{in_dim, out_dim}, name + " dimensions");
        check(is_supported_matrix_encoding(t.encoding), name + " encoding");
        ++seen;
    };

    bind_mat("token_embd.weight", cfg.hidden, cfg.vocabulary);
    bind_f32("output_norm.weight", {cfg.hidden});
    if (m.tensors.find("output.weight") != m.tensors.end()) {
        bind_mat("output.weight", cfg.hidden, cfg.vocabulary);
        cfg.tied_embeddings = false;
    } else {
        cfg.tied_embeddings = true;
    }

    for (std::uint32_t i = 0; i < cfg.layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        bind_f32(p + "attn_norm.weight", {cfg.hidden});
        bind_mat(p + "attn_q.weight", cfg.hidden, q_dim);
        bind_f32_opt(p + "attn_q.bias", {q_dim});
        bind_mat(p + "attn_k.weight", cfg.hidden, kv_dim);
        bind_f32_opt(p + "attn_k.bias", {kv_dim});
        bind_mat(p + "attn_v.weight", cfg.hidden, kv_dim);
        bind_f32_opt(p + "attn_v.bias", {kv_dim});
        bind_mat(p + "attn_output.weight", q_dim, cfg.hidden);
        bind_f32_opt(p + "attn_output.bias", {cfg.hidden});

        bind_f32(p + "ffn_norm.weight", {cfg.hidden});
        bind_mat(p + "ffn_gate.weight", cfg.hidden, cfg.intermediate);
        bind_mat(p + "ffn_up.weight", cfg.hidden, cfg.intermediate);
        bind_mat(p + "ffn_down.weight", cfg.intermediate, cfg.hidden);
    }
    check(seen == m.tensors.size(), "unexpected extra tensors");
    return cfg;
}

} // namespace pocketforge
