#include "pocketforge/qwen35.hpp"

#include <initializer_list>
#include <optional>
#include <stdexcept>

namespace pocketforge {
namespace {
template<class T, class Key>
const T& required(const std::map<std::string, T>& values, const Key& key) {
    auto it = values.find(key);
    if (it == values.end()) throw std::runtime_error(std::string("missing or mistyped ") + key);
    return it->second;
}

void check(bool condition, const std::string& key) {
    if (!condition) throw std::runtime_error("unsupported Qwen3.5 layout at " + key);
}

bool is_kquant_matrix(Encoding enc) noexcept {
    return enc == Encoding::q4_k || enc == Encoding::q5_k || enc == Encoding::q6_k;
}
} // namespace

Qwen35Config Qwen35Config::from_directory(const Directory& m) {
    check(required(m.strings, "general.architecture") == "qwen35", "general.architecture");
    const auto expect = [&](const std::string& suffix, unsigned value) {
        const auto key = "qwen35." + suffix;
        check(required(m.integers, key) == value, key);
    };
    Qwen35Config cfg{};
    const auto layers_u64 = required(m.integers, "qwen35.block_count");
    const auto hidden_u64 = required(m.integers, "qwen35.embedding_length");
    const auto inter_u64 = required(m.integers, "qwen35.feed_forward_length");
    const auto interval_u64 = required(m.integers, "qwen35.full_attention_interval");
    check(layers_u64 > 0 && layers_u64 <= 128, "qwen35.block_count");
    check(hidden_u64 > 0 && hidden_u64 <= 32768 && (hidden_u64 % 256) == 0, "qwen35.embedding_length");
    check(inter_u64 > 0 && inter_u64 <= 65536 && (inter_u64 % 256) == 0, "qwen35.feed_forward_length");
    check(interval_u64 > 0 && interval_u64 <= layers_u64, "qwen35.full_attention_interval");
    cfg.layers = static_cast<unsigned>(layers_u64);
    cfg.hidden = static_cast<unsigned>(hidden_u64);
    cfg.intermediate = static_cast<unsigned>(inter_u64);
    cfg.interval = static_cast<unsigned>(interval_u64);

    expect("attention.head_count", 16);
    expect("attention.head_count_kv", 4);
    expect("attention.key_length", 256);
    expect("attention.value_length", 256);
    expect("rope.dimension_count", 64);
    expect("ssm.conv_kernel", 4);
    expect("ssm.state_size", 128);
    expect("ssm.group_count", 16);
    expect("ssm.time_step_rank", 32);
    expect("ssm.inner_size", 4096);
    cfg.context_length = required(m.integers, "qwen35.context_length");
    check(cfg.context_length > 0, "context_length");
    cfg.rope_freq_base = required(m.floats, "qwen35.rope.freq_base");
    check(cfg.rope_freq_base == 10000000.0f, "rope.freq_base");
    cfg.rms_epsilon = required(m.floats, "qwen35.attention.layer_norm_rms_epsilon");
    check(cfg.rms_epsilon == 1e-6f, "RMS epsilon");
    check(required(m.arrays, "qwen35.rope.dimension_sections").small_i32 ==
          std::vector<std::int32_t>{11, 11, 10, 0}, "RoPE sections");
    check(required(m.strings, "tokenizer.ggml.model") == "gpt2", "tokenizer model");
    check(required(m.strings, "tokenizer.ggml.pre") == "qwen35", "pre-tokenizer");
    const auto& tokens = required(m.arrays, "tokenizer.ggml.tokens");
    const auto& token_types = required(m.arrays, "tokenizer.ggml.token_type");
    const auto& merges = required(m.arrays, "tokenizer.ggml.merges");
    check(tokens.count > 0 && tokens.count <= 1048576 && tokens.element_type == 8, "token list");
    cfg.vocabulary = static_cast<unsigned>(tokens.count);
    check(token_types.count == cfg.vocabulary && token_types.element_type == 5, "token types");
    check(merges.count > 0 && merges.element_type == 8, "BPE merges");
    check(required(m.integers, "tokenizer.ggml.eos_token_id") < cfg.vocabulary, "EOS token");

    using enum Encoding;
    std::size_t seen = 0;
    const auto bind = [&](const std::string& name, std::initializer_list<std::uint64_t> dims,
                          Encoding type, std::optional<Encoding> alternate = std::nullopt) {
        const auto& t = required(m.tensors, name);
        check(t.shape == std::vector<std::uint64_t>(dims), name + " dimensions");
        check(t.encoding == type || t.encoding == alternate, name + " encoding");
        ++seen;
    };
    const auto bind_kquant = [&](const std::string& name, std::initializer_list<std::uint64_t> dims) {
        const auto& t = required(m.tensors, name);
        check(t.shape == std::vector<std::uint64_t>(dims), name + " dimensions");
        check(is_kquant_matrix(t.encoding), name + " encoding");
        ++seen;
    };
    bind_kquant("token_embd.weight", {cfg.hidden, cfg.vocabulary});
    if (m.tensors.contains("output.weight")) {
        bind_kquant("output.weight", {cfg.hidden, cfg.vocabulary});
        cfg.has_output_weight = true;
    }
    bind("output_norm.weight", {cfg.hidden}, f32);
    for (unsigned i = 0; i < cfg.layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        bind(p + "attn_norm.weight", {cfg.hidden}, f32);
        bind(p + "post_attention_norm.weight", {cfg.hidden}, f32);
        bind(p + "ffn_gate.weight", {cfg.hidden, cfg.intermediate}, q4_k);
        bind(p + "ffn_up.weight", {cfg.hidden, cfg.intermediate}, q4_k);
        bind(p + "ffn_down.weight", {cfg.intermediate, cfg.hidden}, q4_k, q6_k);
        if (cfg.recurrent(i)) {
            bind(p + "attn_qkv.weight", {cfg.hidden, 8192}, q5_k);
            bind(p + "attn_gate.weight", {cfg.hidden, 4096}, q4_k);
            bind(p + "ssm_a", {32}, f32);
            bind(p + "ssm_alpha.weight", {cfg.hidden, 32}, q4_k);
            bind(p + "ssm_beta.weight", {cfg.hidden, 32}, q4_k);
            bind(p + "ssm_conv1d.weight", {4, 8192}, f32);
            bind(p + "ssm_dt.bias", {32}, f32);
            bind(p + "ssm_norm.weight", {128}, f32);
            bind(p + "ssm_out.weight", {4096, cfg.hidden}, q4_k);
        } else {
            bind(p + "attn_q.weight", {cfg.hidden, 8192}, q4_k);
            bind(p + "attn_k.weight", {cfg.hidden, 1024}, q4_k);
            bind(p + "attn_v.weight", {cfg.hidden, 1024}, q4_k, q6_k);
            bind(p + "attn_output.weight", {4096, cfg.hidden}, q4_k);
            bind(p + "attn_q_norm.weight", {256}, f32);
            bind(p + "attn_k_norm.weight", {256}, f32);
        }
    }
    check(seen == m.tensors.size(), "unexpected extra tensors");
    return cfg;
}

void Qwen35Layout::validate(const Directory& m) {
    (void)Qwen35Config::from_directory(m);
}
} // namespace pocketforge
