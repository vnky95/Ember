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
    if (!condition) throw std::runtime_error("unsupported Qwen3.5 4B layout at " + key);
}
} // namespace

void Qwen35Layout::validate(const Directory& m) {
    check(required(m.strings, "general.architecture") == "qwen35", "general.architecture");
    const auto expect = [&](const std::string& suffix, unsigned value) {
        const auto key = "qwen35." + suffix;
        check(required(m.integers, key) == value, key);
    };
    expect("block_count", layers);
    expect("embedding_length", hidden);
    expect("feed_forward_length", intermediate);
    expect("full_attention_interval", interval);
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
    check(required(m.integers, "qwen35.context_length") > 0, "context_length");
    check(required(m.floats, "qwen35.rope.freq_base") == 10000000.0f, "rope.freq_base");
    check(required(m.floats, "qwen35.attention.layer_norm_rms_epsilon") == 1e-6f, "RMS epsilon");
    check(required(m.arrays, "qwen35.rope.dimension_sections").small_i32 ==
          std::vector<std::int32_t>{11, 11, 10, 0}, "RoPE sections");
    check(required(m.strings, "tokenizer.ggml.model") == "gpt2", "tokenizer model");
    check(required(m.strings, "tokenizer.ggml.pre") == "qwen35", "pre-tokenizer");
    const auto& tokens = required(m.arrays, "tokenizer.ggml.tokens");
    const auto& token_types = required(m.arrays, "tokenizer.ggml.token_type");
    const auto& merges = required(m.arrays, "tokenizer.ggml.merges");
    check(tokens.count == vocabulary && tokens.element_type == 8, "token list");
    check(token_types.count == vocabulary && token_types.element_type == 5, "token types");
    check(merges.count > 0 && merges.element_type == 8, "BPE merges");
    check(required(m.integers, "tokenizer.ggml.eos_token_id") < vocabulary, "EOS token");

    using enum Encoding;
    std::size_t seen = 0;
    const auto bind = [&](const std::string& name, std::initializer_list<std::uint64_t> dims,
                          Encoding type, std::optional<Encoding> alternate = std::nullopt) {
        const auto& t = required(m.tensors, name);
        check(t.shape == std::vector<std::uint64_t>(dims), name + " dimensions");
        check(t.encoding == type || t.encoding == alternate, name + " encoding");
        ++seen;
    };
    bind("token_embd.weight", {hidden, vocabulary}, q6_k);
    bind("output_norm.weight", {hidden}, f32);
    for (unsigned i = 0; i < layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        bind(p + "attn_norm.weight", {hidden}, f32);
        bind(p + "post_attention_norm.weight", {hidden}, f32);
        bind(p + "ffn_gate.weight", {hidden, intermediate}, q4_k);
        bind(p + "ffn_up.weight", {hidden, intermediate}, q4_k);
        bind(p + "ffn_down.weight", {intermediate, hidden}, q4_k, q6_k);
        if (recurrent(i)) {
            bind(p + "attn_qkv.weight", {hidden, 8192}, q5_k);
            bind(p + "attn_gate.weight", {hidden, 4096}, q4_k);
            bind(p + "ssm_a", {32}, f32);
            bind(p + "ssm_alpha.weight", {hidden, 32}, q4_k);
            bind(p + "ssm_beta.weight", {hidden, 32}, q4_k);
            bind(p + "ssm_conv1d.weight", {4, 8192}, f32);
            bind(p + "ssm_dt.bias", {32}, f32);
            bind(p + "ssm_norm.weight", {128}, f32);
            bind(p + "ssm_out.weight", {4096, hidden}, q4_k);
        } else {
            bind(p + "attn_q.weight", {hidden, 8192}, q4_k);
            bind(p + "attn_k.weight", {hidden, 1024}, q4_k);
            bind(p + "attn_v.weight", {hidden, 1024}, q4_k, q6_k);
            bind(p + "attn_output.weight", {4096, hidden}, q4_k);
            bind(p + "attn_q_norm.weight", {256}, f32);
            bind(p + "attn_k_norm.weight", {256}, f32);
        }
    }
    check(seen == m.tensors.size(), "unexpected extra tensors");
}
} // namespace pocketforge
