// Build with scripts/build.ps1 -PrefillCheck. Keep fault injection out of the engine.
#include "pocketforge/qwen35_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
std::atomic_bool cancel{false};
unsigned fail_at_head = 0;
unsigned cancel_at_ffn_row = 0;

void observe_ffn_down(std::size_t input_size, std::size_t output_size, unsigned rows) {
    using pocketforge::Qwen35Layout;
    if (input_size != Qwen35Layout::intermediate || output_size != Qwen35Layout::hidden ||
        !cancel_at_ffn_row) return;
    cancel_at_ffn_row -= std::min(cancel_at_ffn_row, rows);
    if (!cancel_at_ffn_row) cancel = true;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Exception, class Operation>
void reject(Operation op) {
    try { op(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}
}

namespace pocketforge {
struct Qwen35PrefillCheck {
    template<class Visit>
    static void visit_committed_state(const Qwen35Decoder& decoder, Visit visit) {
        for (const auto& layer : decoder.layers_) {
            if (const auto* mixer = std::get_if<std::unique_ptr<Qwen35DeltaNet>>(&layer)) {
                require((*mixer)->committed_length() == decoder.committed_length(),
                        "DeltaNet cursor differs from decoder cursor");
                require((*mixer)->pending_history().empty() && (*mixer)->pending_matrix().empty(),
                        "DeltaNet still has pending state");
                visit((*mixer)->history(), false);
                visit((*mixer)->matrix(), false);
            } else {
                const auto& attention = *std::get<std::unique_ptr<Qwen35Attention>>(layer);
                require(attention.committed_length() == decoder.committed_length() && !attention.pending_,
                        "attention cursor or pending state differs from decoder");
                const auto committed = attention.committed_length() * Qwen35Attention::row_width;
                visit(std::span<const float>(attention.keys_).first(committed), true);
                visit(std::span<const float>(attention.values_).first(committed), true);
            }
        }
    }
};

void real_matvec(const std::filesystem::path&, const Directory&, const std::string&,
                 std::span<const float>, std::span<float>, MatvecKernels);
void real_matvec(const QuantizedMatrix&, std::span<const float>, std::span<float>, MatvecKernels);
void real_matvec_pair(const QuantizedMatrix&, const std::array<std::span<const float>, 2>&,
                      const std::array<std::span<float>, 2>&, MatvecKernels);

void quantized_matvec_pair(const QuantizedMatrix& weights,
    const std::array<std::span<const float>, 2>& inputs,
    const std::array<std::span<float>, 2>& outputs, MatvecKernels kernels) {
    real_matvec_pair(weights, inputs, outputs, kernels);
    observe_ffn_down(inputs[0].size(), outputs[0].size(), 2);
}

void quantized_matvec(const QuantizedMatrix& weights, std::span<const float> input,
                      std::span<float> output, MatvecKernels kernels) {
    real_matvec(weights, input, output, kernels);
    observe_ffn_down(input.size(), output.size(), 1);
    if (output.size() == Qwen35Layout::vocabulary && fail_at_head && --fail_at_head == 0)
        output.back() = std::numeric_limits<float>::quiet_NaN();
}

void quantized_matvec(const std::filesystem::path& path, const Directory& directory,
    const std::string& tensor, std::span<const float> input, std::span<float> output, MatvecKernels kernels) {
    real_matvec(path, directory, tensor, input, output, kernels);
}
}

int main(int argc, char** argv) try {
    using namespace pocketforge;
    if (argc != 2) return 2;
    constexpr std::array<std::uint32_t, 6> ids{9419, 11, 1814, 0, 9707, 1917};
    const std::span<const std::uint32_t> tokens(ids);
    const auto directory = read_gguf(argv[1]);
    std::uint64_t reused_bytes = 0, ffn_down_bytes = 0, ffn_gate_up_bytes = 0;
    std::size_t reused_matrices = 0, deltanet_matrix_count = 0;
    std::uint64_t deltanet_f32_bytes = 0, deltanet_quantized_bytes = 0;
    constexpr std::uint64_t state_bytes = 24 * 2 * (24576 + 524288) * sizeof(float) +
        8 * 2 * (ids.size() + 1) * 1024 * sizeof(float);
    constexpr std::array ffn_matrices{"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
    constexpr std::array deltanet_matrices{"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                                           "ssm_alpha.weight", "ssm_beta.weight"};
    constexpr std::array attention_matrices{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"};
    for (std::uint32_t layer = 0; layer < Qwen35Layout::layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        for (const auto* name : ffn_matrices)
            reused_bytes += directory.tensors.at(prefix + name).bytes;
        ffn_down_bytes += directory.tensors.at(prefix + "ffn_down.weight").bytes;
        ffn_gate_up_bytes += directory.tensors.at(prefix + "ffn_gate.weight").bytes +
                             directory.tensors.at(prefix + "ffn_up.weight").bytes;
        reused_matrices += ffn_matrices.size();
        if (Qwen35Layout::recurrent(layer)) {
            for (const auto* name : {"attn_norm.weight", "ssm_dt.bias", "ssm_a",
                                     "ssm_conv1d.weight", "ssm_norm.weight"})
                deltanet_f32_bytes += directory.tensors.at(prefix + name).bytes;
            for (const auto* name : deltanet_matrices) {
                const auto bytes = directory.tensors.at(prefix + name).bytes;
                reused_bytes += bytes;
                deltanet_quantized_bytes += bytes;
            }
            reused_matrices += deltanet_matrices.size();
            deltanet_matrix_count += deltanet_matrices.size();
        } else {
            for (const auto* name : attention_matrices)
                reused_bytes += directory.tensors.at(prefix + name).bytes;
            reused_matrices += attention_matrices.size();
        }
    }
    std::vector<std::vector<float>> reference;
    std::vector<MatvecProfile> reference_profiles;
    std::vector<std::vector<std::vector<float>>> reference_states;
    {
        Qwen35Decoder decoder(argv[1], ids.size());
        for (auto id : ids) {
            start_matvec_profile();
            reference.push_back(decoder.step(id));
            reference_profiles.push_back(stop_matvec_profile());
            auto& state = reference_states.emplace_back();
            Qwen35PrefillCheck::visit_committed_state(decoder, [&](std::span<const float> values, bool) {
                state.emplace_back(values.begin(), values.end());
            });
        }
    }
    std::size_t checked = 0;
    std::size_t state_values_checked = 0;
    std::size_t kv_values_checked = 0;
    const auto match_state = [&](const Qwen35Decoder& decoder) {
        const auto& expected = reference_states.at(decoder.committed_length() - 1);
        std::size_t index = 0;
        Qwen35PrefillCheck::visit_committed_state(decoder, [&](std::span<const float> values, bool is_kv) {
            const auto& reference_values = expected.at(index++);
            require(values.size() == reference_values.size() &&
                    std::memcmp(values.data(), reference_values.data(), values.size_bytes()) == 0,
                    is_kv ? "committed attention KV differs from scalar" : "DeltaNet committed state differs from scalar");
            (is_kv ? kv_values_checked : state_values_checked) += values.size();
        });
        require(index == expected.size(), "wrong number of committed state buffers");
    };
    const auto match = [&](std::size_t pos, const std::vector<float>& actual) {
        const auto& expected = reference.at(pos);
        if (actual.size() != Qwen35Layout::vocabulary || actual.size() != expected.size() ||
            std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) != 0)
            throw std::runtime_error("logit mismatch at position " + std::to_string(pos));
        checked += actual.size();
    };
    std::cout << "Scalar reference ready" << std::endl;
    MatvecKernels kernels;
    if (matvec_avx2_available()) {
        kernels.q4 = kernels.q5 = kernels.q6 = MatvecKernel::avx2;
        kernels.pair_prefill_ffn_q4 = true;
        kernels.pair_prefill_ffn_q6 = true;
        kernels.pair_prefill_ffn_q4_down = true;
        kernels.pair_prefill_qkv_q5 = true;
    }
    kernels.workers = 4;
    for (std::size_t width : {2u, 3u}) {
        const bool cache_ffn_down = width == 2;
        auto chunk_kernels = kernels;
        if (width == 2) {
            chunk_kernels.pair_prefill_ffn_q4 = false;
            chunk_kernels.pair_prefill_ffn_q6 = false;
        }
        const bool expect_gate_up_cache = width == 2;
        const bool cache_deltanet_quantized = width == 2;
        const auto required_bytes = (std::uint64_t{1} << 30) + state_bytes +
            ffn_gate_up_bytes + deltanet_f32_bytes + directory.tensors.at("output_norm.weight").bytes +
            directory.tensors.at("token_embd.weight").bytes + (cache_ffn_down ? ffn_down_bytes : 0) +
            (cache_deltanet_quantized ? deltanet_quantized_bytes : 0);
        const auto simulated_available = expect_gate_up_cache ? required_bytes : required_bytes - 1;
        Qwen35Decoder decoder(argv[1], ids.size(), chunk_kernels, cache_ffn_down, true, true,
                              Qwen35Decoder::GateUpCacheBudget{simulated_available}, cache_deltanet_quantized);
        require(decoder.deltanet_quantized_cache_bytes() ==
                    (cache_deltanet_quantized ? deltanet_quantized_bytes : 0),
                "DeltaNet cache payload size mismatch");
        const auto admission = decoder.gate_up_cache_admission().value();
        require(admission.state_bytes == state_bytes && admission.required_bytes == required_bytes &&
                    admission.enabled == expect_gate_up_cache, "gate/up cache admission boundary mismatch");
        auto remaining = tokens.first(5);
        while (!remaining.empty()) {
            const auto pos = decoder.committed_length();
            const auto chunk = remaining.first(std::min(width, remaining.size()));
            start_matvec_profile();
            start_f32_read_profile();
            const auto rows = decoder.prefill_chunk(chunk);
            const auto f32_reads = stop_f32_read_profile();
            const auto profile = stop_matvec_profile();
            require(rows.size() == chunk.size() && decoder.committed_length() == pos + chunk.size(),
                    "wrong chunk length");
            std::uint64_t expected_calls = 0, expected_reads = 0, expected_bytes = 0;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                match(pos + i, rows[i]);
                const auto& baseline = reference_profiles[pos + i];
                expected_calls += baseline.calls;
                expected_reads += baseline.reads;
                expected_bytes += baseline.bytes_read;
            }
            const auto repeated_positions = chunk.size() - 1;
            const bool hit = cache_ffn_down && pos != 0;
            const bool gate_up_hit = admission.enabled && pos != 0;
            const bool mapped = expected_reads == 0;
            const auto saved_reads = mapped ? 0 : (repeated_positions * reused_matrices +
                (hit ? Qwen35Layout::layers : 0) + (gate_up_hit ? 2 * Qwen35Layout::layers : 0) +
                (cache_deltanet_quantized ? deltanet_matrix_count : 0));
            const auto saved_bytes = mapped ? 0 : (repeated_positions * reused_bytes +
                (hit ? ffn_down_bytes : 0) + (gate_up_hit ? ffn_gate_up_bytes : 0) +
                (cache_deltanet_quantized ? deltanet_quantized_bytes : 0));
            require(profile.calls == expected_calls &&
                        profile.reads + saved_reads == expected_reads &&
                        profile.bytes_read + saved_bytes == expected_bytes,
                    "reused matrix read accounting mismatch");
            const auto gate_up_pairs = chunk_kernels.pair_prefill_ffn_q4 ? chunk.size() / 2 : 0;
            auto expected_pairs = 2 * Qwen35Layout::layers * gate_up_pairs;
            for (std::uint32_t layer = 0; layer < Qwen35Layout::layers; ++layer) {
                const auto prefix = "blk." + std::to_string(layer) + ".";
                for (const auto* weight : {"ffn_gate.weight", "ffn_up.weight"}) {
                    const auto& entry = profile.by_tensor.at(prefix + weight);
                    require(entry.calls == chunk.size() && entry.reads == (mapped || gate_up_hit ? 0u : 1u) &&
                                entry.paired_calls == gate_up_pairs,
                            "FFN gate/up projection count mismatch");
                }
                const auto down_name = prefix + "ffn_down.weight";
                const auto& down = profile.by_tensor.at(down_name);
                const auto down_encoding = directory.tensors.at(down_name).encoding;
                const bool pair_down =
                    (chunk_kernels.pair_prefill_ffn_q6 && down_encoding == Encoding::q6_k) ||
                    (chunk_kernels.pair_prefill_ffn_q4_down && down_encoding == Encoding::q4_k);
                const auto down_pairs = pair_down ? chunk.size() / 2 : 0;
                require(down.calls == chunk.size() && down.reads == (mapped || hit ? 0u : 1u) &&
                            down.paired_calls == down_pairs,
                        "FFN down projection or read count mismatch");
                expected_pairs += down_pairs;
                if (Qwen35Layout::recurrent(layer)) {
                    const auto qkv_pairs = chunk_kernels.pair_prefill_qkv_q5 ? chunk.size() / 2 : 0;
                    expected_pairs += qkv_pairs;
                    for (const auto* weight : deltanet_matrices) {
                        const auto name = prefix + weight;
                        const auto& entry = profile.by_tensor.at(name);
                        const auto pairs = std::string_view(weight) == "attn_qkv.weight" ? qkv_pairs : 0;
                        const bool zero_read = mapped || cache_deltanet_quantized;
                        require(entry.calls == chunk.size() && entry.paired_calls == pairs &&
                                    entry.reads == (zero_read ? 0u : 1u) &&
                                    entry.bytes_read == (zero_read ? 0 : directory.tensors.at(name).bytes),
                                "DeltaNet prefill projection or read count mismatch");
                    }
                    for (const auto* weight : {"attn_norm.weight", "ssm_dt.bias", "ssm_a",
                                               "ssm_conv1d.weight", "ssm_norm.weight"})
                        require(!f32_reads.contains(prefix + weight), "cached DeltaNet weight was reread");
                }
            }
            require(profile.paired_calls == expected_pairs, "wrong number of paired prefill dispatches");
            match_state(decoder);
            remaining = remaining.subspan(chunk.size());
        }
        start_matvec_profile();
        match(5, decoder.step(ids[5]));
        const auto decode_profile = stop_matvec_profile();
        const bool mapped = reference_profiles[5].reads == 0;
        require(decode_profile.paired_calls == 0, "decode used paired projections");
        for (std::uint32_t layer = 0; layer < Qwen35Layout::layers; ++layer) {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            for (const auto* weight : {"ffn_gate.weight", "ffn_up.weight"}) {
                const auto& entry = decode_profile.by_tensor.at(prefix + weight);
                const auto expected_bytes = (mapped || admission.enabled) ? 0 : directory.tensors.at(prefix + weight).bytes;
                require(entry.calls == 1 && entry.reads == (mapped || admission.enabled ? 0u : 1u) &&
                            entry.bytes_read == expected_bytes,
                        "unexpected FFN gate/up decode weight reads");
            }
            const auto name = prefix + "ffn_down.weight";
            const auto& down = decode_profile.by_tensor.at(name);
            require(down.calls == 1, "wrong number of FFN down decode calls");
            require(down.reads == (mapped || cache_ffn_down ? 0u : 1u) &&
                    down.bytes_read == (mapped || cache_ffn_down ? 0 : directory.tensors.at(name).bytes),
                    "unexpected FFN down decode weight reads");
            if (Qwen35Layout::recurrent(layer)) {
                for (const auto* weight : deltanet_matrices) {
                    const auto name = prefix + weight;
                    const auto& entry = decode_profile.by_tensor.at(name);
                    const bool zero_read = mapped || cache_deltanet_quantized;
                    require(entry.calls == 1 && entry.reads == (zero_read ? 0u : 1u) &&
                                entry.bytes_read == (zero_read ? 0 : directory.tensors.at(name).bytes),
                            "unexpected DeltaNet decode weight reads");
                }
            }
        }
        match_state(decoder);
        reject<std::out_of_range>([&] { decoder.prefill(tokens.first(1)); });
        require(decoder.committed_length() == ids.size(), "full context advanced");
        std::cout << "Width " << width << " down_cache=" << cache_ffn_down
                  << " gate_up_cache=" << admission.enabled
                  << " deltanet_quantized_cache=" << cache_deltanet_quantized
                  << " logits, recurrent state, continuation and read counts match" << std::endl;
    }
    Qwen35Decoder decoder(argv[1], ids.size(), kernels, true, true, true, false, true);
    reject<std::invalid_argument>([&] { decoder.prefill({}); });
    reject<std::invalid_argument>([&] { decoder.prefill(tokens, 0); });
    reject<std::invalid_argument>([&] { decoder.prefill(tokens, Qwen35Decoder::max_chunk + 1); });
    auto bad = ids;
    bad.back() = Qwen35Layout::vocabulary;
    reject<std::out_of_range>([&] { decoder.prefill(bad, 2); });
    require(decoder.committed_length() == 0, "bad prompt changed cursor");
    match(0, decoder.step(ids[0]));
    match_state(decoder);
    reject<std::out_of_range>([&] { decoder.prefill(tokens, 2); });
    // Cancel after the down projection reaches row seven of the two-row chunk.
    cancel_at_ffn_row = 7;
    require(decoder.prefill(tokens.subspan(1, 2), 2, &cancel).empty() && cancel &&
            decoder.committed_length() == 1, "cancellation published partial state");
    require(!cancel_at_ffn_row, "FFN cancellation injection was not reached");
    match_state(decoder);
    cancel = false;
    fail_at_head = 3;
    try {
        const std::array<std::uint32_t, 3> other{ids[4], ids[3], ids[2]};
        decoder.prefill_chunk(other);
        throw std::runtime_error("bad logit accepted");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "non-finite decoder logits") throw;
    }
    require(!fail_at_head && decoder.committed_length() == 1, "late fault advanced cursor");
    match_state(decoder);
    fail_at_head = 1;
    try {
        decoder.step(ids[1]);
        throw std::runtime_error("bad cached decode logit accepted");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "non-finite decoder logits") throw;
    }
    require(!fail_at_head && decoder.committed_length() == 1, "cached decode failure advanced cursor");
    match_state(decoder);
    // Change the suffix after failure to expose stale KV or future visibility.
    const std::array<std::uint32_t, 3> changed{ids[1], ids[2], ids[5]};
    const auto retried = decoder.prefill_chunk(changed);
    match(1, retried.at(0));
    match(2, retried.at(1));
    std::cout << "Validation, cancellation, late fault and changed suffix passed with DeltaNet cache on"
              << std::endl;

    Qwen35Decoder multi(argv[1], ids.size(), kernels, true, true);
    fail_at_head = 1;
    try {
        multi.prefill(tokens.first(5), 3);
        throw std::runtime_error("bad final prompt logit accepted");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "non-finite decoder logits") throw;
    }
    require(!fail_at_head && multi.committed_length() == 3, "final head failure published its chunk");
    match_state(multi);
    start_matvec_profile();
    match(4, multi.prefill(tokens.subspan(3, 2), 3));
    require(stop_matvec_profile().by_tensor.at("token_embd.weight").calls == 1,
            "final prompt chunk projected an unused row");
    match_state(multi);
    fail_at_head = 1;
    try {
        multi.step(ids[5]);
        throw std::runtime_error("bad decode logit accepted");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "non-finite decoder logits") throw;
    }
    require(!fail_at_head && multi.committed_length() == 5, "decode head failure advanced cursor");
    match_state(multi);
    match(5, multi.step(ids[5]));
    match_state(multi);
    require(multi.committed_length() == ids.size(), "wrong final cursor");
    Qwen35Decoder single_rows(argv[1], ids.size(), kernels, true, true);
    start_matvec_profile();
    match(1, single_rows.prefill(tokens.first(2)));
    require(stop_matvec_profile().by_tensor.at("token_embd.weight").calls == 1,
            "width-one prefill projected an unused row");
    match_state(single_rows);
    std::cout << "Four workers, AVX2=" << matvec_avx2_available()
              << ", total bitwise logit comparisons=" << checked
              << ", recurrent float comparisons=" << state_values_checked
              << ", KV float comparisons=" << kv_values_checked << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

