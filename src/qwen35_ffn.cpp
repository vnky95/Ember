#include "pocketforge/qwen35_ffn.hpp"

#include "pocketforge/dense.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/qwen35.hpp"

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace pocketforge {

namespace {
struct FfnWeights {
    const QuantizedMatrix* gate = nullptr;
    const QuantizedMatrix* up = nullptr;
    const QuantizedMatrix* down = nullptr;
};

    std::size_t qwen35_hidden(const Directory& directory) {
        return static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    }

    std::size_t qwen35_intermediate(const Directory& directory) {
        return static_cast<std::size_t>(directory.integers.at("qwen35.feed_forward_length"));
    }

    Qwen35FfnTrace prepare_ffn(const std::filesystem::path& model_path, const Directory& directory,
        const std::string& prefix, std::span<const float> residual_input) {
        const std::size_t hidden = qwen35_hidden(directory);
        const std::size_t inter = qwen35_intermediate(directory);
        if (residual_input.size() != hidden)
            throw std::invalid_argument("Qwen3.5 FFN input must match the hidden width");

        std::vector<float> norm_scratch;
        const auto norm_weight = read_f32_span(model_path, directory,
            prefix + "post_attention_norm.weight", {hidden}, norm_scratch);
        Qwen35FfnTrace trace;
        trace.normalized.resize(hidden);
        rms_norm_f32(residual_input, trace.normalized,
            directory.floats.at("qwen35.attention.layer_norm_rms_epsilon"));
        multiply_f32(trace.normalized, norm_weight, trace.normalized);
        trace.gate.resize(inter);
        trace.up.resize(inter);
        return trace;
    }

    void ffn_project(const std::filesystem::path& model_path, const Directory& directory,
        const std::string& prefix, const QuantizedMatrix* matrix, const char* suffix,
        std::span<const float> input, std::span<float> output, MatvecKernels kernels) {
        if (matrix)
            quantized_matvec(*matrix, input, output, kernels);
        else
            quantized_matvec(model_path, directory, prefix + suffix, input, output, kernels);
    }

    void activate_ffn(std::size_t hidden, std::size_t inter, Qwen35FfnTrace& trace) {
        trace.activated.resize(inter);
        swiglu_f32(trace.gate, trace.up, trace.activated);
        trace.down.resize(hidden);
    }

    void add_ffn_residual(std::span<const float> residual_input, Qwen35FfnTrace& trace) {
        trace.output.resize(residual_input.size());
        for (std::size_t i = 0; i < trace.output.size(); ++i)
            trace.output[i] = residual_input[i] + trace.down[i];
    }

    void finish_ffn(const std::filesystem::path& model_path, const Directory& directory,
        const std::string& prefix, std::span<const float> residual_input,
        MatvecKernels kernels, const QuantizedMatrix* down, Qwen35FfnTrace& trace) {
        const std::size_t hidden = qwen35_hidden(directory);
        const std::size_t inter = qwen35_intermediate(directory);
        activate_ffn(hidden, inter, trace);
        ffn_project(model_path, directory, prefix, down, "ffn_down.weight", trace.activated, trace.down, kernels);
        add_ffn_residual(residual_input, trace);
    }

    Qwen35FfnTrace evaluate_ffn(
        const std::filesystem::path& model_path, const Directory& directory,
        const std::string& prefix, std::span<const float> residual_input,
        MatvecKernels kernels, const FfnWeights& weights) {
        const std::size_t hidden = qwen35_hidden(directory);
        const std::size_t inter = qwen35_intermediate(directory);
        auto trace = prepare_ffn(model_path, directory, prefix, residual_input);
        if (weights.gate && weights.up) {
            trace.activated.resize(inter);
            if (quantized_ffn_gate_up_swiglu(*weights.gate, *weights.up, trace.normalized, trace.activated, kernels)) {
                trace.down.resize(hidden);
                ffn_project(model_path, directory, prefix, weights.down, "ffn_down.weight", trace.activated, trace.down, kernels);
                add_ffn_residual(residual_input, trace);
                return trace;
            }
        }
        ffn_project(model_path, directory, prefix, weights.gate, "ffn_gate.weight", trace.normalized, trace.gate, kernels);
        ffn_project(model_path, directory, prefix, weights.up, "ffn_up.weight", trace.normalized, trace.up, kernels);
        finish_ffn(model_path, directory, prefix, residual_input, kernels, weights.down, trace);
        return trace;
    }

    std::string checked_prefix(const Directory& directory, std::uint32_t layer) {
        if (!directory.layout_validated) Qwen35Layout::validate(directory);
        const auto layers = directory.integers.at("qwen35.block_count");
        if (layer >= layers) throw std::out_of_range("Qwen3.5 FFN layer index is out of range");
        return "blk." + std::to_string(layer) + ".";
    }
} // namespace

Qwen35FfnTrace qwen35_ffn(const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<const float> residual_input, MatvecKernels kernels,
    const QuantizedMatrix* cached_down, const QuantizedMatrix* cached_gate, const QuantizedMatrix* cached_up) {
    return evaluate_ffn(model_path, directory, checked_prefix(directory, layer), residual_input,
                        kernels, FfnWeights{.gate = cached_gate, .up = cached_up, .down = cached_down});
}

void qwen35_ffn_step(const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<float> residual, MatvecKernels kernels,
    const QuantizedMatrix* gate, const QuantizedMatrix* up, const QuantizedMatrix* down) {
    const auto prefix = checked_prefix(directory, layer);
    const std::size_t hidden = qwen35_hidden(directory);
    const std::size_t inter = qwen35_intermediate(directory);
    if (residual.size() != hidden)
        throw std::invalid_argument("Qwen3.5 FFN input must match the hidden width");
    thread_local std::vector<float> norm_scratch;
    thread_local std::vector<float> normalized, gate_buf, up_buf, activated, down_buf;
    normalized.resize(hidden);
    gate_buf.resize(inter);
    up_buf.resize(inter);
    activated.resize(inter);
    down_buf.resize(hidden);
    const auto norm_weight = read_f32_span(model_path, directory,
        prefix + "post_attention_norm.weight", {hidden}, norm_scratch);
    rms_norm_f32(residual, normalized, directory.floats.at("qwen35.attention.layer_norm_rms_epsilon"));
    multiply_f32(normalized, norm_weight, normalized);
    if (!gate || !up || !quantized_ffn_gate_up_swiglu(*gate, *up, normalized, activated, kernels)) {
        ffn_project(model_path, directory, prefix, gate, "ffn_gate.weight", normalized, gate_buf, kernels);
        ffn_project(model_path, directory, prefix, up, "ffn_up.weight", normalized, up_buf, kernels);
        swiglu_f32(gate_buf, up_buf, activated);
    }
    ffn_project(model_path, directory, prefix, down, "ffn_down.weight", activated, down_buf, kernels);
    for (std::size_t i = 0; i < hidden; ++i)
        residual[i] += down_buf[i];
}

bool qwen35_ffn_chunk(const std::filesystem::path& model_path, const Directory& directory,
    std::uint32_t layer, std::span<std::vector<float>> rows, MatvecKernels kernels,
    const std::atomic_bool* cancel, std::unique_ptr<QuantizedMatrix>* down_cache,
    std::array<std::unique_ptr<QuantizedMatrix>, 2>* gate_up_cache) {
    const auto cancelled = [cancel] { return cancel && cancel->load(std::memory_order_relaxed); };
    if (cancelled()) return false;
    const auto prefix = checked_prefix(directory, layer);
    std::optional<QuantizedMatrix> local_gate, local_up;
    if (gate_up_cache) {
        if (!(*gate_up_cache)[0])
            (*gate_up_cache)[0] = std::make_unique<QuantizedMatrix>(model_path, directory, prefix + "ffn_gate.weight");
        if (!(*gate_up_cache)[1])
            (*gate_up_cache)[1] = std::make_unique<QuantizedMatrix>(model_path, directory, prefix + "ffn_up.weight");
    } else {
        local_gate.emplace(model_path, directory, prefix + "ffn_gate.weight");
        local_up.emplace(model_path, directory, prefix + "ffn_up.weight");
    }
    const auto& gate = gate_up_cache ? *(*gate_up_cache)[0] : *local_gate;
    const auto& up = gate_up_cache ? *(*gate_up_cache)[1] : *local_up;
    std::optional<QuantizedMatrix> local_down;
    if (down_cache) {
        if (!*down_cache)
            *down_cache = std::make_unique<QuantizedMatrix>(model_path, directory, prefix + "ffn_down.weight");
    } else {
        local_down.emplace(model_path, directory, prefix + "ffn_down.weight");
    }
    const FfnWeights weights{&gate, &up, down_cache ? down_cache->get() : &*local_down};
    const auto down_encoding = directory.tensors.at(prefix + "ffn_down.weight").encoding;
    const bool q8k_batch = rows.size() >= 2 &&
        (kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2) && q4_q8k_avx2_available();
    if (q8k_batch) {
        if (cancelled()) return false;
        const std::size_t n = rows.size();
        const std::size_t hidden = qwen35_hidden(directory);
        const std::size_t inter = qwen35_intermediate(directory);
        for (const auto& row : rows) {
            if (row.size() != hidden)
                throw std::invalid_argument("Qwen3.5 FFN input must match the hidden width");
        }
        thread_local std::vector<float> norm_scratch, norm_slab, gate_slab, up_slab, act_slab, down_slab;
        thread_local std::vector<std::span<const float>> norm_in, act_in;
        thread_local std::vector<std::span<float>> gate_out, up_out, down_out;
        const auto norm_weight = read_f32_span(model_path, directory,
            prefix + "post_attention_norm.weight", {hidden}, norm_scratch);
        const float eps = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
        norm_slab.resize(n * hidden);
        gate_slab.resize(n * inter);
        up_slab.resize(n * inter);
        act_slab.resize(n * inter);
        down_slab.resize(n * hidden);
        norm_in.resize(n);
        act_in.resize(n);
        gate_out.resize(n);
        up_out.resize(n);
        down_out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::span<float> nspan(norm_slab.data() + i * hidden, hidden);
            rms_norm_f32(rows[i], nspan, eps);
            multiply_f32(nspan, norm_weight, nspan);
            norm_in[i] = nspan;
            gate_out[i] = {gate_slab.data() + i * inter, inter};
            up_out[i] = {up_slab.data() + i * inter, inter};
            act_in[i] = {act_slab.data() + i * inter, inter};
            down_out[i] = {down_slab.data() + i * hidden, hidden};
        }
        const std::array<std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>, 2> gate_up_targets{{
            {&gate, gate_out},
            {&up, up_out},
        }};
        quantized_matvec_batch_multi(norm_in, gate_up_targets, kernels);
        if (cancelled()) return false;
        for (std::size_t i = 0; i < n; ++i) {
            swiglu_f32(gate_out[i], up_out[i],
                std::span<float>(act_slab.data() + i * inter, inter));
        }
        const bool down_q8k = (down_encoding == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2) ||
                              (down_encoding == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2);
        if (down_q8k) {
            quantized_matvec_batch(*weights.down, act_in, down_out, kernels);
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                if (cancelled()) return false;
                ffn_project(model_path, directory, prefix, weights.down, "ffn_down.weight",
                            act_in[i], down_out[i], kernels);
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (cancelled()) return false;
            const auto d = down_out[i];
            for (std::size_t k = 0; k < hidden; ++k) rows[i][k] += d[k];
        }
        return !cancelled();
    }
    const bool pair_gate_up = kernels.pair_prefill_ffn_q4 && kernels.q4 == MatvecKernel::avx2;
    const bool pair_down = (kernels.pair_prefill_ffn_q6 && kernels.q6 == MatvecKernel::avx2 && down_encoding == Encoding::q6_k) ||
                           (kernels.pair_prefill_ffn_q4_down && kernels.q4 == MatvecKernel::avx2 && down_encoding == Encoding::q4_k);
    if ((pair_gate_up || pair_down) && matvec_avx2_available()) {
        while (rows.size() >= 2) {
            if (cancelled()) return false;
            std::array traces{prepare_ffn(model_path, directory, prefix, rows[0]),
                              prepare_ffn(model_path, directory, prefix, rows[1])};
            if (pair_gate_up) {
                const std::array<std::span<const float>, 2> inputs{traces[0].normalized, traces[1].normalized};
                quantized_matvec_pair(gate, inputs, {traces[0].gate, traces[1].gate}, kernels);
                if (cancelled()) return false;
                quantized_matvec_pair(up, inputs, {traces[0].up, traces[1].up}, kernels);
            } else {
                for (auto& trace : traces) {
                    if (cancelled()) return false;
                    quantized_matvec(gate, trace.normalized, trace.gate, kernels);
                    quantized_matvec(up, trace.normalized, trace.up, kernels);
                }
            }

            if (pair_down) {
                if (cancelled()) return false;
                const std::size_t hidden = qwen35_hidden(directory);
                const std::size_t inter = qwen35_intermediate(directory);
                for (auto& trace : traces) activate_ffn(hidden, inter, trace);
                quantized_matvec_pair(*weights.down, {traces[0].activated, traces[1].activated},
                                      {traces[0].down, traces[1].down}, kernels);
            }
            for (std::size_t i = 0; i < traces.size(); ++i) {
                if (cancelled()) return false;
                if (pair_down)
                    add_ffn_residual(rows[i], traces[i]);
                else
                    finish_ffn(model_path, directory, prefix, rows[i], kernels, weights.down, traces[i]);
                rows[i] = std::move(traces[i].output);
            }
            rows = rows.subspan(2);
        }
    }
    for (auto& row : rows) {
        if (cancelled()) return false;
        row = evaluate_ffn(model_path, directory, prefix, row, kernels, weights).output;
    }
    return !cancelled();
}
} // namespace pocketforge
