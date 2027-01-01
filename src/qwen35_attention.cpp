#include "pocketforge/qwen35_attention.hpp"

#include "pocketforge/dense.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/qwen35.hpp"

#if defined(__GNUC__) && defined(__x86_64__)
#define POCKETFORGE_ATTENTION_AVX2
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pocketforge {
namespace {
constexpr std::size_t head_width = 256, query_heads = 16, kv_heads = 4;
constexpr std::size_t rotary_pairs = 32;

void normalize_heads_into(std::span<const float> input, std::span<const float> gain,
                         float epsilon, std::span<float> output) {
    for (std::size_t i = 0; i < input.size(); i += gain.size()) {
        auto head = output.subspan(i, gain.size());
        rms_norm_f32(input.subspan(i, gain.size()), head, epsilon);
        multiply_f32(head, gain, head);
    }
}

std::vector<float> normalize_heads(std::span<const float> input, std::span<const float> gain,
                                   float epsilon) {
    std::vector<float> output(input.size());
    normalize_heads_into(input, gain, epsilon, output);
    return output;
}

void rotate_heads(std::span<float> values, const std::array<float, rotary_pairs>& cosine,
                  const std::array<float, rotary_pairs>& sine) {
    for (std::size_t offset = 0; offset < values.size(); offset += head_width) {
        for (std::size_t j = 0; j < rotary_pairs; ++j) {
            float& first = values[offset + j];
            float& second = values[offset + j + rotary_pairs];
            const float a = first, b = second;
            first = a * cosine[j] - b * sine[j];
            second = a * sine[j] + b * cosine[j];
        }
    }
}
} // namespace

struct Qwen35Attention::ChunkWeights {
    ChunkWeights(const std::filesystem::path& model, const Directory& directory, const std::string& prefix)
        : query(model, directory, prefix + "attn_q.weight"),
          key(model, directory, prefix + "attn_k.weight"),
          value(model, directory, prefix + "attn_v.weight"),
          output(model, directory, prefix + "attn_output.weight") {}
    QuantizedMatrix query, key, value, output;
};

void Qwen35Attention::load_mapped_weights(const std::filesystem::path& model, const Directory& directory) {
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    mapped_weights_ = std::make_shared<ChunkWeights>(model, directory, prefix);
}

Qwen35Attention::Qwen35Attention(std::uint32_t layer, std::size_t capacity)
    : layer_(layer), capacity_(capacity) {
    static_assert(row_width == kv_heads * head_width);
    if (layer >= Qwen35Layout::layers || Qwen35Layout::recurrent(layer))
        throw std::invalid_argument("Qwen3.5 layer does not use full attention");
    if (capacity == 0 || capacity > keys_.max_size() / row_width)
        throw std::invalid_argument("invalid attention cache capacity");
    keys_.resize(capacity * row_width);
    values_.resize(capacity * row_width);
}

Qwen35AttentionTrace Qwen35Attention::evaluate(const std::filesystem::path& model_path,
    const Directory& directory, std::size_t position, std::span<const float> residual,
    MatvecKernels kernels) {
    if (pending_) throw std::logic_error("commit or discard the pending attention row first");
    if (position != length_ || position >= capacity_)
        throw std::out_of_range("attention position must equal committed length and fit the cache");
    return evaluate_row(model_path, directory, position, residual, kernels);
}

void Qwen35Attention::stage_chunk(const std::filesystem::path& model, const Directory& directory,
    std::span<std::vector<float>> rows, MatvecKernels kernels) {
    if (pending_ || rows.empty() || rows.size() > capacity_ - length_)
        throw std::logic_error("invalid attention chunk");
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    std::shared_ptr<const ChunkWeights> scratch_weights;
    if (!mapped_weights_) {
        scratch_weights = std::make_shared<ChunkWeights>(model, directory, prefix);
    }
    const ChunkWeights& weights = mapped_weights_ ? *mapped_weights_ : *scratch_weights;
    if (kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2 &&
        rows.size() >= 2 && q4_q8k_avx2_available()) {
        constexpr std::size_t query_width = query_heads * head_width;
        const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
        const auto epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
        const std::size_t n = rows.size();
        thread_local std::vector<float> norm_scratch;
        const auto norm_w = read_f32_span(model, directory, prefix + "attn_norm.weight", {hidden}, norm_scratch);
        thread_local std::vector<Qwen35AttentionTrace> traces;
        traces.assign(n, {});
        std::vector<std::span<const float>> norm_in(n);
        std::vector<std::span<float>> q_out(n), k_out(n), v_out(n);
        for (std::size_t i = 0; i < n; ++i) {
            traces[i].normalized.resize(hidden);
            rms_norm_f32(rows[i], traces[i].normalized, epsilon);
            multiply_f32(traces[i].normalized, norm_w, traces[i].normalized);
            traces[i].packed_qg.resize(2 * query_width);
            traces[i].key.resize(row_width);
            traces[i].value.resize(row_width);
            norm_in[i] = traces[i].normalized;
            q_out[i] = traces[i].packed_qg;
            k_out[i] = traces[i].key;
            v_out[i] = traces[i].value;
        }
        const auto v_enc = directory.tensors.at(prefix + "attn_v.weight").encoding;
        const bool v_q8k = (v_enc == Encoding::q6_k && kernels.q6_q8k && kernels.q6 == MatvecKernel::avx2) ||
                           (v_enc == Encoding::q4_k && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2);
        if (v_q8k) {
            const std::array<std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>, 3> targets{{
                {&weights.query, q_out},
                {&weights.key, k_out},
                {&weights.value, v_out},
            }};
            quantized_matvec_batch_multi(norm_in, targets, kernels);
        } else {
            const std::array<std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>, 2> targets{{
                {&weights.query, q_out},
                {&weights.key, k_out},
            }};
            quantized_matvec_batch_multi(norm_in, targets, kernels);
            for (std::size_t i = 0; i < n; ++i)
                quantized_matvec(weights.value, traces[i].normalized, traces[i].value, kernels);
        }
        std::vector<std::span<const float>> gated_in(n);
        std::vector<std::span<float>> proj_out(n);
        for (std::size_t i = 0; i < n; ++i) {
            evaluate_row(model, directory, length_ + i, rows[i], kernels, &weights, &traces[i], true);
            traces[i].projected.resize(hidden);
            gated_in[i] = traces[i].gated;
            proj_out[i] = traces[i].projected;
            if (i + 1 < n) {
                store_pending(length_ + i);
                discard();
            }
        }
        quantized_matvec_batch(weights.output, gated_in, proj_out, kernels);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < hidden; ++j) {
                rows[i][j] += traces[i].projected[j];
                if (!std::isfinite(rows[i][j])) throw std::runtime_error("non-finite attention output");
            }
        }
        return;
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        // Earlier rows in the unused cache tail are visible only to this chunk.
        // evaluate_row reads [0, position) and uses its own K/V for position.
        rows[i] = evaluate_row(model, directory, length_ + i, rows[i], kernels, &weights).output;
        if (i + 1 < rows.size()) {
            store_pending(length_ + i);
            discard();
        }
    }
}

#ifdef POCKETFORGE_ATTENTION_AVX2
namespace {
__attribute__((target("avx2,fma")))
float avx2_dot256(const float* a, const float* b) {
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t d = 0; d < head_width; d += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    auto sums = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    sums = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
    sums = _mm_add_ss(sums, _mm_movehdup_ps(sums));
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
void avx2_axpy256(float weight, const float* value, float* context) {
    const __m256 vw = _mm256_set1_ps(weight);
    for (std::size_t d = 0; d < head_width; d += 8) {
        const __m256 vc = _mm256_loadu_ps(context + d);
        _mm256_storeu_ps(context + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(value + d), vc));
    }
}
} // namespace
#endif

Qwen35AttentionTrace Qwen35Attention::evaluate_row(const std::filesystem::path& model_path,
    const Directory& directory, std::size_t position, std::span<const float> residual,
    MatvecKernels kernels, const ChunkWeights* chunk_weights, Qwen35AttentionTrace* precomputed,
    bool skip_output_projection) {
    const ChunkWeights* active_weights = chunk_weights ? chunk_weights : mapped_weights_.get();
    if (!directory.layout_validated) Qwen35Layout::validate(directory);
    const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    if (residual.size() != hidden) throw std::invalid_argument("invalid attention residual width");
    if (capacity_ > directory.integers.at("qwen35.context_length"))
        throw std::invalid_argument("attention capacity exceeds model context");
    const auto scaling = directory.strings.find("qwen35.rope.scaling.type");
    if (scaling != directory.strings.end() && scaling->second != "none" && scaling->second != "linear")
        throw std::invalid_argument("unsupported Qwen3.5 RoPE scaling type");
    for (const char* key : {"qwen35.rope.scaling.factor", "qwen35.rope.scale_linear",
                            "qwen35.rope.scaling.attn_factor"}) {
        const auto factor = directory.floats.find(key);
        if (factor != directory.floats.end() && factor->second != 0.0f && factor->second != 1.0f)
            throw std::invalid_argument(std::string("unsupported Qwen3.5 RoPE factor: ") + key);
    }
    const std::string prefix = "blk." + std::to_string(layer_) + ".";
    const float epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
    std::vector<float> weight_scratch;
    const auto weight = [&](const char* suffix, std::size_t width) -> std::span<const float> {
        return read_f32_span(model_path, directory, prefix + suffix, {width}, weight_scratch);
    };
    Qwen35AttentionTrace local_trace;
    Qwen35AttentionTrace& trace = precomputed ? *precomputed : local_trace;
    if (trace.normalized.empty())
        trace.normalized = normalize_heads(residual, weight("attn_norm.weight", hidden), epsilon);
    const auto project = [&](const char* suffix, std::span<const float> input, std::size_t width,
                             const QuantizedMatrix* weights) {
        std::vector<float> result(width);
        if (weights)
            quantized_matvec(*weights, input, result, kernels);
        else
            quantized_matvec(model_path, directory, prefix + suffix, input, result, kernels);
        return result;
    };
    constexpr std::size_t query_width = query_heads * head_width;
    if (trace.packed_qg.empty() && trace.key.empty() && trace.value.empty() &&
        active_weights && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2 && q4_q8k_avx2_available()) {
        trace.packed_qg.resize(2 * query_width);
        trace.key.resize(row_width);
        trace.value.resize(row_width);
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 3> targets{{
            {&active_weights->query, trace.packed_qg},
            {&active_weights->key, trace.key},
            {&active_weights->value, trace.value},
        }};
        quantized_matvec_multi(trace.normalized, targets, kernels);
    } else {
        if (trace.packed_qg.empty())
            trace.packed_qg = project("attn_q.weight", trace.normalized, 2 * query_width,
                                     active_weights ? &active_weights->query : nullptr);
        if (trace.key.empty())
            trace.key = project("attn_k.weight", trace.normalized, row_width,
                                active_weights ? &active_weights->key : nullptr);
        if (trace.value.empty())
            trace.value = project("attn_v.weight", trace.normalized, row_width,
                                  active_weights ? &active_weights->value : nullptr);
    }
    trace.query.resize(query_width);
    trace.gate.resize(query_width);
    for (std::size_t h = 0; h < query_heads; ++h) {
        const auto start = trace.packed_qg.data() + 2 * h * head_width;
        std::copy_n(start, head_width, trace.query.data() + h * head_width);
        std::copy_n(start + head_width, head_width, trace.gate.data() + h * head_width);
    }
    trace.query_norm = normalize_heads(trace.query, weight("attn_q_norm.weight", head_width), epsilon);
    trace.key_norm = normalize_heads(trace.key, weight("attn_k_norm.weight", head_width), epsilon);
    trace.query_rot = trace.query_norm;
    trace.key_rot = trace.key_norm;
    std::array<float, rotary_pairs> cosine{}, sine{};
    float angle = static_cast<float>(position);
    const float step = std::pow(directory.floats.at("qwen35.rope.freq_base"), -1.0f / rotary_pairs);
    for (std::size_t j = 0; j < rotary_pairs; ++j) {
        cosine[j] = std::cos(angle);
        sine[j] = std::sin(angle);
        angle *= step;
    }
    rotate_heads(trace.query_rot, cosine, sine);
    rotate_heads(trace.key_rot, cosine, sine);

    const std::size_t count = position + 1;
    trace.scores.resize(query_heads * count);
    trace.probabilities.resize(query_heads * count);
    trace.context.resize(query_width);
#ifdef POCKETFORGE_ATTENTION_AVX2
    const bool use_avx2_attn = kernels.q4_q8k && q4_q8k_avx2_available();
#endif
    for (std::size_t h = 0; h < query_heads; ++h) {
        const std::size_t group_offset = (h / (query_heads / kv_heads)) * head_width;
        const float* query = trace.query_rot.data() + h * head_width;
        float* scores = trace.scores.data() + h * count;
        float* probability = trace.probabilities.data() + h * count;
        float* context = trace.context.data() + h * head_width;
        for (std::size_t t = 0; t < count; ++t) {
            const float* key = (t == position ? trace.key_rot.data() : keys_.data() + t * row_width)
                + group_offset;
            float dot = 0.0f;
#ifdef POCKETFORGE_ATTENTION_AVX2
            if (use_avx2_attn) {
                dot = avx2_dot256(query, key);
            } else
#endif
            {
                for (std::size_t d = 0; d < head_width; ++d) dot += query[d] * key[d];
            }
            scores[t] = dot * (1.0f / 16.0f);
            if (!std::isfinite(scores[t])) throw std::runtime_error("non-finite attention score");
        }
        const float maximum = *std::max_element(scores, scores + count);
        double total = 0.0;
        for (std::size_t t = 0; t < count; ++t) {
            probability[t] = std::exp(scores[t] - maximum);
            total += probability[t];
        }
        const float inverse_total = static_cast<float>(1.0 / total);
        for (std::size_t t = 0; t < count; ++t) {
            probability[t] *= inverse_total;
            const float* value = (t == position ? trace.value.data() : values_.data() + t * row_width)
                + group_offset;
#ifdef POCKETFORGE_ATTENTION_AVX2
            if (use_avx2_attn) {
                avx2_axpy256(probability[t], value, context);
            } else
#endif
            {
                for (std::size_t d = 0; d < head_width; ++d) context[d] += probability[t] * value[d];
            }
        }
    }
    trace.gate_sigmoid.resize(query_width);
    trace.gated.resize(query_width);
    for (std::size_t i = 0; i < query_width; ++i)
        trace.gate_sigmoid[i] = 1.0f / (1.0f + std::exp(-trace.gate[i]));
    multiply_f32(trace.context, trace.gate_sigmoid, trace.gated);
    if (skip_output_projection) {
        std::copy(trace.key_rot.begin(), trace.key_rot.end(), pending_key_.begin());
        std::copy(trace.value.begin(), trace.value.end(), pending_value_.begin());
        pending_ = true;
        return {};
    }
    trace.projected = project("attn_output.weight", trace.gated, hidden,
                              active_weights ? &active_weights->output : nullptr);
    trace.output.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) {
        trace.output[i] = trace.projected[i] + residual[i];
        if (!std::isfinite(trace.output[i])) throw std::runtime_error("non-finite attention output");
    }
    std::copy(trace.key_rot.begin(), trace.key_rot.end(), pending_key_.begin());
    std::copy(trace.value.begin(), trace.value.end(), pending_value_.begin());
    pending_ = true;
    if (precomputed) {
        Qwen35AttentionTrace result;
        result.output = std::move(trace.output);
        return result;
    }
    return trace;
}

void Qwen35Attention::evaluate_step(const std::filesystem::path& model_path,
    const Directory& directory, std::size_t position, std::span<float> residual,
    MatvecKernels kernels) {
    if (pending_) throw std::logic_error("commit or discard the pending attention row first");
    if (position != length_ || position >= capacity_)
        throw std::out_of_range("attention position must equal committed length and fit the cache");
    const ChunkWeights* active_weights = mapped_weights_.get();
    if (!directory.layout_validated) Qwen35Layout::validate(directory);
    const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    if (residual.size() != hidden) throw std::invalid_argument("invalid attention residual width");
    if (capacity_ > directory.integers.at("qwen35.context_length"))
        throw std::invalid_argument("attention capacity exceeds model context");
    const auto scaling = directory.strings.find("qwen35.rope.scaling.type");
    if (scaling != directory.strings.end() && scaling->second != "none" && scaling->second != "linear")
        throw std::invalid_argument("unsupported Qwen3.5 RoPE scaling type");
    for (const char* key : {"qwen35.rope.scaling.factor", "qwen35.rope.scale_linear",
                            "qwen35.rope.scaling.attn_factor"}) {
        const auto factor = directory.floats.find(key);
        if (factor != directory.floats.end() && factor->second != 0.0f && factor->second != 1.0f)
            throw std::invalid_argument(std::string("unsupported Qwen3.5 RoPE factor: ") + key);
    }
    const std::string prefix = "blk." + std::to_string(layer_) + ".";
    const float epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
    constexpr std::size_t query_width = query_heads * head_width;
    thread_local std::vector<float> weight_scratch;
    thread_local std::vector<float> normalized, packed_qg(2 * query_width);
    thread_local std::vector<float> query(query_width), gate(query_width), key(row_width), value(row_width);
    thread_local std::vector<float> query_rot(query_width), key_rot(row_width);
    thread_local std::vector<float> scores, probabilities, context(query_width), gated(query_width), projected;
    normalized.resize(hidden);
    projected.resize(hidden);

    const auto weight = [&](const char* suffix, std::size_t width) -> std::span<const float> {
        return read_f32_span(model_path, directory, prefix + suffix, {width}, weight_scratch);
    };
    const auto project = [&](const char* suffix, std::span<const float> input,
                             std::span<float> output, const QuantizedMatrix* weights) {
        if (weights) quantized_matvec(*weights, input, output, kernels);
        else quantized_matvec(model_path, directory, prefix + suffix, input, output, kernels);
    };

    normalize_heads_into(residual, weight("attn_norm.weight", hidden), epsilon, normalized);
    if (active_weights && kernels.q4_q8k && kernels.q4 == MatvecKernel::avx2 && q4_q8k_avx2_available()) {
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 3> targets{{
            {&active_weights->query, packed_qg},
            {&active_weights->key, key},
            {&active_weights->value, value},
        }};
        quantized_matvec_multi(normalized, targets, kernels);
    } else {
        project("attn_q.weight", normalized, packed_qg, active_weights ? &active_weights->query : nullptr);
        project("attn_k.weight", normalized, key, active_weights ? &active_weights->key : nullptr);
        project("attn_v.weight", normalized, value, active_weights ? &active_weights->value : nullptr);
    }
    for (std::size_t h = 0; h < query_heads; ++h) {
        const auto start = packed_qg.data() + 2 * h * head_width;
        std::copy_n(start, head_width, query.data() + h * head_width);
        std::copy_n(start + head_width, head_width, gate.data() + h * head_width);
    }
    normalize_heads_into(query, weight("attn_q_norm.weight", head_width), epsilon, query_rot);
    normalize_heads_into(key, weight("attn_k_norm.weight", head_width), epsilon, key_rot);

    std::array<float, rotary_pairs> cosine{}, sine{};
    float angle = static_cast<float>(position);
    const float step = std::pow(directory.floats.at("qwen35.rope.freq_base"), -1.0f / rotary_pairs);
    for (std::size_t j = 0; j < rotary_pairs; ++j) {
        cosine[j] = std::cos(angle);
        sine[j] = std::sin(angle);
        angle *= step;
    }
    rotate_heads(query_rot, cosine, sine);
    rotate_heads(key_rot, cosine, sine);

    const std::size_t count = position + 1;
    scores.resize(query_heads * count);
    probabilities.resize(query_heads * count);
    std::fill(context.begin(), context.end(), 0.0f);
#ifdef POCKETFORGE_ATTENTION_AVX2
    const bool use_avx2_attn = kernels.q4_q8k && q4_q8k_avx2_available();
#endif
    for (std::size_t h = 0; h < query_heads; ++h) {
        const std::size_t group_offset = (h / (query_heads / kv_heads)) * head_width;
        const float* q_ptr = query_rot.data() + h * head_width;
        float* sc_ptr = scores.data() + h * count;
        float* pr_ptr = probabilities.data() + h * count;
        float* ctx_ptr = context.data() + h * head_width;
        for (std::size_t t = 0; t < count; ++t) {
            const float* k_ptr = (t == position ? key_rot.data() : keys_.data() + t * row_width)
                + group_offset;
            float dot = 0.0f;
#ifdef POCKETFORGE_ATTENTION_AVX2
            if (use_avx2_attn) dot = avx2_dot256(q_ptr, k_ptr);
            else
#endif
            {
                for (std::size_t d = 0; d < head_width; ++d) dot += q_ptr[d] * k_ptr[d];
            }
            sc_ptr[t] = dot * (1.0f / 16.0f);
            if (!std::isfinite(sc_ptr[t])) throw std::runtime_error("non-finite attention score");
        }
        const float maximum = *std::max_element(sc_ptr, sc_ptr + count);
        double total = 0.0;
        for (std::size_t t = 0; t < count; ++t) {
            pr_ptr[t] = std::exp(sc_ptr[t] - maximum);
            total += pr_ptr[t];
        }
        const float inverse_total = static_cast<float>(1.0 / total);
        for (std::size_t t = 0; t < count; ++t) {
            pr_ptr[t] *= inverse_total;
            const float* v_ptr = (t == position ? value.data() : values_.data() + t * row_width)
                + group_offset;
#ifdef POCKETFORGE_ATTENTION_AVX2
            if (use_avx2_attn) avx2_axpy256(pr_ptr[t], v_ptr, ctx_ptr);
            else
#endif
            {
                for (std::size_t d = 0; d < head_width; ++d) ctx_ptr[d] += pr_ptr[t] * v_ptr[d];
            }
        }
    }
    for (std::size_t i = 0; i < query_width; ++i)
        gated[i] = context[i] * (1.0f / (1.0f + std::exp(-gate[i])));
    project("attn_output.weight", gated, projected, active_weights ? &active_weights->output : nullptr);
    for (std::size_t i = 0; i < hidden; ++i) {
        residual[i] += projected[i];
        if (!std::isfinite(residual[i])) throw std::runtime_error("non-finite attention output");
    }
    std::copy(key_rot.begin(), key_rot.end(), pending_key_.begin());
    std::copy(value.begin(), value.end(), pending_value_.begin());
    pending_ = true;
}

void Qwen35Attention::commit() {
    if (!pending_) throw std::logic_error("no attention row to commit");
    commit_pending();
}

void Qwen35Attention::store_pending(std::size_t position) noexcept {
    std::copy(pending_key_.begin(), pending_key_.end(), keys_.data() + position * row_width);
    std::copy(pending_value_.begin(), pending_value_.end(), values_.data() + position * row_width);
}

void Qwen35Attention::commit_pending(std::size_t count) noexcept {
    store_pending(length_ + count - 1);
    length_ += count;
    discard();
}

void Qwen35Attention::reset() noexcept {
    length_ = 0;
    discard();
}
} // namespace pocketforge
