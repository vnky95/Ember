#include "pocketforge/qwen35_deltanet.hpp"

#include "pocketforge/dense.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/qwen35.hpp"
#include "pocketforge/qwen35_decoder.hpp"

#if defined(__GNUC__) && defined(__x86_64__)
#define POCKETFORGE_DELTANET_AVX2
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace pocketforge {
namespace {
constexpr std::size_t width = 128, groups = 16, heads = 32;
constexpr std::size_t qk = groups * width, inner = heads * width, channels = 2 * qk + inner;
constexpr std::size_t taps = 4, retained = taps - 1;
constexpr std::size_t history_size = channels * retained, matrix_size = inner * width;
constexpr auto qkv_name = "attn_qkv.weight";
constexpr auto gate_name = "attn_gate.weight";
constexpr auto output_name = "ssm_out.weight";
constexpr auto alpha_name = "ssm_alpha.weight";
constexpr auto beta_name = "ssm_beta.weight";
}

Qwen35DeltaNet::ProjectionWeights::ProjectionWeights(const std::filesystem::path& model,
    const Directory& directory, const std::string& prefix, bool include_alpha_beta)
    : qkv(model, directory, prefix + qkv_name), gate(model, directory, prefix + gate_name),
      output(model, directory, prefix + output_name) {
    if (include_alpha_beta) {
        alpha = std::make_unique<QuantizedMatrix>(model, directory, prefix + alpha_name);
        beta = std::make_unique<QuantizedMatrix>(model, directory, prefix + beta_name);
    }
}

Qwen35DeltaNet::Qwen35DeltaNet(std::uint32_t layer, std::size_t capacity)
    : layer_(layer), capacity_(capacity) {
    if (layer >= Qwen35Layout::layers || !Qwen35Layout::recurrent(layer))
        throw std::invalid_argument("Qwen3.5 layer does not use Gated DeltaNet");
    if (capacity == 0) throw std::invalid_argument("DeltaNet capacity must be positive");
    history_.resize(history_size);
    matrix_.resize(matrix_size);
    next_history_.resize(history_size);
    next_matrix_.resize(matrix_size);
}

std::uint64_t Qwen35DeltaNet::state_bytes() noexcept {
    return 2 * (history_size + matrix_size) * sizeof(float);
}

std::uint64_t Qwen35DeltaNet::f32_weight_bytes(std::size_t hidden) noexcept {
    return (hidden + 2 * heads + taps * channels + width) * sizeof(float);
}

std::uint64_t Qwen35DeltaNet::projection_weight_bytes(const Directory& directory) const {
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    std::uint64_t bytes = 0;
    for (const auto* name : {qkv_name, gate_name, output_name, alpha_name, beta_name})
        bytes += directory.tensors.at(prefix + name).bytes;
    return bytes;
}

void Qwen35DeltaNet::load_projection_weights(const std::filesystem::path& model, const Directory& directory) {
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    projection_weights_.emplace(model, directory, prefix, true);
}

void Qwen35DeltaNet::load_f32_weights(const std::filesystem::path& model, const Directory& directory) {
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    const auto hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    f32_weights_.emplace(F32Weights{
        read_f32_vector(model, directory, prefix + "attn_norm.weight", hidden),
        read_f32_vector(model, directory, prefix + "ssm_dt.bias", heads),
        read_f32_vector(model, directory, prefix + "ssm_a", heads),
        read_f32_tensor(model, directory, prefix + "ssm_conv1d.weight", {taps, channels}),
        read_f32_vector(model, directory, prefix + "ssm_norm.weight", width),
    });
}

Qwen35DeltaNetTrace Qwen35DeltaNet::evaluate(const std::filesystem::path& model,
    const Directory& directory, std::size_t position, std::span<const float> residual,
    MatvecKernels kernels) {
    if (pending_) throw std::logic_error("commit or discard pending DeltaNet state first");
    if (position != length_ || position >= capacity_)
        throw std::out_of_range("DeltaNet position must equal committed length and fit the context");
    return evaluate_row(model, directory, residual, kernels, history_, matrix_,
                        projection_weights_ ? &*projection_weights_ : nullptr);
}

void Qwen35DeltaNet::stage_chunk(const std::filesystem::path& model, const Directory& directory,
    std::span<std::vector<float>> rows, MatvecKernels kernels, bool cache_alpha_beta) {
    if (pending_ || rows.empty() || rows.size() > capacity_ - length_)
        throw std::logic_error("invalid DeltaNet chunk");
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    std::optional<ProjectionWeights> scratch_weights;
    if (!projection_weights_) scratch_weights.emplace(model, directory, prefix, cache_alpha_beta);
    const auto& weights = projection_weights_ ? *projection_weights_ : *scratch_weights;
    // Only this layer needs a scratch bank. Keep the committed bank intact
    // and always leave the final state in next_history_ and next_matrix_.
    thread_local std::vector<float> history, matrix;
    history.resize(history_size);
    matrix.resize(matrix_size);
    const auto advance_row = [&](std::vector<float>& row, Qwen35DeltaNetTrace trace = {}, bool skip_output = false) {
        if (!pending_) {
            auto res = evaluate_row(model, directory, row, kernels, history_, matrix_, &weights,
                                    std::move(trace), skip_output);
            if (!skip_output) row = std::move(res.output);
            return res;
        }
        history.swap(next_history_);
        matrix.swap(next_matrix_);
        discard();
        auto res = evaluate_row(model, directory, row, kernels, history, matrix, &weights,
                                std::move(trace), skip_output);
        if (!skip_output) row = std::move(res.output);
        return res;
    };

    if (kernels.q4_q8k && kernels.q5_q8k && kernels.q6_q8k &&
        rows.size() >= 2 && q4_q8k_avx2_available()) {
        const auto epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
        const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
        const std::size_t n = rows.size();
        thread_local std::vector<Qwen35DeltaNetTrace> traces;
        traces.assign(n, {});
        thread_local std::vector<float> norm_scratch;
        const std::span<const float> norm_weight = f32_weights_
            ? std::span<const float>(f32_weights_->input_norm)
            : read_f32_span(model, directory, prefix + "attn_norm.weight", {hidden}, norm_scratch);
        std::vector<std::span<const float>> norm_in(n);
        std::vector<std::span<float>> qkv_out(n), gate_out(n), alpha_out(n), beta_out(n);
        for (std::size_t i = 0; i < n; ++i) {
            traces[i].normalized.resize(hidden);
            rms_norm_f32(rows[i], traces[i].normalized, epsilon);
            multiply_f32(traces[i].normalized, norm_weight, traces[i].normalized);
            traces[i].raw_qkv.resize(channels);
            traces[i].z.resize(inner);
            traces[i].alpha.resize(heads);
            traces[i].beta_logits.resize(heads);
            norm_in[i] = traces[i].normalized;
            qkv_out[i] = traces[i].raw_qkv;
            gate_out[i] = traces[i].z;
            alpha_out[i] = traces[i].alpha;
            beta_out[i] = traces[i].beta_logits;
        }
        if (weights.alpha && weights.beta) {
            const std::array<std::pair<const QuantizedMatrix*, std::span<const std::span<float>>>, 4> targets{{
                {&weights.qkv, qkv_out},
                {&weights.gate, gate_out},
                {weights.alpha.get(), alpha_out},
                {weights.beta.get(), beta_out},
            }};
            quantized_matvec_batch_multi(norm_in, targets, kernels);
        } else {
            quantized_matvec_batch(weights.qkv, norm_in, qkv_out, kernels);
            quantized_matvec_batch(weights.gate, norm_in, gate_out, kernels);
            if (weights.alpha) quantized_matvec_batch(*weights.alpha, norm_in, alpha_out, kernels);
            if (weights.beta) quantized_matvec_batch(*weights.beta, norm_in, beta_out, kernels);
        }
        std::vector<std::span<const float>> gated_in(n);
        std::vector<std::span<float>> proj_out(n);
        for (std::size_t i = 0; i < n; ++i) {
            traces[i] = advance_row(rows[i], std::move(traces[i]), true);
            traces[i].projected.resize(hidden);
            gated_in[i] = traces[i].gated;
            proj_out[i] = traces[i].projected;
        }
        quantized_matvec_batch(weights.output, gated_in, proj_out, kernels);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < hidden; ++j) {
                rows[i][j] += traces[i].projected[j];
                if (!std::isfinite(rows[i][j])) throw std::runtime_error("non-finite DeltaNet output");
            }
        }
        return;
    }
    if (kernels.pair_prefill_qkv_q5 &&
        kernels.q5 == MatvecKernel::avx2 && matvec_avx2_available()) {
        const auto epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
        while (rows.size() >= 2) {
            std::array<Qwen35DeltaNetTrace, 2> traces;
            for (std::size_t i = 0; i < traces.size(); ++i) {
                traces[i].normalized = normalize_input(model, directory, prefix, rows[i], epsilon);
                traces[i].raw_qkv.resize(channels);
            }
            quantized_matvec_pair(weights.qkv, {traces[0].normalized, traces[1].normalized},
                                  {traces[0].raw_qkv, traces[1].raw_qkv}, kernels);
            // The QKV projections are independent. Convolution and recurrence consume them in token order.
            advance_row(rows[0], std::move(traces[0]));
            advance_row(rows[1], std::move(traces[1]));
            rows = rows.subspan(2);
        }
    }
    for (auto& row : rows) advance_row(row);
}

std::vector<float> Qwen35DeltaNet::normalize_input(const std::filesystem::path& model,
    const Directory& directory, const std::string& prefix,
    std::span<const float> residual, float epsilon) const {
    const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    if (residual.size() != hidden)
        throw std::invalid_argument("invalid DeltaNet residual width");
    std::vector<float> normalized(hidden);
    rms_norm_f32(residual, normalized, epsilon);
    if (f32_weights_) {
        multiply_f32(normalized, f32_weights_->input_norm, normalized);
    } else {
        std::vector<float> scratch;
        const auto weights = read_f32_span(model, directory, prefix + "attn_norm.weight", {normalized.size()}, scratch);
        multiply_f32(normalized, weights, normalized);
    }
    return normalized;
}

#ifdef POCKETFORGE_DELTANET_AVX2
namespace {
__attribute__((target("avx2,fma")))
void avx2_deltanet_recurrence_range(
    std::span<const float> matrix, float* next_matrix,
    std::span<const float> query, std::span<const float> key,
    std::span<const float> activated, std::span<const float> decay,
    std::span<const float> beta, float scale,
    std::vector<float>& pred_out, std::vector<float>& delta_out, std::vector<float>& core_out,
    std::size_t h_begin, std::size_t h_end) {
    for (std::size_t h = h_begin; h < h_end; ++h) {
        const auto group = (h % groups) * width;
        const float* q = query.data() + group;
        const float* k = key.data() + group;
        const __m256 vdecay = _mm256_set1_ps(decay[h]);
        const float b = beta[h];
        for (std::size_t j = 0; j < width; ++j) {
            const auto value_index = h * width + j;
            const float* old = matrix.data() + value_index * width;
            float* next = next_matrix + value_index * width;
            __m256 vpred = _mm256_setzero_ps();
            for (std::size_t i = 0; i < width; i += 8) {
                const __m256 vn = _mm256_mul_ps(_mm256_loadu_ps(old + i), vdecay);
                _mm256_storeu_ps(next + i, vn);
                vpred = _mm256_fmadd_ps(vn, _mm256_loadu_ps(k + i), vpred);
            }
            auto ps = _mm_add_ps(_mm256_castps256_ps128(vpred), _mm256_extractf128_ps(vpred, 1));
            ps = _mm_add_ps(ps, _mm_movehl_ps(ps, ps));
            ps = _mm_add_ss(ps, _mm_movehdup_ps(ps));
            const float prediction = _mm_cvtss_f32(ps);
            const float delta = (activated[2 * qk + value_index] - prediction) * b;
            pred_out[value_index] = prediction;
            delta_out[value_index] = delta;
            const __m256 vdelta = _mm256_set1_ps(delta);
            __m256 vout = _mm256_setzero_ps();
            for (std::size_t i = 0; i < width; i += 8) {
                const __m256 vn = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + i), _mm256_loadu_ps(next + i));
                _mm256_storeu_ps(next + i, vn);
                vout = _mm256_fmadd_ps(vn, _mm256_loadu_ps(q + i), vout);
            }
            auto os = _mm_add_ps(_mm256_castps256_ps128(vout), _mm256_extractf128_ps(vout, 1));
            os = _mm_add_ps(os, _mm_movehl_ps(os, os));
            os = _mm_add_ss(os, _mm_movehdup_ps(os));
            core_out[value_index] = _mm_cvtss_f32(os) * scale;
        }
    }
}

__attribute__((target("avx2,fma")))
void avx2_deltanet_recurrence(
    std::span<const float> matrix, float* next_matrix,
    std::span<const float> query, std::span<const float> key,
    std::span<const float> activated, std::span<const float> decay,
    std::span<const float> beta, float scale,
    std::vector<float>& pred_out, std::vector<float>& delta_out, std::vector<float>& core_out,
    ThreadPool* pool = nullptr) {
    if (pool && pool->worker_count() > 1 && matrix.data() != next_matrix) {
        pool->parallel_for([&](std::size_t id, std::size_t count) {
            const std::size_t h_begin = (heads * id) / count;
            const std::size_t h_end = (heads * (id + 1)) / count;
            avx2_deltanet_recurrence_range(matrix, next_matrix, query, key, activated, decay,
                                           beta, scale, pred_out, delta_out, core_out, h_begin, h_end);
        });
        return;
    }
    avx2_deltanet_recurrence_range(matrix, next_matrix, query, key, activated, decay,
                                   beta, scale, pred_out, delta_out, core_out, 0, heads);
}
} // namespace
#endif

Qwen35DeltaNetTrace Qwen35DeltaNet::evaluate_row(const std::filesystem::path& model,
    const Directory& directory, std::span<const float> residual, MatvecKernels kernels,
    std::span<const float> history, std::span<const float> matrix, const ProjectionWeights* projection_weights,
    Qwen35DeltaNetTrace trace, bool skip_output_projection) {
    if (!directory.layout_validated) Qwen35Layout::validate(directory);
    const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    if (residual.size() != hidden) throw std::invalid_argument("invalid DeltaNet residual width");
    if (capacity_ > directory.integers.at("qwen35.context_length"))
        throw std::invalid_argument("DeltaNet capacity exceeds model context");
    const auto prefix = "blk." + std::to_string(layer_) + ".";
    const auto epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
    F32Weights scratch;
    const auto gain = [&](const char* name, std::size_t count,
                          std::vector<float> F32Weights::* member) -> std::span<const float> {
        if (f32_weights_) return (*f32_weights_).*member;
        return read_f32_span(model, directory, prefix + name, {count}, scratch.*member);
    };
    const auto project = [&](const char* name, std::span<const float> input, std::size_t count,
                             const QuantizedMatrix* weights = nullptr) {
        std::vector<float> output(count);
        if (weights)
            quantized_matvec(*weights, input, output, kernels);
        else
            quantized_matvec(model, directory, prefix + name, input, output, kernels);
        return output;
    };

    if (trace.normalized.empty())
        trace.normalized = normalize_input(model, directory, prefix, residual, epsilon);
    if (trace.raw_qkv.empty() && trace.z.empty() && trace.alpha.empty() && trace.beta_logits.empty() &&
        projection_weights && projection_weights->alpha && projection_weights->beta &&
        kernels.q4_q8k && kernels.q5_q8k && kernels.q4 == MatvecKernel::avx2 && kernels.q5 == MatvecKernel::avx2 &&
        q4_q8k_avx2_available()) {
        trace.raw_qkv.resize(channels);
        trace.z.resize(inner);
        trace.alpha.resize(heads);
        trace.beta_logits.resize(heads);
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 4> targets{{
            {&projection_weights->qkv, trace.raw_qkv},
            {&projection_weights->gate, trace.z},
            {projection_weights->alpha.get(), trace.alpha},
            {projection_weights->beta.get(), trace.beta_logits},
        }};
        quantized_matvec_multi(trace.normalized, targets, kernels);
    } else {
        if (trace.raw_qkv.empty())
            trace.raw_qkv = project(qkv_name, trace.normalized, channels,
                                    projection_weights ? &projection_weights->qkv : nullptr);
        if (trace.z.empty())
            trace.z = project(gate_name, trace.normalized, inner,
                              projection_weights ? &projection_weights->gate : nullptr);
        if (trace.alpha.empty())
            trace.alpha = project(alpha_name, trace.normalized, heads,
                                  projection_weights && projection_weights->alpha ? projection_weights->alpha.get() : nullptr);
        if (trace.beta_logits.empty())
            trace.beta_logits = project(beta_name, trace.normalized, heads,
                                        projection_weights && projection_weights->beta ? projection_weights->beta.get() : nullptr);
    }
    const auto dt = gain("ssm_dt.bias", heads, &F32Weights::dt_bias);
    const auto a = gain("ssm_a", heads, &F32Weights::decay);
    trace.beta.resize(heads);
    trace.log_decay.resize(heads);
    trace.decay.resize(heads);
    for (std::size_t h = 0; h < heads; ++h) {
        trace.beta[h] = 1.0f / (1.0f + std::exp(-trace.beta_logits[h]));
        const float x = trace.alpha[h] + dt[h];
        const float softplus = x > 20.0f ? x : std::log1p(std::exp(x));
        trace.log_decay[h] = a[h] * softplus;
        trace.decay[h] = std::exp(trace.log_decay[h]);
    }

    const std::span<const float> conv_weights = f32_weights_
        ? std::span<const float>(f32_weights_->convolution)
        : read_f32_span(model, directory, prefix + "ssm_conv1d.weight", {taps, channels}, scratch.convolution);
    trace.convolution.resize(channels);
    trace.activated.resize(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        const float* old = history.data() + c * retained;
        float* next = next_history_.data() + c * retained;
        const float* kernel = conv_weights.data() + c * taps;
        float sum = 0.0f;
        for (std::size_t age = 0; age < retained; ++age) sum += old[age] * kernel[age];
        sum += trace.raw_qkv[c] * kernel[retained];
        trace.convolution[c] = sum;
        std::copy_n(old + 1, retained - 1, next);
        next[retained - 1] = trace.raw_qkv[c];
    }
    silu_f32(trace.convolution, trace.activated);

    const float scale = 1.0f / std::sqrt(static_cast<float>(width));
    trace.query.resize(qk);
    trace.key.resize(qk);
    const auto activated = std::span<const float>(trace.activated);
    for (std::size_t offset = 0; offset < qk; offset += width) {
        auto q = std::span<float>(trace.query).subspan(offset, width);
        auto k = std::span<float>(trace.key).subspan(offset, width);
        rms_norm_f32(activated.subspan(offset, width), q, epsilon / width);
        rms_norm_f32(activated.subspan(qk + offset, width), k, epsilon / width);
        for (float& x : q) x *= scale;
        for (float& x : k) x *= scale;
    }

    trace.prediction.resize(inner);
    trace.delta.resize(inner);
    trace.core.resize(inner);
    const auto recurrence_start = std::chrono::steady_clock::now();
    bool used_avx2_recurrence = false;
#ifdef POCKETFORGE_DELTANET_AVX2
    if ((kernels.q4_q8k || kernels.q5_q8k || kernels.q6_q8k) && q4_q8k_avx2_available()) {
        avx2_deltanet_recurrence(matrix, next_matrix_.data(), trace.query, trace.key,
                                 trace.activated, trace.decay, trace.beta, scale,
                                 trace.prediction, trace.delta, trace.core,
                                 kernels.workers > 1 ? kernels.pool : nullptr);
        used_avx2_recurrence = true;
    }
#endif
    if (!used_avx2_recurrence) {
        for (std::size_t h = 0; h < heads; ++h) {
            const auto group = (h % groups) * width;
            const float* q = trace.query.data() + group;
            const float* k = trace.key.data() + group;
            for (std::size_t j = 0; j < width; ++j) {
                const auto value_index = h * width + j;
                const float* old = matrix.data() + value_index * width;
                float* next = next_matrix_.data() + value_index * width;
                float prediction = 0.0f;
                for (std::size_t i = 0; i < width; ++i) {
                    next[i] = old[i] * trace.decay[h];
                    prediction += next[i] * k[i];
                }
                const float delta = (trace.activated[2 * qk + value_index] - prediction) * trace.beta[h];
                trace.prediction[value_index] = prediction;
                trace.delta[value_index] = delta;
                float output = 0.0f;
                for (std::size_t i = 0; i < width; ++i) {
                    next[i] += delta * k[i];
                    output += next[i] * q[i];
                }
                trace.core[value_index] = output * scale;
            }
        }
    }
    const auto norm_weight = gain("ssm_norm.weight", width, &F32Weights::output_norm);
    trace.output_norm.resize(inner);
    trace.gated.resize(inner);
    for (std::size_t offset = 0; offset < inner; offset += width) {
        auto output = std::span<float>(trace.output_norm).subspan(offset, width);
        rms_norm_f32(std::span<const float>(trace.core).subspan(offset, width), output, epsilon);
        multiply_f32(output, norm_weight, output);
    }
    record_deltanet_recurrence_time(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - recurrence_start).count()));
    swiglu_f32(trace.z, trace.output_norm, trace.gated);
    if (skip_output_projection) {
        pending_ = true;
        return trace;
    }
    trace.projected = project(output_name, trace.gated, hidden,
                              projection_weights ? &projection_weights->output : nullptr);
    trace.output.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) {
        trace.output[i] = residual[i] + trace.projected[i];
        if (!std::isfinite(trace.output[i])) throw std::runtime_error("non-finite DeltaNet output");
    }
    pending_ = true;
    return trace;
}

void Qwen35DeltaNet::evaluate_step(const std::filesystem::path& model, const Directory& directory,
    std::size_t position, std::span<float> residual, MatvecKernels kernels) {
    if (pending_) throw std::logic_error("commit or discard pending DeltaNet state first");
    if (position != length_ || position >= capacity_)
        throw std::out_of_range("DeltaNet position must equal committed length and fit the context");
    if (!directory.layout_validated) Qwen35Layout::validate(directory);
    const std::size_t hidden = static_cast<std::size_t>(directory.integers.at("qwen35.embedding_length"));
    if (residual.size() != hidden) throw std::invalid_argument("invalid DeltaNet residual width");
    if (capacity_ > directory.integers.at("qwen35.context_length"))
        throw std::invalid_argument("DeltaNet capacity exceeds model context");

    const auto prefix = "blk." + std::to_string(layer_) + ".";
    const auto epsilon = directory.floats.at("qwen35.attention.layer_norm_rms_epsilon");
    const ProjectionWeights* weights = projection_weights_ ? &*projection_weights_ : nullptr;
    thread_local F32Weights scratch;
    thread_local std::vector<float> normalized, raw_qkv(channels), z(inner);
    thread_local std::vector<float> alpha(heads), beta_logits(heads), beta(heads), decay(heads);
    thread_local std::vector<float> convolution(channels), activated(channels);
    thread_local std::vector<float> query(qk), key(qk), prediction(inner), delta(inner), core(inner);
    thread_local std::vector<float> output_norm(inner), gated(inner), projected;
    normalized.resize(hidden);
    projected.resize(hidden);

    const auto gain = [&](const char* name, std::size_t count,
                          std::vector<float> F32Weights::* member) -> std::span<const float> {
        if (f32_weights_) return (*f32_weights_).*member;
        return read_f32_span(model, directory, prefix + name, {count}, scratch.*member);
    };
    const auto project = [&](const char* name, std::span<const float> input,
                             std::span<float> output, const QuantizedMatrix* w) {
        if (w) quantized_matvec(*w, input, output, kernels);
        else quantized_matvec(model, directory, prefix + name, input, output, kernels);
    };

    rms_norm_f32(residual, normalized, epsilon);
    multiply_f32(normalized, gain("attn_norm.weight", hidden, &F32Weights::input_norm), normalized);

    if (weights && weights->alpha && weights->beta &&
        kernels.q4_q8k && kernels.q5_q8k && kernels.q4 == MatvecKernel::avx2 && kernels.q5 == MatvecKernel::avx2 &&
        q4_q8k_avx2_available()) {
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 4> targets{{
            {&weights->qkv, raw_qkv},
            {&weights->gate, z},
            {weights->alpha.get(), alpha},
            {weights->beta.get(), beta_logits},
        }};
        quantized_matvec_multi(normalized, targets, kernels);
    } else {
        project(qkv_name, normalized, raw_qkv, weights ? &weights->qkv : nullptr);
        project(gate_name, normalized, z, weights ? &weights->gate : nullptr);
        project(alpha_name, normalized, alpha, weights && weights->alpha ? weights->alpha.get() : nullptr);
        project(beta_name, normalized, beta_logits, weights && weights->beta ? weights->beta.get() : nullptr);
    }

    const auto dt = gain("ssm_dt.bias", heads, &F32Weights::dt_bias);
    const auto a = gain("ssm_a", heads, &F32Weights::decay);
    for (std::size_t h = 0; h < heads; ++h) {
        beta[h] = 1.0f / (1.0f + std::exp(-beta_logits[h]));
        const float x = alpha[h] + dt[h];
        const float softplus = x > 20.0f ? x : std::log1p(std::exp(x));
        decay[h] = std::exp(a[h] * softplus);
    }

    const std::span<const float> conv_weights = f32_weights_
        ? std::span<const float>(f32_weights_->convolution)
        : read_f32_span(model, directory, prefix + "ssm_conv1d.weight", {taps, channels}, scratch.convolution);
    for (std::size_t c = 0; c < channels; ++c) {
        const float* old = history_.data() + c * retained;
        float* next = next_history_.data() + c * retained;
        const float* kernel = conv_weights.data() + c * taps;
        float sum = 0.0f;
        for (std::size_t age = 0; age < retained; ++age) sum += old[age] * kernel[age];
        sum += raw_qkv[c] * kernel[retained];
        convolution[c] = sum;
        std::copy_n(old + 1, retained - 1, next);
        next[retained - 1] = raw_qkv[c];
    }
    silu_f32(convolution, activated);

    const float scale = 1.0f / std::sqrt(static_cast<float>(width));
    const std::span<const float> act_span(activated);
    for (std::size_t offset = 0; offset < qk; offset += width) {
        auto q = std::span<float>(query).subspan(offset, width);
        auto k = std::span<float>(key).subspan(offset, width);
        rms_norm_f32(act_span.subspan(offset, width), q, epsilon / width);
        rms_norm_f32(act_span.subspan(qk + offset, width), k, epsilon / width);
        for (float& x : q) x *= scale;
        for (float& x : k) x *= scale;
    }

    const auto recurrence_start = std::chrono::steady_clock::now();
    bool used_avx2_recurrence = false;
#ifdef POCKETFORGE_DELTANET_AVX2
    if ((kernels.q4_q8k || kernels.q5_q8k || kernels.q6_q8k) && q4_q8k_avx2_available()) {
        avx2_deltanet_recurrence(matrix_, next_matrix_.data(), query, key,
                                 activated, decay, beta, scale,
                                 prediction, delta, core);
        used_avx2_recurrence = true;
    }
#endif
    if (!used_avx2_recurrence) {
        for (std::size_t h = 0; h < heads; ++h) {
            const auto group = (h % groups) * width;
            const float* q = query.data() + group;
            const float* k = key.data() + group;
            for (std::size_t j = 0; j < width; ++j) {
                const auto value_index = h * width + j;
                const float* old = matrix_.data() + value_index * width;
                float* next = next_matrix_.data() + value_index * width;
                float pred = 0.0f;
                for (std::size_t i = 0; i < width; ++i) {
                    next[i] = old[i] * decay[h];
                    pred += next[i] * k[i];
                }
                const float d = (activated[2 * qk + value_index] - pred) * beta[h];
                float out = 0.0f;
                for (std::size_t i = 0; i < width; ++i) {
                    next[i] += d * k[i];
                    out += next[i] * q[i];
                }
                core[value_index] = out * scale;
            }
        }
    }
    const auto norm_weight = gain("ssm_norm.weight", width, &F32Weights::output_norm);
    for (std::size_t offset = 0; offset < inner; offset += width) {
        auto out = std::span<float>(output_norm).subspan(offset, width);
        rms_norm_f32(std::span<const float>(core).subspan(offset, width), out, epsilon);
        multiply_f32(out, norm_weight, out);
    }
    record_deltanet_recurrence_time(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - recurrence_start).count()));
    swiglu_f32(z, output_norm, gated);
    project(output_name, gated, projected, weights ? &weights->output : nullptr);
    for (std::size_t i = 0; i < hidden; ++i) {
        residual[i] += projected[i];
        if (!std::isfinite(residual[i])) throw std::runtime_error("non-finite DeltaNet output");
    }
    pending_ = true;
}

void Qwen35DeltaNet::commit() {
    if (!pending_) throw std::logic_error("no pending DeltaNet state to commit");
    commit_pending();
}

void Qwen35DeltaNet::commit_pending(std::size_t count) noexcept {
    history_.swap(next_history_);
    matrix_.swap(next_matrix_);
    length_ += count;
    discard();
}

void Qwen35DeltaNet::reset() noexcept {
    std::fill(history_.begin(), history_.end(), 0.0f);
    std::fill(matrix_.begin(), matrix_.end(), 0.0f);
    length_ = 0;
    discard();
}

std::span<const float> Qwen35DeltaNet::pending_history() const noexcept {
    return pending_ ? std::span<const float>(next_history_) : std::span<const float>();
}

std::span<const float> Qwen35DeltaNet::pending_matrix() const noexcept {
    return pending_ ? std::span<const float>(next_matrix_) : std::span<const float>();
}
} // namespace pocketforge
