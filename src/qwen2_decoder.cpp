#include "pocketforge/qwen2_decoder.hpp"

#include "pocketforge/dense.hpp"
#include "pocketforge/mapped_file.hpp"
#include "pocketforge/repack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define POCKETFORGE_QWEN2_AVX2 1
#endif

namespace pocketforge {
namespace {

void add_inplace(std::span<float> dst, std::span<const float> src) {
    if (src.empty()) return;
    for (std::size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
}

void residual_add(std::span<float> hidden, std::span<const float> delta) {
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += delta[i];
}

#ifdef POCKETFORGE_QWEN2_AVX2
__attribute__((target("avx2,fma")))
float avx2_dot_f32(const float* a, const float* b, std::size_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t d = 0; d < n; d += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    auto sums = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    sums = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
    sums = _mm_add_ss(sums, _mm_movehdup_ps(sums));
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
void avx2_axpy_f32(float weight, const float* value, float* out, std::size_t n) {
    const __m256 vw = _mm256_set1_ps(weight);
    for (std::size_t d = 0; d < n; d += 8) {
        const __m256 cur = _mm256_loadu_ps(out + d);
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(value + d), cur));
    }
}
#endif

} // namespace

Qwen2Decoder::Qwen2Decoder(std::filesystem::path model, std::size_t capacity,
                           MatvecKernels kernels, std::filesystem::path repacked_path)
    : model_(std::move(model)),
      directory_(read_gguf(model_)),
      cfg_(Qwen2Layout::parse_and_validate(directory_)),
      capacity_(capacity),
      kernels_(kernels) {
    if (capacity_ == 0 || capacity_ > cfg_.context_length)
        throw std::invalid_argument("invalid Qwen2 context capacity");

    directory_.mapped_file = MappedFile::open(model_);
    if (!repacked_path.empty()) {
        directory_.repacked_directory =
            std::make_shared<RepackedDirectory>(open_repacked_r8(repacked_path, directory_));
    }
    directory_.layout_validated = true;

    if (kernels_.workers > 1 || kernels_.placement != WorkerPlacement::os) {
        pool_ = std::make_unique<ThreadPool>(kernels_.workers, kernels_.placement);
        kernels_.pool = pool_.get();
    } else {
        kernels_.pool = nullptr;
    }

    const std::size_t half_head = cfg_.head_dim / 2;
    inv_freq_.resize(half_head);
    for (std::size_t d = 0; d < half_head; ++d) {
        const float exponent = -2.0f * static_cast<float>(d) / static_cast<float>(cfg_.head_dim);
        inv_freq_[d] = std::pow(cfg_.rope_freq_base, exponent);
    }

    token_embd_weights_ = std::make_unique<QuantizedMatrix>(model_, directory_, "token_embd.weight");
    output_norm_ = read_f32_vector(model_, directory_, "output_norm.weight", cfg_.hidden);
    if (cfg_.tied_embeddings) {
        output_weights_ = token_embd_weights_.get();
    } else {
        separate_output_weights_ = std::make_unique<QuantizedMatrix>(model_, directory_, "output.weight");
        output_weights_ = separate_output_weights_.get();
    }

    const std::size_t q_dim = static_cast<std::size_t>(cfg_.n_head) * cfg_.head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_head_kv) * cfg_.head_dim;

    auto read_opt_bias = [&](const std::string& name, std::size_t width) -> std::vector<float> {
        if (directory_.tensors.find(name) == directory_.tensors.end()) return {};
        return read_f32_vector(model_, directory_, name, width);
    };

    layers_.resize(cfg_.layers);
    for (std::uint32_t i = 0; i < cfg_.layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto& l = layers_[i];
        l.attn_norm = read_f32_vector(model_, directory_, p + "attn_norm.weight", cfg_.hidden);
        l.wq = std::make_unique<QuantizedMatrix>(model_, directory_, p + "attn_q.weight");
        l.wk = std::make_unique<QuantizedMatrix>(model_, directory_, p + "attn_k.weight");
        l.wv = std::make_unique<QuantizedMatrix>(model_, directory_, p + "attn_v.weight");
        l.wo = std::make_unique<QuantizedMatrix>(model_, directory_, p + "attn_output.weight");
        l.bq = read_opt_bias(p + "attn_q.bias", q_dim);
        l.bk = read_opt_bias(p + "attn_k.bias", kv_dim);
        l.bv = read_opt_bias(p + "attn_v.bias", kv_dim);
        l.bo = read_opt_bias(p + "attn_output.bias", cfg_.hidden);

        l.ffn_norm = read_f32_vector(model_, directory_, p + "ffn_norm.weight", cfg_.hidden);
        l.ffn_gate = std::make_unique<QuantizedMatrix>(model_, directory_, p + "ffn_gate.weight");
        l.ffn_up = std::make_unique<QuantizedMatrix>(model_, directory_, p + "ffn_up.weight");
        l.ffn_down = std::make_unique<QuantizedMatrix>(model_, directory_, p + "ffn_down.weight");

        l.k_cache.resize(capacity_ * kv_dim);
        l.v_cache.resize(capacity_ * kv_dim);
    }

    step_hidden_.resize(cfg_.hidden);
    step_norm_.resize(cfg_.hidden);
    step_q_.resize(q_dim);
    step_attn_out_.resize(q_dim);
    step_proj_.resize(cfg_.hidden);
    step_gate_.resize(cfg_.intermediate);
    step_up_.resize(cfg_.intermediate);
    step_scores_.resize(capacity_);
}

void Qwen2Decoder::set_workers(std::size_t workers, WorkerPlacement placement) {
    if (workers == 0 || workers > 16) throw std::invalid_argument("worker count must be 1..16");
    if (workers == kernels_.workers && placement == kernels_.placement) return;
    kernels_.workers = workers;
    kernels_.placement = placement;
    if (workers > 1 || placement != WorkerPlacement::os) {
        pool_ = std::make_unique<ThreadPool>(workers, placement);
        kernels_.pool = pool_.get();
    } else {
        kernels_.pool = nullptr;
        pool_.reset();
    }
}

void Qwen2Decoder::validate_tokens(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty()) throw std::invalid_argument("token span cannot be empty");
    if (tokens.size() > capacity_ - length_)
        throw std::out_of_range("tokens exceed remaining Qwen2 context capacity");
    for (const auto id : tokens) {
        if (id >= cfg_.vocabulary) throw std::out_of_range("token ID outside Qwen2 vocabulary");
    }
}

void Qwen2Decoder::apply_rope_neox(std::span<float> vec, std::size_t n_heads, std::size_t pos) const {
    const std::size_t hd = cfg_.head_dim;
    const std::size_t half = hd / 2;
    const float p = static_cast<float>(pos);
    for (std::size_t d = 0; d < half; ++d) {
        const float angle = p * inv_freq_[d];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        for (std::size_t h = 0; h < n_heads; ++h) {
            float* head = vec.data() + h * hd;
            const float x0 = head[d];
            const float x1 = head[d + half];
            head[d] = x0 * c - x1 * s;
            head[d + half] = x0 * s + x1 * c;
        }
    }
}

void Qwen2Decoder::gqa_attention(const Layer& layer, std::size_t pos, std::span<const float> q,
                                 std::span<float> attn_out, std::vector<float>& scores) const {
    const std::size_t hd = cfg_.head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_head_kv) * hd;
    const std::size_t group = cfg_.n_head / cfg_.n_head_kv;
    const std::size_t seq_len = pos + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    if (scores.size() < seq_len) scores.resize(seq_len);

#ifdef POCKETFORGE_QWEN2_AVX2
    const bool use_avx2 = (kernels_.q4 == MatvecKernel::avx2 || kernels_.q6 == MatvecKernel::avx2) &&
                          q4_q8k_avx2_available() && (hd % 8) == 0;
#endif

    for (std::size_t h = 0; h < cfg_.n_head; ++h) {
        const std::size_t kv_h = h / group;
        const float* qh = q.data() + h * hd;
        const float* k_base = layer.k_cache.data() + kv_h * hd;
        const float* v_base = layer.v_cache.data() + kv_h * hd;

        float max_score = -1e30f;
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float* kt = k_base + t * kv_dim;
            float dot = 0.0f;
#ifdef POCKETFORGE_QWEN2_AVX2
            if (use_avx2) {
                dot = avx2_dot_f32(qh, kt, hd);
            } else
#endif
            {
                for (std::size_t d = 0; d < hd; ++d) dot += qh[d] * kt[d];
            }
            const float s = dot * scale;
            scores[t] = s;
            if (s > max_score) max_score = s;
        }

        float sum_exp = 0.0f;
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float w = std::exp(scores[t] - max_score);
            scores[t] = w;
            sum_exp += w;
        }
        const float inv_sum = 1.0f / sum_exp;

        float* oh = attn_out.data() + h * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float w = scores[t] * inv_sum;
            const float* vt = v_base + t * kv_dim;
#ifdef POCKETFORGE_QWEN2_AVX2
            if (use_avx2) {
                avx2_axpy_f32(w, vt, oh, hd);
            } else
#endif
            {
                for (std::size_t d = 0; d < hd; ++d) oh[d] += w * vt[d];
            }
        }
    }
}

std::vector<float> Qwen2Decoder::evaluate_step_internal(std::uint32_t token_id, bool return_logits) {
    const auto emb = read_quantized_tensor_row(model_, directory_, "token_embd.weight", token_id);
    std::copy(emb.begin(), emb.end(), step_hidden_.begin());

    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_head_kv) * cfg_.head_dim;
    const std::size_t pos = length_;

    for (std::uint32_t li = 0; li < cfg_.layers; ++li) {
        auto& l = layers_[li];
        rms_norm_f32(step_hidden_, step_norm_, cfg_.rms_eps);
        multiply_f32(step_norm_, l.attn_norm, step_norm_);

        std::span<float> k_slot(l.k_cache.data() + pos * kv_dim, kv_dim);
        std::span<float> v_slot(l.v_cache.data() + pos * kv_dim, kv_dim);
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 3> qkv_targets{{
            {l.wq.get(), step_q_},
            {l.wk.get(), k_slot},
            {l.wv.get(), v_slot},
        }};
        quantized_matvec_multi(step_norm_, qkv_targets, kernels_);
        add_inplace(step_q_, l.bq);
        add_inplace(k_slot, l.bk);
        add_inplace(v_slot, l.bv);

        apply_rope_neox(step_q_, cfg_.n_head, pos);
        apply_rope_neox(k_slot, cfg_.n_head_kv, pos);

        gqa_attention(l, pos, step_q_, step_attn_out_, step_scores_);
        quantized_matvec(*l.wo, step_attn_out_, step_proj_, kernels_);
        add_inplace(step_proj_, l.bo);
        residual_add(step_hidden_, step_proj_);

        rms_norm_f32(step_hidden_, step_norm_, cfg_.rms_eps);
        multiply_f32(step_norm_, l.ffn_norm, step_norm_);
        const std::array<std::pair<const QuantizedMatrix*, std::span<float>>, 2> ffn_targets{{
            {l.ffn_gate.get(), step_gate_},
            {l.ffn_up.get(), step_up_},
        }};
        quantized_matvec_multi(step_norm_, ffn_targets, kernels_);
        swiglu_f32(step_gate_, step_up_, step_gate_);
        quantized_matvec(*l.ffn_down, step_gate_, step_proj_, kernels_);
        residual_add(step_hidden_, step_proj_);
    }

    std::vector<float> logits;
    if (return_logits) {
        rms_norm_f32(step_hidden_, step_norm_, cfg_.rms_eps);
        multiply_f32(step_norm_, output_norm_, step_norm_);
        logits.resize(cfg_.vocabulary);
        quantized_matvec(*output_weights_, step_norm_, logits, kernels_);
    }
    ++length_;
    return logits;
}

std::vector<float> Qwen2Decoder::step(std::uint32_t token_id) {
    validate_tokens(std::span<const std::uint32_t>{&token_id, 1});
    return evaluate_step_internal(token_id, true);
}

std::vector<std::vector<float>> Qwen2Decoder::evaluate_chunk_internal(
    std::span<const std::uint32_t> tokens, std::size_t logit_rows,
    const std::atomic_bool* cancel) {
    validate_tokens(tokens);
    const std::size_t n = tokens.size();
    const auto cancelled = [&]() {
        return cancel && cancel->load(std::memory_order_relaxed);
    };
    if (cancelled()) return {};

    const std::size_t q_dim = static_cast<std::size_t>(cfg_.n_head) * cfg_.head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_head_kv) * cfg_.head_dim;

    std::vector<std::vector<float>> hidden(n, std::vector<float>(cfg_.hidden));
    for (std::size_t i = 0; i < n; ++i) {
        if (cancelled()) return {};
        const auto emb = read_quantized_tensor_row(model_, directory_, "token_embd.weight", tokens[i]);
        std::copy(emb.begin(), emb.end(), hidden[i].begin());
    }

    std::vector<std::vector<float>> norm_buf(n, std::vector<float>(cfg_.hidden));
    std::vector<std::vector<float>> q_buf(n, std::vector<float>(q_dim));
    std::vector<std::vector<float>> attn_buf(n, std::vector<float>(q_dim));
    std::vector<std::vector<float>> proj_buf(n, std::vector<float>(cfg_.hidden));
    std::vector<std::vector<float>> gate_buf(n, std::vector<float>(cfg_.intermediate));
    std::vector<std::vector<float>> up_buf(n, std::vector<float>(cfg_.intermediate));

    std::vector<std::span<const float>> norm_in(n), attn_in(n), gate_in(n);
    std::vector<std::span<float>> q_out(n), k_out(n), v_out(n), proj_out(n), gate_out(n), up_out(n);
    for (std::size_t i = 0; i < n; ++i) {
        norm_in[i] = norm_buf[i];
        q_out[i] = q_buf[i];
        attn_in[i] = attn_buf[i];
        proj_out[i] = proj_buf[i];
        gate_out[i] = gate_buf[i];
        up_out[i] = up_buf[i];
        gate_in[i] = gate_buf[i];
    }

    std::vector<float> scores(length_ + n);

    for (std::uint32_t li = 0; li < cfg_.layers; ++li) {
        if (cancelled()) return {};
        auto& l = layers_[li];
        for (std::size_t i = 0; i < n; ++i) {
            rms_norm_f32(hidden[i], norm_buf[i], cfg_.rms_eps);
            multiply_f32(norm_buf[i], l.attn_norm, norm_buf[i]);
            k_out[i] = std::span<float>(l.k_cache.data() + (length_ + i) * kv_dim, kv_dim);
            v_out[i] = std::span<float>(l.v_cache.data() + (length_ + i) * kv_dim, kv_dim);
        }

        quantized_matvec_batch(*l.wq, norm_in, q_out, kernels_);
        quantized_matvec_batch(*l.wk, norm_in, k_out, kernels_);
        quantized_matvec_batch(*l.wv, norm_in, v_out, kernels_);
        if (cancelled()) return {};

        for (std::size_t i = 0; i < n; ++i) {
            add_inplace(q_buf[i], l.bq);
            add_inplace(k_out[i], l.bk);
            add_inplace(v_out[i], l.bv);
            apply_rope_neox(q_buf[i], cfg_.n_head, length_ + i);
            apply_rope_neox(k_out[i], cfg_.n_head_kv, length_ + i);
            gqa_attention(l, length_ + i, q_buf[i], attn_buf[i], scores);
        }

        quantized_matvec_batch(*l.wo, attn_in, proj_out, kernels_);
        if (cancelled()) return {};
        for (std::size_t i = 0; i < n; ++i) {
            add_inplace(proj_buf[i], l.bo);
            residual_add(hidden[i], proj_buf[i]);
            rms_norm_f32(hidden[i], norm_buf[i], cfg_.rms_eps);
            multiply_f32(norm_buf[i], l.ffn_norm, norm_buf[i]);
        }

        quantized_matvec_batch(*l.ffn_gate, norm_in, gate_out, kernels_);
        quantized_matvec_batch(*l.ffn_up, norm_in, up_out, kernels_);
        if (cancelled()) return {};
        for (std::size_t i = 0; i < n; ++i)
            swiglu_f32(gate_buf[i], up_buf[i], gate_buf[i]);
        quantized_matvec_batch(*l.ffn_down, gate_in, proj_out, kernels_);
        if (cancelled()) return {};
        for (std::size_t i = 0; i < n; ++i)
            residual_add(hidden[i], proj_buf[i]);
    }

    if (cancelled()) return {};
    std::vector<std::vector<float>> logits(logit_rows);
    if (logit_rows > 0) {
        const std::size_t start = n - logit_rows;
        std::vector<std::span<const float>> logit_in(logit_rows);
        std::vector<std::span<float>> logit_out(logit_rows);
        for (std::size_t i = 0; i < logit_rows; ++i) {
            rms_norm_f32(hidden[start + i], norm_buf[start + i], cfg_.rms_eps);
            multiply_f32(norm_buf[start + i], output_norm_, norm_buf[start + i]);
            logits[i].resize(cfg_.vocabulary);
            logit_in[i] = norm_buf[start + i];
            logit_out[i] = logits[i];
        }
        quantized_matvec_batch(*output_weights_, logit_in, logit_out, kernels_);
    }
    if (cancelled()) return {};
    length_ += n;
    return logits;
}

std::vector<std::vector<float>> Qwen2Decoder::prefill_chunk(
    std::span<const std::uint32_t> tokens, const std::atomic_bool* cancel) {
    if (tokens.empty() || tokens.size() > max_chunk)
        throw std::invalid_argument("chunk size must be between 1 and max_chunk");
    return evaluate_chunk_internal(tokens, tokens.size(), cancel);
}

std::vector<float> Qwen2Decoder::prefill(std::span<const std::uint32_t> tokens,
                                         std::size_t chunk_size,
                                         const std::atomic_bool* cancel) {
    if (chunk_size == 0 || chunk_size > max_chunk)
        throw std::invalid_argument("chunk size must be between 1 and max_chunk");
    validate_tokens(tokens);
    std::vector<float> last_logits;
    for (std::size_t offset = 0; offset < tokens.size(); offset += chunk_size) {
        const std::size_t width = std::min(chunk_size, tokens.size() - offset);
        const std::size_t rows = (offset + width == tokens.size()) ? 1 : 0;
        auto out = evaluate_chunk_internal(tokens.subspan(offset, width), rows, cancel);
        if (cancel && cancel->load(std::memory_order_relaxed)) return {};
        if (rows == 1) {
            if (out.empty()) return {};
            last_logits = std::move(out.back());
        }
    }
    return last_logits;
}

} // namespace pocketforge
