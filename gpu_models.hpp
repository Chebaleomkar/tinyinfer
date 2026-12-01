// GPU versions of Gpt2 and Llama: weights are loaded (and optionally quantized) by the CPU
// classes, uploaded once, and the whole forward pass then runs on the GPU. Only the token
// ids go in and one argmax comes out per step. Included by main.cpp when built with
// -DUSE_CUDA; the kernels are in gpu.cu.
#pragma once
#include "gpu.hpp"

// Device copy of a Weight. int8 goes back to row-major [K, N]: on the GPU, consecutive
// threads read consecutive columns of a row, which is already a coalesced access pattern.
struct GWeight {
    int K = 0, N = 0;
    float* f = nullptr;
    int8_t* q = nullptr;
    float* scale = nullptr;
};

static GWeight upload_weight(const Weight& W) {
    GWeight g;
    g.K = W.K; g.N = W.N;
    if (!W.quantized()) { g.f = gpu::upload(W.f.data(), W.f.size()); return g; }
    std::vector<int8_t> rm((size_t)W.K * W.N);
    for (int k = 0; k < W.K; ++k)
        for (int n = 0; n < W.N; ++n) rm[(size_t)k * W.N + n] = W.q[((size_t)(n / QB) * W.K + k) * QB + n % QB];
    g.q = gpu::upload(rm.data(), rm.size());
    g.scale = gpu::upload(W.scale.data(), (size_t)W.N);
    return g;
}

static void glinear(float* y, const float* x, const GWeight& W, const float* bias, int M) {
    ProfScope ps(M == 1 ? P_MATVEC : P_MATMUL);
    gpu::linear(y, x, W.f, W.q, W.scale, bias, M, W.K, W.N);
}

template <class T> static T* dev(const std::vector<T>& v) { return gpu::upload(v.data(), v.size()); }

class GpuGpt2 {
public:
    size_t proj_bytes = 0;

    void upload(const Gpt2& m) {
        cfg_ = m.cfg;
        proj_bytes = 0;
        const size_t C = cfg_.n_embd;
        wte_ = dev(m.wte_); wpe_ = dev(m.wpe_); lnf_g_ = dev(m.lnf_g_); lnf_b_ = dev(m.lnf_b_);
        for (const Gpt2Layer& L : m.layers_) {
            Layer g;
            g.ln1_g = dev(L.ln1_g); g.ln1_b = dev(L.ln1_b); g.ln2_g = dev(L.ln2_g); g.ln2_b = dev(L.ln2_b);
            g.attn_b = dev(L.attn_b); g.proj_b = dev(L.proj_b); g.fc_b = dev(L.fc_b); g.mlp_proj_b = dev(L.mlp_proj_b);
            g.attn_w = upload_weight(L.attn_w); g.proj_w = upload_weight(L.proj_w);
            g.fc_w = upload_weight(L.fc_w); g.mlp_proj_w = upload_weight(L.mlp_proj_w);
            for (const Weight* w : {&L.attn_w, &L.proj_w, &L.fc_w, &L.mlp_proj_w}) proj_bytes += w->bytes();
            g.k = (float*)gpu::alloc((size_t)cfg_.n_ctx * C * 4);
            g.v = (float*)gpu::alloc((size_t)cfg_.n_ctx * C * 4);
            layers_.push_back(g);
        }
        const size_t S = cfg_.n_ctx;  // activation buffers sized for the longest possible prompt
        x_ = buf(S * C); xn_ = buf(S * C); qkv_ = buf(S * 3 * C); att_ = buf(S * C); tmp_ = buf(S * C);
        h_ = buf(S * 4 * C); logits_ = buf(cfg_.vocab);
        toks_ = (int*)gpu::alloc(S * sizeof(int));
        gpu::sync();
    }

    void reset() { pos_ = 0; }

    int forward(const int* toks, int S) {
        const int C = cfg_.n_embd, H = cfg_.n_head, hd = C / H;
        if (pos_ + S > cfg_.n_ctx) throw std::runtime_error("context overflow");
        gpu::h2d(toks_, toks, S * sizeof(int));
        gpu::embed(x_, toks_, wte_, wpe_, S, C, pos_);
        for (const Layer& L : layers_) {
            gpu::layernorm(xn_, x_, L.ln1_g, L.ln1_b, S, C, cfg_.eps);
            glinear(qkv_, xn_, L.attn_w, L.attn_b, S);
            gpu::copy_rows(L.k + (size_t)pos_ * C, C, qkv_ + C, 3 * C, C, S);
            gpu::copy_rows(L.v + (size_t)pos_ * C, C, qkv_ + 2 * C, 3 * C, C, S);
            gpu::attention(att_, C, qkv_, 3 * C, L.k, L.v, C, S, H, H, hd, pos_);
            glinear(tmp_, att_, L.proj_w, L.proj_b, S);
            gpu::add(x_, tmp_, (size_t)S * C);
            gpu::layernorm(xn_, x_, L.ln2_g, L.ln2_b, S, C, cfg_.eps);
            glinear(h_, xn_, L.fc_w, L.fc_b, S);
            gpu::gelu_new(h_, (size_t)S * 4 * C);
            glinear(tmp_, h_, L.mlp_proj_w, L.mlp_proj_b, S);
            gpu::add(x_, tmp_, (size_t)S * C);
        }
        gpu::layernorm(xn_, x_ + (size_t)(S - 1) * C, lnf_g_, lnf_b_, 1, C, cfg_.eps);
        gpu::lm_head(logits_, xn_, wte_, cfg_.vocab, C);
        pos_ += S;
        return gpu::argmax(logits_, cfg_.vocab);
    }

private:
    struct Layer {
        float *ln1_g, *ln1_b, *ln2_g, *ln2_b, *attn_b, *proj_b, *fc_b, *mlp_proj_b, *k, *v;
        GWeight attn_w, proj_w, fc_w, mlp_proj_w;
    };
    Gpt2Config cfg_;
    float *wte_ = nullptr, *wpe_ = nullptr, *lnf_g_ = nullptr, *lnf_b_ = nullptr;
    std::vector<Layer> layers_;
    float *x_, *xn_, *qkv_, *att_, *tmp_, *h_, *logits_;
    int* toks_ = nullptr;
    int pos_ = 0;
    static float* buf(size_t n) { return (float*)gpu::alloc(n * sizeof(float)); }
};

class GpuLlama {
public:
    size_t proj_bytes = 0;

    // Activation buffers are sized for prompts up to max_prompt tokens (prefill), not the
    // full context, to leave room on a 4 GB card.
    void upload(const Llama& m, int max_prompt) {
        cfg_ = m.cfg;
        max_prompt_ = max_prompt;
        proj_bytes = 0;
        const size_t C = cfg_.dim, qd = (size_t)cfg_.n_head * cfg_.head_dim, kvd = (size_t)cfg_.n_kv_head * cfg_.head_dim;
        embed_ = dev(m.embed_); norm_ = dev(m.norm_);
        head_ = cfg_.tied ? embed_ : dev(m.lm_head_);
        cos_ = dev(m.rope_cos_); sin_ = dev(m.rope_sin_);
        for (const LlamaLayer& L : m.layers_) {
            Layer g;
            g.attn_norm = dev(L.attn_norm); g.ffn_norm = dev(L.ffn_norm);
            g.wq = upload_weight(L.wq); g.wk = upload_weight(L.wk); g.wv = upload_weight(L.wv); g.wo = upload_weight(L.wo);
            g.w_gate = upload_weight(L.w_gate); g.w_up = upload_weight(L.w_up); g.w_down = upload_weight(L.w_down);
            for (const Weight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down}) proj_bytes += w->bytes();
            g.k = (float*)gpu::alloc((size_t)cfg_.n_ctx * kvd * 4);
            g.v = (float*)gpu::alloc((size_t)cfg_.n_ctx * kvd * 4);
            layers_.push_back(g);
        }
        const size_t S = max_prompt, I = cfg_.hidden;
        x_ = buf(S * C); xn_ = buf(S * C); tmp_ = buf(S * C); q_ = buf(S * qd); att_ = buf(S * qd);
        k_ = buf(S * kvd); v_ = buf(S * kvd); g_ = buf(S * I); u_ = buf(S * I); logits_ = buf(cfg_.vocab);
        toks_ = (int*)gpu::alloc(S * sizeof(int));
        gpu::sync();
    }

    void reset() { pos_ = 0; }

    int forward(const int* toks, int S) {
        const int C = cfg_.dim, H = cfg_.n_head, KVH = cfg_.n_kv_head, hd = cfg_.head_dim, I = cfg_.hidden;
        const int qd = H * hd, kvd = KVH * hd;
        if (S > max_prompt_ || pos_ + S > cfg_.n_ctx) throw std::runtime_error("prompt longer than GPU buffers / context");
        gpu::h2d(toks_, toks, S * sizeof(int));
        gpu::embed(x_, toks_, embed_, nullptr, S, C, 0);
        for (const Layer& L : layers_) {
            gpu::rmsnorm(xn_, x_, L.attn_norm, S, C, cfg_.eps);
            glinear(q_, xn_, L.wq, nullptr, S);
            glinear(k_, xn_, L.wk, nullptr, S);
            glinear(v_, xn_, L.wv, nullptr, S);
            gpu::rope(q_, cos_, sin_, S, H, hd, pos_);
            gpu::rope(k_, cos_, sin_, S, KVH, hd, pos_);
            gpu::copy_rows(L.k + (size_t)pos_ * kvd, kvd, k_, kvd, kvd, S);
            gpu::copy_rows(L.v + (size_t)pos_ * kvd, kvd, v_, kvd, kvd, S);
            gpu::attention(att_, qd, q_, qd, L.k, L.v, kvd, S, H, KVH, hd, pos_);
            glinear(tmp_, att_, L.wo, nullptr, S);
            gpu::add(x_, tmp_, (size_t)S * C);
            gpu::rmsnorm(xn_, x_, L.ffn_norm, S, C, cfg_.eps);
            glinear(g_, xn_, L.w_gate, nullptr, S);
            glinear(u_, xn_, L.w_up, nullptr, S);
            gpu::silu_mul(g_, u_, (size_t)S * I);
            glinear(tmp_, g_, L.w_down, nullptr, S);
            gpu::add(x_, tmp_, (size_t)S * C);
        }
        gpu::rmsnorm(xn_, x_ + (size_t)(S - 1) * C, norm_, 1, C, cfg_.eps);
        gpu::lm_head(logits_, xn_, head_, cfg_.vocab, C);
        pos_ += S;
        return gpu::argmax(logits_, cfg_.vocab);
    }

private:
    struct Layer {
        float *attn_norm, *ffn_norm, *k, *v;
        GWeight wq, wk, wv, wo, w_gate, w_up, w_down;
    };
    LlamaConfig cfg_;
    float *embed_ = nullptr, *norm_ = nullptr, *head_ = nullptr, *cos_ = nullptr, *sin_ = nullptr;
    std::vector<Layer> layers_;
    float *x_, *xn_, *tmp_, *q_, *att_, *k_, *v_, *g_, *u_, *logits_;
    int* toks_ = nullptr;
    int pos_ = 0, max_prompt_ = 0;
    static float* buf(size_t n) { return (float*)gpu::alloc(n * sizeof(float)); }
};
