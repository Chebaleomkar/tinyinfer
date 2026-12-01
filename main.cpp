// Zero-dependency GPT-2 inference engine (C++17 standard library only).
// fp32, single thread, per-layer KV cache, greedy decoding.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
#include "tokenizer.hpp"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Resident set size from /proc (Linux). Returns MB.
static double rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmRSS:", 0) == 0) return std::stod(line.substr(6)) / 1024.0;
    return -1;
}

// ---------------------------------------------------------------- safetensors
struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string& path) : f_(path, std::ios::binary) {
        if (!f_) throw std::runtime_error("cannot open " + path);
        uint64_t hlen = 0;
        f_.read(reinterpret_cast<char*>(&hlen), 8);
        std::string hdr(hlen, '\0');
        f_.read(&hdr[0], (std::streamsize)hlen);
        data_off_ = 8 + hlen;
        json::Value h = json::parse(hdr);
        for (auto& kv : h.obj) {
            if (kv.first == "__metadata__") continue;
            TensorInfo t;
            t.dtype = kv.second["dtype"].str;
            for (auto& d : kv.second["shape"].arr) t.shape.push_back(d.as_int());
            t.begin = (uint64_t)kv.second["data_offsets"][0].as_int();
            t.end = (uint64_t)kv.second["data_offsets"][1].as_int();
            tensors_[kv.first] = t;
        }
    }
    bool has(const std::string& n) const { return tensors_.count(n) > 0; }
    const TensorInfo& info(const std::string& n) const {
        auto it = tensors_.find(n);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }
    // Reads one tensor and converts it to fp32 (supports F32, F16, BF16).
    std::vector<float> load(const std::string& n) {
        const TensorInfo& t = info(n);
        std::vector<char> raw(t.end - t.begin);
        f_.seekg((std::streamoff)(data_off_ + t.begin));
        f_.read(raw.data(), (std::streamsize)raw.size());
        std::vector<float> out((size_t)t.numel());
        if (t.dtype == "F32") {
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (t.dtype == "BF16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < out.size(); ++i) { uint32_t u = (uint32_t)p[i] << 16; std::memcpy(&out[i], &u, 4); }
        } else if (t.dtype == "F16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < out.size(); ++i) out[i] = half_to_float(p[i]);
        } else {
            throw std::runtime_error("unsupported dtype " + t.dtype + " for " + n);
        }
        return out;
    }

private:
    std::ifstream f_;
    uint64_t data_off_ = 0;
    std::map<std::string, TensorInfo> tensors_;

    static float half_to_float(uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF, u;
        if (e == 0) {
            if (m == 0) u = s;
            else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3FF; u = s | ((e + 112) << 23) | (m << 13); }
        } else if (e == 31) u = s | 0x7F800000 | (m << 13);
        else u = s | ((e + 112) << 23) | (m << 13);
        float f; std::memcpy(&f, &u, 4); return f;
    }
};

// ---------------------------------------------------------------- kernels
// C[M,N] = A[M,K] @ B[K,N] (+ bias[N]). Naive m-k-n loop: every row of A streams all of B.
static void matmul(float* C, const float* A, const float* B, const float* bias, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        float* c = C + (size_t)m * N;
        if (bias) std::memcpy(c, bias, sizeof(float) * N);
        else std::memset(c, 0, sizeof(float) * N);
        const float* a = A + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            const float av = a[k];
            const float* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += av * b[n];
        }
    }
}

// y[N] = x[K] @ W[K,N] (+ bias). Matvec used for decode (S = 1).
static void linear_vec(float* y, const float* x, const float* W, const float* bias, int K, int N) {
    matmul(y, x, W, bias, 1, K, N);
}

static void linear(float* C, const float* A, const float* W, const float* bias, int M, int K, int N) {
    if (M == 1) linear_vec(C, A, W, bias, K, N);
    else matmul(C, A, W, bias, M, K, N);
}

static void layernorm(float* out, const float* x, const float* g, const float* b, int M, int C, float eps = 1e-5f) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * C;
        float* o = out + (size_t)m * C;
        float mean = 0;
        for (int i = 0; i < C; ++i) mean += xr[i];
        mean /= C;
        float var = 0;
        for (int i = 0; i < C; ++i) { float d = xr[i] - mean; var += d * d; }
        var /= C;
        const float inv = 1.0f / std::sqrt(var + eps);
        for (int i = 0; i < C; ++i) o[i] = (xr[i] - mean) * inv * g[i] + b[i];
    }
}

static void gelu_new(float* x, size_t n) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
}

static int argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

// ---------------------------------------------------------------- debug tracing
// DEBUG_LAYER=<idx|all>: print hidden state of the last position after each block.
// DEBUG_ATTN=<layer>:    print head-0 attention probabilities of the last position.
static int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v) return def;
    if (std::string(v) == "all") return -1;
    return std::atoi(v);
}

static void dump_vec(const char* tag, int layer, const float* v, int n) {
    double sum = 0, sq = 0;
    for (int i = 0; i < n; ++i) { sum += v[i]; sq += (double)v[i] * v[i]; }
    std::fprintf(stderr, "%s %d sum=%.6f l2=%.6f first=[", tag, layer, sum, std::sqrt(sq));
    for (int i = 0; i < std::min(n, 6); ++i) std::fprintf(stderr, "%s%.6f", i ? ", " : "", v[i]);
    std::fprintf(stderr, "]\n");
}

// ---------------------------------------------------------------- GPT-2
struct Gpt2Config {
    int n_layer = 0, n_head = 0, n_embd = 0, n_ctx = 0, vocab = 0;
    float eps = 1e-5f;
};

struct Gpt2Layer {
    std::vector<float> ln1_g, ln1_b, attn_w, attn_b, proj_w, proj_b;
    std::vector<float> ln2_g, ln2_b, fc_w, fc_b, mlp_proj_w, mlp_proj_b;
    std::vector<float> k_cache, v_cache;  // [n_ctx, n_embd]
};

class Gpt2 {
public:
    Gpt2Config cfg;

    void load(const std::string& dir) {
        std::ifstream cf(dir + "/config.json");
        if (!cf) throw std::runtime_error("cannot open config.json");
        std::stringstream ss; ss << cf.rdbuf();
        json::Value c = json::parse(ss.str());
        cfg.n_layer = (int)c["n_layer"].as_int();
        cfg.n_head = (int)c["n_head"].as_int();
        cfg.n_embd = (int)c["n_embd"].as_int();
        cfg.n_ctx = (int)c["n_positions"].as_int();
        cfg.vocab = (int)c["vocab_size"].as_int();
        if (c.has("layer_norm_epsilon")) cfg.eps = (float)c["layer_norm_epsilon"].as_num();

        SafeTensors st(dir + "/model.safetensors");
        std::string pre = st.has("wte.weight") ? "" : "transformer.";
        wte_ = st.load(pre + "wte.weight");
        wpe_ = st.load(pre + "wpe.weight");
        lnf_g_ = st.load(pre + "ln_f.weight");
        lnf_b_ = st.load(pre + "ln_f.bias");
        layers_.resize(cfg.n_layer);
        for (int l = 0; l < cfg.n_layer; ++l) {
            std::string p = pre + "h." + std::to_string(l) + ".";
            Gpt2Layer& L = layers_[l];
            L.ln1_g = st.load(p + "ln_1.weight");        L.ln1_b = st.load(p + "ln_1.bias");
            L.attn_w = st.load(p + "attn.c_attn.weight"); L.attn_b = st.load(p + "attn.c_attn.bias");
            L.proj_w = st.load(p + "attn.c_proj.weight"); L.proj_b = st.load(p + "attn.c_proj.bias");
            L.ln2_g = st.load(p + "ln_2.weight");        L.ln2_b = st.load(p + "ln_2.bias");
            L.fc_w = st.load(p + "mlp.c_fc.weight");      L.fc_b = st.load(p + "mlp.c_fc.bias");
            L.mlp_proj_w = st.load(p + "mlp.c_proj.weight"); L.mlp_proj_b = st.load(p + "mlp.c_proj.bias");
            L.k_cache.assign((size_t)cfg.n_ctx * cfg.n_embd, 0.0f);
            L.v_cache.assign((size_t)cfg.n_ctx * cfg.n_embd, 0.0f);
        }
        logits_.resize(cfg.vocab);
        debug_layer_ = env_int("DEBUG_LAYER", -2);
        debug_attn_ = env_int("DEBUG_ATTN", -2);
    }

    void reset() { pos_ = 0; }

    // Runs S tokens starting at the current cache position; returns greedy next token.
    int forward(const int* toks, int S) {
        const int C = cfg.n_embd, H = cfg.n_head, hd = C / H;
        if (pos_ + S > cfg.n_ctx) throw std::runtime_error("context overflow");
        ensure(S);
        float* x = x_.data();
        for (int s = 0; s < S; ++s)
            for (int i = 0; i < C; ++i)
                x[(size_t)s * C + i] = wte_[(size_t)toks[s] * C + i] + wpe_[(size_t)(pos_ + s) * C + i];

        const float scale = 1.0f / std::sqrt((float)hd);
        for (int l = 0; l < cfg.n_layer; ++l) {
            Gpt2Layer& L = layers_[l];
            layernorm(xn_.data(), x, L.ln1_g.data(), L.ln1_b.data(), S, C, cfg.eps);
            linear(qkv_.data(), xn_.data(), L.attn_w.data(), L.attn_b.data(), S, C, 3 * C);
            for (int s = 0; s < S; ++s) {
                std::memcpy(&L.k_cache[(size_t)(pos_ + s) * C], &qkv_[(size_t)s * 3 * C + C], sizeof(float) * C);
                std::memcpy(&L.v_cache[(size_t)(pos_ + s) * C], &qkv_[(size_t)s * 3 * C + 2 * C], sizeof(float) * C);
            }
            for (int s = 0; s < S; ++s) {
                const int T = pos_ + s + 1;  // causal: attend to positions [0, T)
                for (int h = 0; h < H; ++h) {
                    const float* q = &qkv_[(size_t)s * 3 * C + h * hd];
                    float* sc = scores_.data();
                    float mx = -INFINITY;
                    for (int t = 0; t < T; ++t) {
                        const float* k = &L.k_cache[(size_t)t * C + h * hd];
                        float d = 0;
                        for (int i = 0; i < hd; ++i) d += q[i] * k[i];
                        sc[t] = d * scale;
                        mx = std::max(mx, sc[t]);
                    }
                    float sum = 0;
                    for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                    const float inv = 1.0f / sum;
                    float* o = &att_[(size_t)s * C + h * hd];
                    std::fill(o, o + hd, 0.0f);
                    for (int t = 0; t < T; ++t) {
                        const float p = sc[t] * inv;
                        sc[t] = p;
                        const float* v = &L.v_cache[(size_t)t * C + h * hd];
                        for (int i = 0; i < hd; ++i) o[i] += p * v[i];
                    }
                    if (debug_attn_ == l && h == 0 && s == S - 1) dump_vec("ATTN", l, sc, T);
                }
            }
            linear(tmp_.data(), att_.data(), L.proj_w.data(), L.proj_b.data(), S, C, C);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            layernorm(xn_.data(), x, L.ln2_g.data(), L.ln2_b.data(), S, C, cfg.eps);
            linear(h_.data(), xn_.data(), L.fc_w.data(), L.fc_b.data(), S, C, 4 * C);
            gelu_new(h_.data(), (size_t)S * 4 * C);
            linear(tmp_.data(), h_.data(), L.mlp_proj_w.data(), L.mlp_proj_b.data(), S, 4 * C, C);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            if (debug_layer_ == -1 || debug_layer_ == l) dump_vec("LAYER", l, x + (size_t)(S - 1) * C, C);
        }
        // Only the last position's logits are needed for greedy generation.
        layernorm(xn_.data(), x + (size_t)(S - 1) * C, lnf_g_.data(), lnf_b_.data(), 1, C, cfg.eps);
        for (int v = 0; v < cfg.vocab; ++v) {
            const float* w = &wte_[(size_t)v * C];
            float d = 0;
            for (int i = 0; i < C; ++i) d += xn_[i] * w[i];
            logits_[v] = d;
        }
        if (debug_layer_ != -2) dump_vec("LOGITS", -1, logits_.data(), cfg.vocab);
        pos_ += S;
        return argmax(logits_.data(), cfg.vocab);
    }

private:
    std::vector<float> wte_, wpe_, lnf_g_, lnf_b_;
    std::vector<Gpt2Layer> layers_;
    std::vector<float> x_, xn_, qkv_, att_, tmp_, h_, scores_, logits_;
    int pos_ = 0, cap_ = 0, debug_layer_ = -2, debug_attn_ = -2;

    void ensure(int S) {
        if (S <= cap_) return;
        const size_t C = cfg.n_embd;
        x_.resize(S * C); xn_.resize(S * C); qkv_.resize(S * 3 * C); att_.resize(S * C);
        tmp_.resize(S * C); h_.resize(S * 4 * C); scores_.resize(cfg.n_ctx);
        cap_ = S;
    }
};

// ---------------------------------------------------------------- driver
static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::stoi(tok));
    return ids;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/gpt2", prompt, ids_arg;
    int n_new = 32, runs = 3, warmup = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--model") model_dir = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--n") n_new = std::stoi(next());
        else if (a == "--runs") runs = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }

    const double rss0 = rss_mb();
    Gpt2 model;
    model.load(model_dir);
    const double rss1 = rss_mb();
    Gpt2Tokenizer tok;
    tok.load(model_dir);

    std::vector<int> ids = ids_arg.empty() ? tok.encode(prompt) : parse_ids(ids_arg);
    std::printf("PROMPT_IDS");
    for (int t : ids) std::printf(" %d", t);
    std::printf("\n");

    std::vector<int> out;
    for (int r = 0; r < warmup + runs; ++r) {
        out.clear();
        model.reset();
        const double t0 = now_ms();
        int next = model.forward(ids.data(), (int)ids.size());
        const double t1 = now_ms();
        out.push_back(next);
        for (int i = 1; i < n_new; ++i) { next = model.forward(&next, 1); out.push_back(next); }
        const double t2 = now_ms();
        if (r >= warmup)
            std::printf("RUN ttft_ms=%.3f decode_tok_s=%.3f\n", t1 - t0, (n_new - 1) / ((t2 - t1) / 1000.0));
    }
    std::printf("TOKENS");
    for (int t : out) std::printf(" %d", t);
    std::printf("\nTEXT ");
    for (int t : out) std::printf("%s", tok.decode(t).c_str());
    std::printf("\nRSS_MB before_load=%.1f after_load=%.1f peak_end=%.1f\n", rss0, rss1, rss_mb());
    return 0;
}
