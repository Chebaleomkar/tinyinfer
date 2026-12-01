// Zero-dependency GPT-2 inference engine (C++17 standard library only).
// fp32, single thread, per-layer KV cache, greedy decoding.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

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

// 32-byte aligned allocator so AVX loads on packed buffers can be aligned loads.
template <class T>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U>&) {}
    T* allocate(size_t n) {
        void* p = std::aligned_alloc(64, ((n * sizeof(T) + 63) / 64) * 64);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) { std::free(p); }
    template <class U> bool operator==(const AlignedAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const AlignedAlloc<U>&) const { return false; }
};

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
        std::vector<float> out;
        load_into(n, out);
        return out;
    }
    // Same, into a caller-owned buffer (reused across tensors to avoid heap churn at load time).
    void load_into(const std::string& n, std::vector<float>& out) {
        const TensorInfo& t = info(n);
        raw_.resize(t.end - t.begin);
        std::vector<char>& raw = raw_;
        f_.seekg((std::streamoff)(data_off_ + t.begin));
        f_.read(raw.data(), (std::streamsize)raw.size());
        out.resize((size_t)t.numel());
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
    }

private:
    std::vector<char> raw_;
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

// ---------------------------------------------------------------- profiling
// PROFILE=1: accumulate wall time per op category and print it at exit.
enum ProfOp { P_MATMUL, P_MATVEC, P_ATTN, P_GELU, P_LMHEAD, P_OTHER, P_COUNT };
static const char* kProfNames[P_COUNT] = {"matmul(prefill)", "matvec(decode)", "attention", "gelu", "lm_head", "other"};
static double g_prof[P_COUNT] = {};
static bool g_prof_on = std::getenv("PROFILE") != nullptr;
struct ProfScope {
    ProfOp op; double t0;
    explicit ProfScope(ProfOp o) : op(o), t0(g_prof_on ? now_ms() : 0) {}
    ~ProfScope() { if (g_prof_on) g_prof[op] += now_ms() - t0; }
};

// ---------------------------------------------------------------- thread pool
// Persistent workers (std::thread only). run(n, f) calls f(0..n-1) with dynamic scheduling;
// the calling thread works too. Idle workers spin briefly before sleeping, because during
// decode a new job arrives every few microseconds and a sleep/wake costs more than the job.
class ThreadPool {
public:
    explicit ThreadPool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; gen_.fetch_add(1); }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }

    template <class F>
    void run(int n_tasks, F&& f) {
        if (n_ == 1 || n_tasks <= 1) { for (int t = 0; t < n_tasks; ++t) f(t); return; }
        std::function<void(int)> fn(std::forward<F>(f));
        job_ = &fn;
        n_tasks_ = n_tasks;
        next_.store(0, std::memory_order_relaxed);
        pending_.store(n_ - 1, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> lk(m_); gen_.fetch_add(1, std::memory_order_release); }
        cv_.notify_all();
        work();
        while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
        job_ = nullptr;
    }

private:
    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, pending_{0};
    std::function<void(int)>* job_ = nullptr;
    int n_tasks_ = 0;
    bool stop_ = false;

    static void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
    }
    void work() {
        int t;
        while ((t = next_.fetch_add(1, std::memory_order_relaxed)) < n_tasks_) (*job_)(t);
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            for (int spin = 0; spin < 100000 && gen_.load(std::memory_order_acquire) == seen; ++spin) cpu_relax();
            if (gen_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_.load() != seen; });
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_) return;
            work();
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }
};

static ThreadPool* g_pool = nullptr;
static int n_threads() { return g_pool ? g_pool->size() : 1; }
template <class F>
static void parallel_for(int n_tasks, F&& f) {
    if (g_pool) g_pool->run(n_tasks, std::forward<F>(f));
    else for (int t = 0; t < n_tasks; ++t) f(t);
}
static int ceil_div(int a, int b) { return (a + b - 1) / b; }
static int round_up(int a, int b) { return ceil_div(a, b) * b; }

// ---------------------------------------------------------------- kernels
static inline float dot(const float* a, const float* b, int n) {
    int i = 0;
    float s = 0;
#ifdef __AVX2__
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    s = _mm_cvtss_f32(h);
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y[N] = x[K] @ W[K,N] (+ bias). Decode matvec (S = 1): the original k-n streaming loop,
// with the output columns split across threads.
static void linear_vec(float* y, const float* x, const float* W, const float* bias, int K, int N) {
    const int chunk = round_up(ceil_div(N, n_threads()), 16);
    parallel_for(ceil_div(N, chunk), [&](int t) {
        const int n0 = t * chunk, n1 = std::min(N, n0 + chunk);
        float* yc = y + n0;
        if (bias) std::memcpy(yc, bias + n0, sizeof(float) * (n1 - n0));
        else std::memset(yc, 0, sizeof(float) * (n1 - n0));
        for (int k = 0; k < K; ++k) {
            const float xv = x[k];
            const float* w = W + (size_t)k * N + n0;
            for (int n = 0; n < n1 - n0; ++n) yc[n] += xv * w[n];
        }
    });
}

// Cache-blocked GEMM for prefill: C[M,N] = A[M,K] @ B[K,N] (+ bias).
// Loop nest (BLIS style): each task owns an NC-wide column block of C; for every KC slice the
// B block is packed into contiguous 16-column panels (loaded from RAM once), then reused
// by every MC block of A rows. The MR x NR micro-kernel keeps a 6x16 tile of C in registers.
// Defaults picked by tune_tiles.py on a Ryzen 5 4600H (see RESULTS.md): KC=256 keeps the
// 256x16 B micro-panel (16 KB) in the 32 KB L1 next to the 6 KB A panel.
struct Tiles { int mc = 96, nc = 256, kc = 256; };
static Tiles g_tiles;
constexpr int MR = 6, NR = 16;

// Packs B[kc, nc] (row stride ldb) into ceil(nc/NR) panels of [kc][NR], zero-padding the last.
static void pack_b(float* Bp, const float* B, int ldb, int kc, int nc) {
    for (int j = 0; j < nc; j += NR) {
        const int w = std::min(NR, nc - j);
        for (int k = 0; k < kc; ++k) {
            const float* src = B + (size_t)k * ldb + j;
            float* dst = Bp + k * NR;
            if (w == NR) std::memcpy(dst, src, sizeof(float) * NR);
            else { std::memcpy(dst, src, sizeof(float) * w); std::fill(dst + w, dst + NR, 0.0f); }
        }
        Bp += (size_t)kc * NR;
    }
}

// Packs A[mc, kc] (row stride lda) into ceil(mc/MR) panels of [kc][MR] (rows interleaved per k).
static void pack_a(float* Ap, const float* A, int lda, int mc, int kc) {
    for (int i = 0; i < mc; i += MR) {
        const int h = std::min(MR, mc - i);
        for (int k = 0; k < kc; ++k) {
            float* dst = Ap + k * MR;
            for (int r = 0; r < h; ++r) dst[r] = A[(size_t)(i + r) * lda + k];
            for (int r = h; r < MR; ++r) dst[r] = 0.0f;
        }
        Ap += (size_t)kc * MR;
    }
}

// C[R, 16] += Ap[kc, R] @ Bp[kc, 16]; both operands packed, so both are read sequentially.
template <int R>
static inline void micro_kernel(int kc, const float* Ap, const float* Bp, float* C, int ldc) {
#ifdef __AVX2__
    __m256 c0[R], c1[R];
    for (int r = 0; r < R; ++r) { c0[r] = _mm256_loadu_ps(C + r * ldc); c1[r] = _mm256_loadu_ps(C + r * ldc + 8); }
    for (int k = 0; k < kc; ++k, Bp += NR, Ap += MR) {
        const __m256 b0 = _mm256_load_ps(Bp), b1 = _mm256_load_ps(Bp + 8);
        for (int r = 0; r < R; ++r) {
            const __m256 a = _mm256_broadcast_ss(Ap + r);
            c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);
            c1[r] = _mm256_fmadd_ps(a, b1, c1[r]);
        }
    }
    for (int r = 0; r < R; ++r) { _mm256_storeu_ps(C + r * ldc, c0[r]); _mm256_storeu_ps(C + r * ldc + 8, c1[r]); }
#else
    float acc[R][NR];
    for (int r = 0; r < R; ++r) for (int j = 0; j < NR; ++j) acc[r][j] = C[r * ldc + j];
    for (int k = 0; k < kc; ++k, Bp += NR, Ap += MR)
        for (int r = 0; r < R; ++r) {
            const float a = Ap[r];
            for (int j = 0; j < NR; ++j) acc[r][j] += a * Bp[j];
        }
    for (int r = 0; r < R; ++r) for (int j = 0; j < NR; ++j) C[r * ldc + j] = acc[r][j];
#endif
}

#ifdef __AVX2__
// Full 6x16 tile with 12 named accumulators. GCC keeps the __m256 arrays of the generic
// template on the stack (a store after every FMA); named locals stay in registers.
static inline void micro_kernel_6x16(int kc, const float* Ap, const float* Bp, float* C, int ldc) {
    float* C0 = C; float* C1 = C + ldc; float* C2 = C + 2 * ldc;
    float* C3 = C + 3 * ldc; float* C4 = C + 4 * ldc; float* C5 = C + 5 * ldc;
    __m256 c00 = _mm256_loadu_ps(C0), c01 = _mm256_loadu_ps(C0 + 8);
    __m256 c10 = _mm256_loadu_ps(C1), c11 = _mm256_loadu_ps(C1 + 8);
    __m256 c20 = _mm256_loadu_ps(C2), c21 = _mm256_loadu_ps(C2 + 8);
    __m256 c30 = _mm256_loadu_ps(C3), c31 = _mm256_loadu_ps(C3 + 8);
    __m256 c40 = _mm256_loadu_ps(C4), c41 = _mm256_loadu_ps(C4 + 8);
    __m256 c50 = _mm256_loadu_ps(C5), c51 = _mm256_loadu_ps(C5 + 8);
    for (int k = 0; k < kc; ++k, Bp += NR, Ap += MR) {
        const __m256 b0 = _mm256_load_ps(Bp), b1 = _mm256_load_ps(Bp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(Ap + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(Ap + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(Ap + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(Ap + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(Ap + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(Ap + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
    }
    _mm256_storeu_ps(C0, c00); _mm256_storeu_ps(C0 + 8, c01);
    _mm256_storeu_ps(C1, c10); _mm256_storeu_ps(C1 + 8, c11);
    _mm256_storeu_ps(C2, c20); _mm256_storeu_ps(C2 + 8, c21);
    _mm256_storeu_ps(C3, c30); _mm256_storeu_ps(C3 + 8, c31);
    _mm256_storeu_ps(C4, c40); _mm256_storeu_ps(C4 + 8, c41);
    _mm256_storeu_ps(C5, c50); _mm256_storeu_ps(C5 + 8, c51);
}
#endif

static void micro(int mr, int nr, int kc, const float* A, const float* Bp, float* C, int ldc) {
#ifdef __AVX2__
    if (mr == MR && nr == NR) { micro_kernel_6x16(kc, A, Bp, C, ldc); return; }
#endif
    alignas(32) float tmp[MR * NR];
    float* Cd = C;
    int ldd = ldc;
    if (nr < NR) {  // ragged right edge: compute into a scratch tile, copy the valid columns back
        for (int r = 0; r < mr; ++r) { std::memcpy(tmp + r * NR, C + r * ldc, sizeof(float) * nr); std::fill(tmp + r * NR + nr, tmp + (r + 1) * NR, 0.0f); }
        Cd = tmp; ldd = NR;
    }
    switch (mr) {
        case 6: micro_kernel<6>(kc, A, Bp, Cd, ldd); break;
        case 5: micro_kernel<5>(kc, A, Bp, Cd, ldd); break;
        case 4: micro_kernel<4>(kc, A, Bp, Cd, ldd); break;
        case 3: micro_kernel<3>(kc, A, Bp, Cd, ldd); break;
        case 2: micro_kernel<2>(kc, A, Bp, Cd, ldd); break;
        default: micro_kernel<1>(kc, A, Bp, Cd, ldd); break;
    }
    if (nr < NR) for (int r = 0; r < mr; ++r) std::memcpy(C + r * ldc, tmp + r * NR, sizeof(float) * nr);
}

// C[M,N] = A[M,K] @ B (+ bias). B is reached only through pack(Bp, k0, kc, j0, nc), which
// writes B[k0:k0+kc, j0:j0+nc] as fp32 NR-wide panels; that lets one GEMM serve fp32 weights
// and int8 weights (dequantized while packing). With scale != nullptr the epilogue computes
// C = bias + (A @ B) * scale[col] after the full K reduction.
template <class PackB>
static void gemm(float* C, const float* A, const PackB& pack, const float* bias, const float* scale, int M, int K, int N) {
    // Never make column blocks so wide that some threads get no work.
    const int nc = std::max(NR, std::min(round_up(g_tiles.nc, NR), round_up(ceil_div(N, n_threads()), NR)));
    const int kc = g_tiles.kc, mc = round_up(g_tiles.mc, MR);
    // A is packed once for the whole call ([M/MR][K][MR]) and shared read-only by all tasks.
    static std::vector<float, AlignedAlloc<float>> Ap;
    if (Ap.size() < (size_t)round_up(M, MR) * K) Ap.resize((size_t)round_up(M, MR) * K);
    parallel_for(ceil_div(M, MR), [&](int i) {
        pack_a(Ap.data() + (size_t)i * MR * K, A + (size_t)i * MR * K, K, std::min(MR, M - i * MR), K);
    });
    parallel_for(ceil_div(N, nc), [&](int t) {
        thread_local std::vector<float, AlignedAlloc<float>> Bp;
        if (Bp.size() < (size_t)nc * kc) Bp.resize((size_t)nc * kc);
        const int j0 = t * nc, jn = std::min(nc, N - j0);
        for (int m = 0; m < M; ++m) {
            float* c = C + (size_t)m * N + j0;
            if (bias && !scale) std::memcpy(c, bias + j0, sizeof(float) * jn);
            else std::memset(c, 0, sizeof(float) * jn);
        }
        for (int p0 = 0; p0 < K; p0 += kc) {
            const int kk = std::min(kc, K - p0);
            pack(Bp.data(), p0, kk, j0, jn);
            for (int i0 = 0; i0 < M; i0 += mc) {
                const int mm = std::min(mc, M - i0);
                for (int jp = 0; jp < jn; jp += NR) {
                    const float* bp = Bp.data() + (size_t)(jp / NR) * kk * NR;
                    for (int ir = 0; ir < mm; ir += MR)
                        micro(std::min(MR, mm - ir), std::min(NR, jn - jp), kk,
                              Ap.data() + (size_t)(i0 + ir) * K + (size_t)p0 * MR, bp, C + (size_t)(i0 + ir) * N + j0 + jp, N);
                }
            }
        }
        if (scale)
            for (int m = 0; m < M; ++m) {
                float* c = C + (size_t)m * N + j0;
                for (int j = 0; j < jn; ++j) c[j] = c[j] * scale[j0 + j] + (bias ? bias[j0 + j] : 0.0f);
            }
    });
}

static void gemm_f32(float* C, const float* A, const float* B, const float* bias, int M, int K, int N) {
    auto pack = [&](float* Bp, int k0, int kc, int j0, int nc) { pack_b(Bp, B + (size_t)k0 * N + j0, N, kc, nc); };
    gemm(C, A, pack, bias, nullptr, M, K, N);
}

// ---------------------------------------------------------------- int8 weights
// Linear weight, logically [K, N] (in x out): fp32 row-major, or int8 with one fp32 scale per
// output column (symmetric: w ~= q * scale, q in [-127, 127]).
// int8 is stored column-blocked as [Np/QB][K][QB] (Np = N rounded up to QB, zero padded) so
// that a QB-column strip is one contiguous stream: walking down a row-major matrix 64 bytes
// at a time ran at 4.2 GB/s from DRAM versus 16.6 GB/s for sequential reads.
constexpr int QB = 64;
struct Weight {
    int K = 0, N = 0;
    std::vector<float> f;
    std::vector<int8_t> q;      // [Np/QB][K][QB]
    std::vector<float> scale;   // [Np], padding columns have scale 1
    int Np() const { return round_up(N, QB); }
    bool quantized() const { return !q.empty(); }
    size_t bytes() const { return f.size() * 4 + q.size() + scale.size() * 4; }
};

// Takes ownership of w for fp32; for int8 only reads it (so a scratch buffer can be reused).
static Weight make_weight(std::vector<float>& w, int K, int N, bool int8) {
    Weight W;
    W.K = K; W.N = N;
    if (!int8) { W.f = std::move(w); return W; }
    const int Np = W.Np();
    W.q.assign((size_t)K * Np, 0);
    W.scale.assign(Np, 0.0f);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) W.scale[n] = std::max(W.scale[n], std::fabs(w[(size_t)k * N + n]));
    for (int n = 0; n < Np; ++n) W.scale[n] = W.scale[n] > 0 ? W.scale[n] / 127.0f : 1.0f;
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
            const float v = std::nearbyint(w[(size_t)k * N + n] / W.scale[n]);
            W.q[((size_t)(n / QB) * K + k) * QB + n % QB] = (int8_t)std::max(-127.0f, std::min(127.0f, v));
        }
    return W;
}

// Decode matvec with fused dequantization: y[n] = bias[n] + scale[n] * sum_k x[k] * q[k, n].
// Each QB=64-column strip is read sequentially with 8 AVX2 accumulators held in registers.
static void matvec_q8(float* y, const float* x, const Weight& W, const float* bias) {
    const int K = W.K, N = W.N, nblk = W.Np() / QB;
    const float* scale = W.scale.data();
    const int per = ceil_div(nblk, n_threads());
    parallel_for(ceil_div(nblk, per), [&](int t) {
        for (int b = t * per; b < std::min(nblk, (t + 1) * per); ++b) {
            const int j = b * QB;
            const int8_t* q = W.q.data() + (size_t)b * K * QB;
            alignas(32) float out[QB];
#ifdef __AVX2__
            __m256 acc[8];
            for (int i = 0; i < 8; ++i) acc[i] = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k, q += QB) {
                const __m256 xv = _mm256_broadcast_ss(x + k);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
                const __m128i h[4] = {_mm256_castsi256_si128(r0), _mm256_extracti128_si256(r0, 1),
                                      _mm256_castsi256_si128(r1), _mm256_extracti128_si256(r1, 1)};
                for (int i = 0; i < 4; ++i) {
                    const __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h[i]));
                    const __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h[i], 8)));
                    acc[2 * i] = _mm256_fmadd_ps(xv, lo, acc[2 * i]);
                    acc[2 * i + 1] = _mm256_fmadd_ps(xv, hi, acc[2 * i + 1]);
                }
            }
            for (int i = 0; i < 8; ++i) _mm256_store_ps(out + 8 * i, _mm256_mul_ps(acc[i], _mm256_loadu_ps(scale + j + 8 * i)));
#else
            for (int i = 0; i < QB; ++i) out[i] = 0.0f;
            for (int k = 0; k < K; ++k, q += QB)
                for (int i = 0; i < QB; ++i) out[i] += x[k] * (float)q[i];
            for (int i = 0; i < QB; ++i) out[i] *= scale[j + i];
#endif
            const int w = std::min(QB, N - j);  // drop padding columns
            for (int i = 0; i < w; ++i) y[j + i] = out[i] + (bias ? bias[j + i] : 0.0f);
        }
    });
}

// Prefill GEMM packer for blocked int8: dequantizes (without scale) into fp32 NR-wide panels.
static void pack_b_q8(float* Bp, const Weight& W, int k0, int kc, int j0, int nc) {
    for (int j = j0; j < j0 + nc; j += NR) {  // NR divides QB, so a panel never straddles strips
        const int8_t* src = W.q.data() + ((size_t)(j / QB) * W.K + k0) * QB + j % QB;
        for (int k = 0; k < kc; ++k, src += QB, Bp += NR) {
#ifdef __AVX2__
            const __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            _mm256_store_ps(Bp, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r)));
            _mm256_store_ps(Bp + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r, 8))));
#else
            for (int i = 0; i < NR; ++i) Bp[i] = (float)src[i];
#endif
        }
    }
}

// Prefill (M > 1) goes through the tiled GEMM; decode (M = 1) through the matvec.
static void linear(float* C, const float* A, const Weight& W, const float* bias, int M) {
    ProfScope ps(M == 1 ? P_MATVEC : P_MATMUL);
    if (W.quantized()) {
        if (M == 1) matvec_q8(C, A, W, bias);
        else gemm(C, A, [&](float* Bp, int k0, int kc, int j0, int nc) { pack_b_q8(Bp, W, k0, kc, j0, nc); },
                  bias, W.scale.data(), M, W.K, W.N);
    } else {
        if (M == 1) linear_vec(C, A, W.f.data(), bias, W.K, W.N);
        else gemm_f32(C, A, W.f.data(), bias, M, W.K, W.N);
    }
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
    const size_t chunk = 4096;
    parallel_for((int)((n + chunk - 1) / chunk), [&](int t) {
        for (size_t i = (size_t)t * chunk, e = std::min(n, i + chunk); i < e; ++i) {
            float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
        }
    });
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
    std::vector<float> ln1_g, ln1_b, attn_b, proj_b, ln2_g, ln2_b, fc_b, mlp_proj_b;
    Weight attn_w, proj_w, fc_w, mlp_proj_w;  // fp32 or int8 (--int8)
    std::vector<float> k_cache, v_cache;  // [n_ctx, n_embd]
};

class Gpt2 {
    friend class GpuGpt2;  // reads the weights to upload them

public:
    Gpt2Config cfg;
    bool int8 = false;          // quantize the four projections at load time
    size_t proj_bytes = 0;      // bytes held by the four projection weights (all layers)

    // Loads a [K, N] projection weight, quantizing it if int8 is set.
    Weight load_w(SafeTensors& st, const std::string& n) {
        const TensorInfo& t = st.info(n);
        std::vector<float> buf;
        std::vector<float>& src = int8 ? scratch_ : buf;
        st.load_into(n, src);
        Weight w = make_weight(src, (int)t.shape.at(0), (int)t.shape.at(1), int8);
        proj_bytes += w.bytes();
        return w;
    }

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
            L.attn_w = load_w(st, p + "attn.c_attn.weight"); L.attn_b = st.load(p + "attn.c_attn.bias");
            L.proj_w = load_w(st, p + "attn.c_proj.weight"); L.proj_b = st.load(p + "attn.c_proj.bias");
            L.ln2_g = st.load(p + "ln_2.weight");        L.ln2_b = st.load(p + "ln_2.bias");
            L.fc_w = load_w(st, p + "mlp.c_fc.weight");      L.fc_b = st.load(p + "mlp.c_fc.bias");
            L.mlp_proj_w = load_w(st, p + "mlp.c_proj.weight"); L.mlp_proj_b = st.load(p + "mlp.c_proj.bias");
            L.k_cache.assign((size_t)cfg.n_ctx * cfg.n_embd, 0.0f);
            L.v_cache.assign((size_t)cfg.n_ctx * cfg.n_embd, 0.0f);
        }
        logits_.resize(cfg.vocab);
        std::vector<float>().swap(scratch_);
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
            linear(qkv_.data(), xn_.data(), L.attn_w, L.attn_b.data(), S);
            for (int s = 0; s < S; ++s) {
                std::memcpy(&L.k_cache[(size_t)(pos_ + s) * C], &qkv_[(size_t)s * 3 * C + C], sizeof(float) * C);
                std::memcpy(&L.v_cache[(size_t)(pos_ + s) * C], &qkv_[(size_t)s * 3 * C + 2 * C], sizeof(float) * C);
            }
            { ProfScope ps(P_ATTN); parallel_for(S * H, [&](int task) {
                const int s = task / H, h = task % H;
                const int T = pos_ + s + 1;  // causal: attend to positions [0, T)
                {
                    thread_local std::vector<float> scores;
                    if ((int)scores.size() < T) scores.resize(cfg.n_ctx);
                    const float* q = &qkv_[(size_t)s * 3 * C + h * hd];
                    float* sc = scores.data();
                    float mx = -INFINITY;
                    for (int t = 0; t < T; ++t) {
                        sc[t] = dot(q, &L.k_cache[(size_t)t * C + h * hd], hd) * scale;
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
            }); }
            linear(tmp_.data(), att_.data(), L.proj_w, L.proj_b.data(), S);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            layernorm(xn_.data(), x, L.ln2_g.data(), L.ln2_b.data(), S, C, cfg.eps);
            linear(h_.data(), xn_.data(), L.fc_w, L.fc_b.data(), S);
            { ProfScope ps(P_GELU); gelu_new(h_.data(), (size_t)S * 4 * C); }
            linear(tmp_.data(), h_.data(), L.mlp_proj_w, L.mlp_proj_b.data(), S);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            if (debug_layer_ == -1 || debug_layer_ == l) dump_vec("LAYER", l, x + (size_t)(S - 1) * C, C);
        }
        // Only the last position's logits are needed for greedy generation.
        layernorm(xn_.data(), x + (size_t)(S - 1) * C, lnf_g_.data(), lnf_b_.data(), 1, C, cfg.eps);
        ProfScope ps_lm(P_LMHEAD);
        const int vchunk = 1024;
        parallel_for(ceil_div(cfg.vocab, vchunk), [&](int t) {
            for (int v = t * vchunk, e = std::min(cfg.vocab, v + vchunk); v < e; ++v)
                logits_[v] = dot(xn_.data(), &wte_[(size_t)v * C], C);
        });
        if (debug_layer_ != -2) dump_vec("LOGITS", -1, logits_.data(), cfg.vocab);
        pos_ += S;
        return argmax(logits_.data(), cfg.vocab);
    }

private:
    std::vector<float> wte_, wpe_, lnf_g_, lnf_b_, scratch_;
    std::vector<Gpt2Layer> layers_;
    std::vector<float> x_, xn_, qkv_, att_, tmp_, h_, logits_;
    int pos_ = 0, cap_ = 0, debug_layer_ = -2, debug_attn_ = -2;

    void ensure(int S) {
        if (S <= cap_) return;
        const size_t C = cfg.n_embd;
        x_.resize(S * C); xn_.resize(S * C); qkv_.resize(S * 3 * C); att_.resize(S * C);
        tmp_.resize(S * C); h_.resize(S * 4 * C);
        cap_ = S;
    }
};

// ---------------------------------------------------------------- LLaMA
// RMSNorm, RoPE, SwiGLU, separate q/k/v/o without biases, grouped-query attention, untied
// head. Shares the kernels above; the GPT-2 class is untouched.
static void rmsnorm(float* out, const float* x, const float* w, int M, int C, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * C;
        float* o = out + (size_t)m * C;
        float ss = 0;
        for (int i = 0; i < C; ++i) ss += xr[i] * xr[i];
        const float inv = 1.0f / std::sqrt(ss / C + eps);
        for (int i = 0; i < C; ++i) o[i] = w[i] * (xr[i] * inv);
    }
}

// g = silu(g) * u, where silu(x) = x * sigmoid(x).
static void silu_mul(float* g, const float* u, size_t n) {
    const size_t chunk = 4096;
    parallel_for((int)((n + chunk - 1) / chunk), [&](int t) {
        for (size_t i = (size_t)t * chunk, e = std::min(n, i + chunk); i < e; ++i)
            g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
    });
}

struct LlamaConfig {
    int n_layer = 0, n_head = 0, n_kv_head = 0, dim = 0, hidden = 0, head_dim = 0, vocab = 0, n_ctx = 0;
    float eps = 1e-6f, rope_theta = 10000.0f;
    bool tied = false;
};

struct LlamaLayer {
    std::vector<float> attn_norm, ffn_norm;
    Weight wq, wk, wv, wo, w_gate, w_up, w_down;  // [in, out], fp32 or int8
    std::vector<float> k_cache, v_cache;          // [n_ctx, n_kv_head * head_dim]
};

class Llama {
    friend class GpuLlama;  // reads the weights to upload them

public:
    LlamaConfig cfg;
    bool int8 = false;
    size_t proj_bytes = 0;

    void load(const std::string& dir, int max_ctx) {
        std::ifstream cf(dir + "/config.json");
        std::stringstream ss; ss << cf.rdbuf();
        json::Value c = json::parse(ss.str());
        cfg.dim = (int)c["hidden_size"].as_int();
        cfg.hidden = (int)c["intermediate_size"].as_int();
        cfg.n_layer = (int)c["num_hidden_layers"].as_int();
        cfg.n_head = (int)c["num_attention_heads"].as_int();
        cfg.n_kv_head = c.has("num_key_value_heads") && !c["num_key_value_heads"].is_null() ? (int)c["num_key_value_heads"].as_int() : cfg.n_head;
        cfg.head_dim = c.has("head_dim") && !c["head_dim"].is_null() ? (int)c["head_dim"].as_int() : cfg.dim / cfg.n_head;
        cfg.vocab = (int)c["vocab_size"].as_int();
        cfg.n_ctx = std::min(max_ctx, (int)c["max_position_embeddings"].as_int());
        if (c.has("rms_norm_eps")) cfg.eps = (float)c["rms_norm_eps"].as_num();
        if (c.has("rope_theta")) cfg.rope_theta = (float)c["rope_theta"].as_num();
        if (c.has("tie_word_embeddings")) cfg.tied = c["tie_word_embeddings"].b;
        if (c.has("rope_scaling") && !c["rope_scaling"].is_null()) throw std::runtime_error("rope_scaling is not supported");
        if (cfg.n_head % cfg.n_kv_head) throw std::runtime_error("n_head must be a multiple of n_kv_head");

        SafeTensors st(dir + "/model.safetensors");
        embed_ = st.load("model.embed_tokens.weight");
        norm_ = st.load("model.norm.weight");
        if (!cfg.tied) lm_head_ = st.load("lm_head.weight");  // [vocab, dim]: one row per token
        const int kvd = cfg.n_kv_head * cfg.head_dim;
        layers_.resize(cfg.n_layer);
        for (int l = 0; l < cfg.n_layer; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            LlamaLayer& L = layers_[l];
            L.attn_norm = st.load(p + "input_layernorm.weight");
            L.ffn_norm = st.load(p + "post_attention_layernorm.weight");
            L.wq = load_wT(st, p + "self_attn.q_proj.weight");
            L.wk = load_wT(st, p + "self_attn.k_proj.weight");
            L.wv = load_wT(st, p + "self_attn.v_proj.weight");
            L.wo = load_wT(st, p + "self_attn.o_proj.weight");
            L.w_gate = load_wT(st, p + "mlp.gate_proj.weight");
            L.w_up = load_wT(st, p + "mlp.up_proj.weight");
            L.w_down = load_wT(st, p + "mlp.down_proj.weight");
            L.k_cache.assign((size_t)cfg.n_ctx * kvd, 0.0f);
            L.v_cache.assign((size_t)cfg.n_ctx * kvd, 0.0f);
        }
        std::vector<float>().swap(scratch_);
        std::vector<float>().swap(scratch_t_);

        // RoPE tables, computed in fp32 the way HF does: inv_freq[i] = 1 / theta^(2i/d),
        // angle = pos * inv_freq[i]; dimension i is rotated together with i + d/2.
        const int half = cfg.head_dim / 2;
        rope_cos_.resize((size_t)cfg.n_ctx * half);
        rope_sin_.resize((size_t)cfg.n_ctx * half);
        for (int i = 0; i < half; ++i) {
            const float inv_freq = 1.0f / std::pow(cfg.rope_theta, (float)(2 * i) / (float)cfg.head_dim);
            for (int pos = 0; pos < cfg.n_ctx; ++pos) {
                const float a = (float)pos * inv_freq;
                rope_cos_[(size_t)pos * half + i] = std::cos(a);
                rope_sin_[(size_t)pos * half + i] = std::sin(a);
            }
        }
        logits_.resize(cfg.vocab);
        debug_layer_ = env_int("DEBUG_LAYER", -2);
        debug_attn_ = env_int("DEBUG_ATTN", -2);
    }

    void reset() { pos_ = 0; }

    int forward(const int* toks, int S) {
        const int C = cfg.dim, H = cfg.n_head, KVH = cfg.n_kv_head, hd = cfg.head_dim, I = cfg.hidden;
        const int qd = H * hd, kvd = KVH * hd, group = H / KVH, half = hd / 2;
        if (pos_ + S > cfg.n_ctx) throw std::runtime_error("context overflow");
        ensure(S);
        float* x = x_.data();
        for (int s = 0; s < S; ++s)
            std::memcpy(x + (size_t)s * C, &embed_[(size_t)toks[s] * C], sizeof(float) * C);

        const float scale = 1.0f / std::sqrt((float)hd);
        for (int l = 0; l < cfg.n_layer; ++l) {
            LlamaLayer& L = layers_[l];
            rmsnorm(xn_.data(), x, L.attn_norm.data(), S, C, cfg.eps);
            linear(q_.data(), xn_.data(), L.wq, nullptr, S);
            linear(k_.data(), xn_.data(), L.wk, nullptr, S);
            linear(v_.data(), xn_.data(), L.wv, nullptr, S);
            for (int s = 0; s < S; ++s) {
                const float* cs = &rope_cos_[(size_t)(pos_ + s) * half];
                const float* sn = &rope_sin_[(size_t)(pos_ + s) * half];
                rope(&q_[(size_t)s * qd], H, hd, cs, sn);
                rope(&k_[(size_t)s * kvd], KVH, hd, cs, sn);
            }
            std::memcpy(&L.k_cache[(size_t)pos_ * kvd], k_.data(), sizeof(float) * S * kvd);
            std::memcpy(&L.v_cache[(size_t)pos_ * kvd], v_.data(), sizeof(float) * S * kvd);

            { ProfScope ps(P_ATTN); parallel_for(S * H, [&](int task) {
                const int s = task / H, h = task % H, kvh = h / group;  // GQA: `group` q heads share one kv head
                const int T = pos_ + s + 1;
                thread_local std::vector<float> scores;
                if ((int)scores.size() < cfg.n_ctx) scores.resize(cfg.n_ctx);
                const float* q = &q_[(size_t)s * qd + h * hd];
                float* sc = scores.data();
                float mx = -INFINITY;
                for (int t = 0; t < T; ++t) {
                    sc[t] = dot(q, &L.k_cache[(size_t)t * kvd + kvh * hd], hd) * scale;
                    mx = std::max(mx, sc[t]);
                }
                float sum = 0;
                for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                const float inv = 1.0f / sum;
                float* o = &att_[(size_t)s * qd + h * hd];
                std::fill(o, o + hd, 0.0f);
                for (int t = 0; t < T; ++t) {
                    const float p = sc[t] * inv;
                    sc[t] = p;
                    const float* v = &L.v_cache[(size_t)t * kvd + kvh * hd];
                    for (int i = 0; i < hd; ++i) o[i] += p * v[i];
                }
                if (debug_attn_ == l && h == 0 && s == S - 1) dump_vec("ATTN", l, sc, T);
            }); }
            linear(tmp_.data(), att_.data(), L.wo, nullptr, S);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            rmsnorm(xn_.data(), x, L.ffn_norm.data(), S, C, cfg.eps);
            linear(g_.data(), xn_.data(), L.w_gate, nullptr, S);
            linear(u_.data(), xn_.data(), L.w_up, nullptr, S);
            { ProfScope ps(P_GELU); silu_mul(g_.data(), u_.data(), (size_t)S * I); }
            linear(tmp_.data(), g_.data(), L.w_down, nullptr, S);
            for (size_t i = 0; i < (size_t)S * C; ++i) x[i] += tmp_[i];

            if (debug_layer_ == -1 || debug_layer_ == l) dump_vec("LAYER", l, x + (size_t)(S - 1) * C, C);
        }
        rmsnorm(xn_.data(), x + (size_t)(S - 1) * C, norm_.data(), 1, C, cfg.eps);
        ProfScope ps_lm(P_LMHEAD);
        const std::vector<float>& head = cfg.tied ? embed_ : lm_head_;
        const int vchunk = 1024;
        parallel_for(ceil_div(cfg.vocab, vchunk), [&](int t) {
            for (int v = t * vchunk, e = std::min(cfg.vocab, v + vchunk); v < e; ++v)
                logits_[v] = dot(xn_.data(), &head[(size_t)v * C], C);
        });
        if (debug_layer_ != -2) dump_vec("LOGITS", -1, logits_.data(), cfg.vocab);
        pos_ += S;
        return argmax(logits_.data(), cfg.vocab);
    }

private:
    std::vector<float> embed_, norm_, lm_head_, rope_cos_, rope_sin_, scratch_, scratch_t_;
    std::vector<LlamaLayer> layers_;
    std::vector<float> x_, xn_, q_, k_, v_, att_, tmp_, g_, u_, logits_;
    int pos_ = 0, cap_ = 0, debug_layer_ = -2, debug_attn_ = -2;

    // HF nn.Linear stores [out, in]; the kernels want [in, out], so transpose at load.
    Weight load_wT(SafeTensors& st, const std::string& n) {
        const TensorInfo& t = st.info(n);
        const int out = (int)t.shape.at(0), in = (int)t.shape.at(1);
        st.load_into(n, scratch_);
        scratch_t_.resize((size_t)in * out);
        for (int o = 0; o < out; ++o)
            for (int i = 0; i < in; ++i) scratch_t_[(size_t)i * out + o] = scratch_[(size_t)o * in + i];
        Weight w = make_weight(scratch_t_, in, out, int8);
        proj_bytes += w.bytes();
        return w;
    }

    // HF rotate_half convention: pairs (i, i + hd/2).
    static void rope(float* v, int n_heads, int hd, const float* cs, const float* sn) {
        const int half = hd / 2;
        for (int h = 0; h < n_heads; ++h) {
            float* p = v + (size_t)h * hd;
            for (int i = 0; i < half; ++i) {
                const float a = p[i], b = p[i + half];
                p[i] = a * cs[i] - b * sn[i];
                p[i + half] = b * cs[i] + a * sn[i];
            }
        }
    }

    void ensure(int S) {
        if (S <= cap_) return;
        const size_t C = cfg.dim, qd = (size_t)cfg.n_head * cfg.head_dim, kvd = (size_t)cfg.n_kv_head * cfg.head_dim, I = cfg.hidden;
        x_.resize(S * C); xn_.resize(S * C); tmp_.resize(S * C);
        q_.resize(S * qd); att_.resize(S * qd); k_.resize(S * kvd); v_.resize(S * kvd);
        g_.resize(S * I); u_.resize(S * I);
        cap_ = S;
    }
};

// Decode-only vocabulary for LLaMA (reads tokenizer.json). Encoding is not implemented:
// the benchmark passes pre-tokenized ids (see RESULTS.md, Milestone 3).
class LlamaVocab {
public:
    void load(const std::string& dir) {
        std::ifstream f(dir + "/tokenizer.json", std::ios::binary);
        if (!f) return;  // decoding is cosmetic; ids are still printed
        std::stringstream ss; ss << f.rdbuf();
        json::Value v = json::parse(ss.str());
        for (auto& kv : v["model"]["vocab"].obj) {
            const int id = (int)kv.second.as_int();
            if ((int)pieces_.size() <= id) pieces_.resize(id + 1);
            pieces_[id] = kv.first;
        }
    }
    std::vector<int> encode(const std::string&) const {
        throw std::runtime_error("SentencePiece encoding is not implemented; pass --ids");
    }
    std::string decode(int id) const {
        if (id < 0 || id >= (int)pieces_.size()) return "";
        const std::string& p = pieces_[id];
        if (p.size() == 6 && p.rfind("<0x", 0) == 0 && p[5] == '>') return std::string(1, (char)std::stoi(p.substr(3, 2), nullptr, 16));
        std::string out;
        for (size_t i = 0; i < p.size(); ++i) {
            if (p.compare(i, 3, "\xE2\x96\x81") == 0) { out += ' '; i += 2; }  // U+2581 marks a space
            else out += p[i];
        }
        return out;
    }

private:
    std::vector<std::string> pieces_;
};

#ifdef USE_CUDA
#include "gpu_models.hpp"
#endif

// ---------------------------------------------------------------- gemm micro-benchmark
// --bench-gemm M,K,N : times naive vs tiled GEMM in one process, interleaved so both see the
// same CPU clock. Reports GFLOP/s and max abs difference between the two results.
static void naive_matmul(float* C, const float* A, const float* B, const float* bias, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        float* c = C + (size_t)m * N;
        std::memcpy(c, bias, sizeof(float) * N);
        for (int k = 0; k < K; ++k) {
            const float av = A[(size_t)m * K + k];
            const float* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += av * b[n];
        }
    }
}

static int bench_gemm(int M, int K, int N) {
    std::vector<float> A((size_t)M * K), B((size_t)K * N), bias(N), C1((size_t)M * N), C2((size_t)M * N);
    uint32_t seed = 1;
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
    for (auto& v : A) v = rnd();
    for (auto& v : B) v = rnd() * 0.05f;
    for (auto& v : bias) v = rnd();
    const double gflop = 2.0 * M * K * N / 1e9;
    std::vector<double> tn, tt;
    for (int rep = 0; rep < 9; ++rep) {
        double t0 = now_ms(); naive_matmul(C1.data(), A.data(), B.data(), bias.data(), M, K, N);
        double t1 = now_ms(); gemm_f32(C2.data(), A.data(), B.data(), bias.data(), M, K, N);
        double t2 = now_ms();
        if (rep) { tn.push_back(t1 - t0); tt.push_back(t2 - t1); }
    }
    std::sort(tn.begin(), tn.end()); std::sort(tt.begin(), tt.end());
    float maxdiff = 0;
    for (size_t i = 0; i < C1.size(); ++i) maxdiff = std::max(maxdiff, std::fabs(C1[i] - C2[i]));
    const double mn = tn[tn.size() / 2], mt = tt[tt.size() / 2];
    std::printf("GEMM M=%d K=%d N=%d tiles=%dx%dx%d threads=%d | naive %.2f ms (%.1f GFLOP/s) | tiled %.2f ms (%.1f GFLOP/s) | speedup %.2fx | maxdiff %.2e\n",
                M, K, N, g_tiles.mc, g_tiles.nc, g_tiles.kc, n_threads(), mn, gflop / mn * 1e3, mt, gflop / mt * 1e3, mn / mt, maxdiff);
    return 0;
}

// ---------------------------------------------------------------- driver
static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::stoi(tok));
    return ids;
}

// Greedy generation + timing for any model type (Gpt2 or Llama) and its tokenizer.
template <class Model, class Tok, class LoadFn>
static int generate(Model& model, Tok& tok, const std::string&, LoadFn load, const std::string& prompt,
                    const std::string& ids_arg, int n_new, int runs, int warmup) {
    const double rss0 = rss_mb();
    load();
    const double rss1 = rss_mb();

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
    for (int t : out) {
        std::string piece = tok.decode(t);
        for (char& ch : piece) if (ch == '\n') ch = ' ';  // keep TEXT on one line
        std::printf("%s", piece.c_str());
    }
    if (g_prof_on) {
        double tot = 0;
        for (double v : g_prof) tot += v;
        for (int i = 0; i < P_COUNT; ++i)
            if (g_prof[i] > 0) std::fprintf(stderr, "PROFILE %-16s %9.1f ms  %5.1f%%\n", kProfNames[i], g_prof[i], 100 * g_prof[i] / tot);
    }
    std::printf("\nRSS_MB before_load=%.1f after_load=%.1f peak_end=%.1f proj_weights=%.1f\n", rss0, rss1, rss_mb(),
                model.proj_bytes / 1048576.0);
    return 0;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/gpt2", prompt, ids_arg, bench_shape;
    int n_new = 32, runs = 3, warmup = 1, threads = 1, max_ctx = 2048;
    bool int8 = false, use_gpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--model") model_dir = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--n") n_new = std::stoi(next());
        else if (a == "--runs") runs = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--bench-gemm") bench_shape = next();
        else if (a == "--int8") int8 = true;
        else if (a == "--ctx") max_ctx = std::stoi(next());
        else if (a == "--gpu") use_gpu = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }

    g_tiles.mc = env_int("TILE_MC", g_tiles.mc);
    g_tiles.nc = env_int("TILE_NC", g_tiles.nc);
    g_tiles.kc = env_int("TILE_KC", g_tiles.kc);
    ThreadPool pool(threads);
    if (threads > 1) g_pool = &pool;
    if (!bench_shape.empty()) {
        std::vector<int> d = parse_ids(bench_shape);
        return bench_gemm(d.at(0), d.at(1), d.at(2));
    }

    std::ifstream cf(model_dir + "/config.json");
    if (!cf) throw std::runtime_error("cannot open " + model_dir + "/config.json");
    std::stringstream ss; ss << cf.rdbuf();
    const std::string arch = json::parse(ss.str())["model_type"].str;
    if (use_gpu) {
#ifdef USE_CUDA
        gpu::init();
        // Weights are loaded and quantized on the CPU, uploaded, and the host copies freed.
        auto report = [] { std::printf("GPU_MB used=%.1f\n", gpu::used_bytes() / 1048576.0); };
        if (arch == "gpt2") {
            GpuGpt2 model; Gpt2Tokenizer tok;
            auto load = [&] { { Gpt2 host; host.int8 = int8; host.load(model_dir); model.upload(host); } tok.load(model_dir); report(); };
            return generate(model, tok, model_dir, load, prompt, ids_arg, n_new, runs, warmup);
        }
        if (arch == "llama") {
            GpuLlama model; LlamaVocab tok;
            auto load = [&] { { Llama host; host.int8 = int8; host.load(model_dir, max_ctx); model.upload(host, 512); } tok.load(model_dir); report(); };
            return generate(model, tok, model_dir, load, prompt, ids_arg, n_new, runs, warmup);
        }
        throw std::runtime_error("unsupported model_type " + arch);
#else
        throw std::runtime_error("--gpu needs a build with -DUSE_CUDA (see README)");
#endif
    }
    if (arch == "gpt2") {
        Gpt2 model; model.int8 = int8;
        Gpt2Tokenizer tok;
        return generate(model, tok, model_dir, [&] { model.load(model_dir); tok.load(model_dir); }, prompt, ids_arg, n_new, runs, warmup);
    }
    if (arch == "llama") {
        Llama model; model.int8 = int8;
        LlamaVocab tok;
        return generate(model, tok, model_dir, [&] { model.load(model_dir, max_ctx); tok.load(model_dir); }, prompt, ids_arg, n_new, runs, warmup);
    }
    throw std::runtime_error("unsupported model_type " + arch);
}
