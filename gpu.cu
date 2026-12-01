// CUDA kernels for the inference engine (sm_75 / GTX 1650 tested). No cuBLAS, no other
// libraries: only the CUDA runtime.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "gpu.hpp"

#define CK(call) check((call), #call, __FILE__, __LINE__)
static void check(cudaError_t e, const char* what, const char* file, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e), file, line, what);
        std::abort();
    }
}
// Kernel launches report errors lazily; check right after each one.
#define LAUNCHED() CK(cudaGetLastError())

namespace gpu {

void init() {
    CK(cudaSetDevice(0));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::fprintf(stderr, "GPU %s sm_%d%d, %d SMs, %.1f GB\n", p.name, p.major, p.minor, p.multiProcessorCount,
                 p.totalGlobalMem / 1e9);
}
void* alloc(size_t bytes) { void* p = nullptr; CK(cudaMalloc(&p, bytes ? bytes : 4)); return p; }
void free(void* p) { if (p) CK(cudaFree(p)); }
void h2d(void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
void d2h(void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }
void sync() { CK(cudaDeviceSynchronize()); }
size_t used_bytes() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return t - f; }

// ------------------------------------------------------------------ reductions
// A warp is 32 threads that execute together; __shfl_xor_sync swaps registers between them,
// so a warp-wide sum takes 5 steps with no shared memory.
__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Block-wide reduction: reduce inside each warp, park one value per warp in shared memory,
// then let warp 0 reduce those. Every thread gets the result.
template <bool MAX>
__device__ float block_reduce(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();  // sh may still be in use by a previous reduction
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    v = threadIdx.x < nw ? sh[threadIdx.x] : (MAX ? -INFINITY : 0.0f);
    if (wid == 0) v = MAX ? warp_max(v) : warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

// ------------------------------------------------------------------ simple kernels
__global__ void embed_k(float* x, const int* toks, const float* table, const float* pos_table, int C, int pos0) {
    const int s = blockIdx.x;
    const float* e = table + (size_t)toks[s] * C;
    const float* p = pos_table ? pos_table + (size_t)(pos0 + s) * C : nullptr;
    for (int i = threadIdx.x; i < C; i += blockDim.x) x[(size_t)s * C + i] = e[i] + (p ? p[i] : 0.0f);
}
void embed(float* x, const int* toks, const float* table, const float* pos_table, int S, int C, int pos0) {
    embed_k<<<S, 256>>>(x, toks, table, pos_table, C, pos0);
    LAUNCHED();
}

// One block per row.
__global__ void layernorm_k(float* out, const float* x, const float* g, const float* b, int C, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * C;
    float* o = out + (size_t)blockIdx.x * C;
    float s = 0;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i];
    const float mean = block_reduce<false>(s, sh) / C;
    float v = 0;
    for (int i = threadIdx.x; i < C; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float inv = rsqrtf(block_reduce<false>(v, sh) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) o[i] = (xr[i] - mean) * inv * g[i] + b[i];
}
void layernorm(float* out, const float* x, const float* g, const float* b, int M, int C, float eps) {
    layernorm_k<<<M, 256>>>(out, x, g, b, C, eps);
    LAUNCHED();
}

__global__ void rmsnorm_k(float* out, const float* x, const float* w, int C, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * C;
    float* o = out + (size_t)blockIdx.x * C;
    float s = 0;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i] * xr[i];
    const float inv = rsqrtf(block_reduce<false>(s, sh) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) o[i] = w[i] * (xr[i] * inv);
}
void rmsnorm(float* out, const float* x, const float* w, int M, int C, float eps) {
    rmsnorm_k<<<M, 256>>>(out, x, w, C, eps);
    LAUNCHED();
}

static int blocks_for(size_t n, int t = 256) { return (int)((n + t - 1) / t); }

__global__ void gelu_k(float* x, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { const float v = x[i]; x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))); }
}
void gelu_new(float* x, size_t n) { gelu_k<<<blocks_for(n), 256>>>(x, n); LAUNCHED(); }

__global__ void silu_mul_k(float* g, const float* u, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}
void silu_mul(float* g, const float* u, size_t n) { silu_mul_k<<<blocks_for(n), 256>>>(g, u, n); LAUNCHED(); }

__global__ void add_k(float* x, const float* y, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
void add(float* x, const float* y, size_t n) { add_k<<<blocks_for(n), 256>>>(x, y, n); LAUNCHED(); }

__global__ void rope_k(float* v, const float* cs, const float* sn, int n_heads, int hd, int pos0) {
    const int s = blockIdx.x, half = hd / 2;
    const float* c = cs + (size_t)(pos0 + s) * half;
    const float* sv = sn + (size_t)(pos0 + s) * half;
    for (int j = threadIdx.x; j < n_heads * half; j += blockDim.x) {
        const int h = j / half, i = j % half;
        float* p = v + ((size_t)s * n_heads + h) * hd;
        const float a = p[i], b = p[i + half];
        p[i] = a * c[i] - b * sv[i];
        p[i + half] = b * c[i] + a * sv[i];
    }
}
void rope(float* v, const float* cos_tab, const float* sin_tab, int S, int n_heads, int hd, int pos0) {
    rope_k<<<S, 128>>>(v, cos_tab, sin_tab, n_heads, hd, pos0);
    LAUNCHED();
}

void copy_rows(float* dst, int dst_pitch, const float* src, int src_pitch, int width, int rows) {
    CK(cudaMemcpy2DAsync(dst, dst_pitch * sizeof(float), src, src_pitch * sizeof(float), width * sizeof(float), rows,
                         cudaMemcpyDeviceToDevice));
}

// ------------------------------------------------------------------ GEMM (prefill)
// C[M,N] = A[M,K] @ B[K,N]. Each 256-thread block computes a 64x64 tile of C; each thread
// owns a 4x4 sub-tile spread with stride 16 (rows ty+16i, cols tx+16j), so neighbouring
// threads touch neighbouring shared-memory banks and global addresses. K is walked in
// slices of 16: the block stages A[64x16] and B[16x64] in shared memory once, and every
// thread then reuses each staged value 4 times from registers.
constexpr int TM = 64, TN = 64, TK = 16;

__device__ inline float to_f(float v) { return v; }
__device__ inline float to_f(int8_t v) { return (float)v; }
__device__ inline void load4(const float* p, float w[4]) { const float4 v = *reinterpret_cast<const float4*>(p); w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
__device__ inline void load4(const int8_t* p, float w[4]) { const char4 v = *reinterpret_cast<const char4*>(p); w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }

// Split-K: blockIdx.z covers K range [z * k_per, (z + 1) * k_per). With more than one split
// the raw sums go to part[z][M][N] and splitk_reduce_k applies scale and bias.
template <class TB>
__global__ void gemm_k(float* C, float* part, const float* A, const TB* B, const float* bias, const float* scale,
                       int M, int K, int N, int k_per) {
    __shared__ float As[TK][TM + 1];
    __shared__ float Bs[TK][TN];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    const int kb = blockIdx.z * k_per, ke = min(K, kb + k_per);
    float acc[4][4] = {};
    for (int k0 = kb; k0 < ke; k0 += TK) {
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int ar = idx / TK, ak = idx % TK;          // A tile: 64 rows x 16 k
            const int gr = row0 + ar, gk = k0 + ak;
            As[ak][ar] = (gr < M && gk < ke) ? A[(size_t)gr * K + gk] : 0.0f;
            const int bk = idx / TN, bc = idx % TN;          // B tile: 16 k x 64 cols
            const int gk2 = k0 + bk, gc = col0 + bc;
            Bs[bk][bc] = (gk2 < ke && gc < N) ? to_f(B[(size_t)gk2 * N + gc]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[kk][ty + 16 * i]; b[i] = Bs[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + ty + 16 * i, c = col0 + tx + 16 * j;
            if (r < M && c < N) {
                float v = acc[i][j];
                if (part) { part[((size_t)blockIdx.z * M + r) * N + c] = v; continue; }
                if (scale) v *= scale[c];
                if (bias) v += bias[c];
                C[(size_t)r * N + c] = v;
            }
        }
}

// Same tile (64x64, K slices of 16) computed by 64 threads that each own an 8x8 block of
// rows ty*8.. and cols tx*8..: per k step a thread does 4 float4 shared loads for 64 FMAs
// (gemm_k: 8 scalar loads for 16 FMAs), so shared-memory bandwidth stops being the limit.
template <class TB>
__global__ void __launch_bounds__(64) gemm8_k(float* C, float* part, const float* A, const TB* B, const float* bias,
                                             const float* scale, int M, int K, int N, int k_per) {
    // +4 padding: A is stored transposed, and without it the 16 threads writing one column
    // all hit the same bank (row stride 64 floats = 0 mod 32 banks) and serialize.
    __shared__ __align__(16) float As[TK][TM + 4];
    __shared__ __align__(16) float Bs[TK][TN];
    const int tid = threadIdx.x, tx = tid % 8, ty = tid / 8;
    const int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    const int kb = blockIdx.z * k_per, ke = min(K, kb + k_per);
    const bool vec = (K % 4 == 0) && (N % 4 == 0);
    float acc[8][8] = {};
    for (int k0 = kb; k0 < ke; k0 += TK) {
        // Stage A[64 x 16] and B[16 x 64] with 4-wide loads: 256 vectors each, 4 per thread.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 64;
            const int ar = idx / 4, ak = (idx % 4) * 4;       // A: row ar, k ak..ak+3
            const int gr = row0 + ar, gk = k0 + ak;
            float a4[4];
            if (vec && gr < M && gk + 3 < ke) {
                const float4 v = *reinterpret_cast<const float4*>(A + (size_t)gr * K + gk);
                a4[0] = v.x; a4[1] = v.y; a4[2] = v.z; a4[3] = v.w;
            } else {
                for (int j = 0; j < 4; ++j) a4[j] = (gr < M && gk + j < ke) ? A[(size_t)gr * K + gk + j] : 0.0f;
            }
            for (int j = 0; j < 4; ++j) As[ak + j][ar] = a4[j];
            const int bk = idx / 16, bc = (idx % 16) * 4;      // B: k bk, cols bc..bc+3
            const int gk2 = k0 + bk, gc = col0 + bc;
            float b4[4];
            if (vec && gk2 < ke && gc + 3 < N) load4(B + (size_t)gk2 * N + gc, b4);
            else for (int j = 0; j < 4; ++j) b4[j] = (gk2 < ke && gc + j < N) ? to_f(B[(size_t)gk2 * N + gc + j]) : 0.0f;
            *reinterpret_cast<float4*>(&Bs[bk][bc]) = make_float4(b4[0], b4[1], b4[2], b4[3]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[kk][ty * 8]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[kk][ty * 8 + 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[kk][tx * 8]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[kk][tx * 8 + 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    // Fully unrolled so acc[i][j] uses compile-time indices: registers cannot be indexed at
    // run time, and one runtime-indexed access moves the whole array to (slow) local memory.
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = row0 + ty * 8 + i, c = col0 + tx * 8 + j;
            if (r < M && c < N) {
                float v = acc[i][j];
                if (part) { part[((size_t)blockIdx.z * M + r) * N + c] = v; continue; }
                if (scale) v *= scale[c];
                if (bias) v += bias[c];
                C[(size_t)r * N + c] = v;
            }
        }
}

static int g_gemm_variant = 0;  // GPU_GEMM=4 or 8 (default 8)

// ------------------------------------------------------------------ matvec (decode)
// y = x @ W for one row x. A block covers 64 output columns with 16 column-groups x 16
// k-slices; each thread handles 4 adjacent columns (one float4 / char4 load per k). With few
// columns (e.g. N = 768) that alone would leave most SMs idle, so K is also split across
// gridDim.y blocks; the partial sums go to a scratch buffer and a second kernel adds them in
// a fixed order (deterministic, unlike atomicAdd).
constexpr int MV_COLS = 64, MV_KS = 16;


// R rows of x at once (R <= 8): every weight loaded is used R times, so short prompts cost
// about one pass over the weights instead of wasting a 64-row GEMM tile.
template <class TB, int R>
__global__ void matvec_k(float* part, const float* x, const TB* W, int K, int N, int k_per_split) {
    __shared__ float red[MV_KS][R][MV_COLS];
    const int cg = threadIdx.x % 16, ks = threadIdx.x / 16;
    const int c = blockIdx.x * MV_COLS + cg * 4;
    const int k0 = blockIdx.y * k_per_split, k1 = min(K, k0 + k_per_split);
    float acc[R][4] = {};
    for (int k = k0 + ks; k < k1; k += MV_KS) {
        float w[4];
        if (c + 3 < N) load4(W + (size_t)k * N + c, w);
        else for (int j = 0; j < 4; ++j) w[j] = c + j < N ? to_f(W[(size_t)k * N + c + j]) : 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float xv = x[(size_t)r * K + k];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][j] = fmaf(xv, w[j], acc[r][j]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < 4; ++j) red[ks][r][cg * 4 + j] = acc[r][j];
    __syncthreads();
    for (int t = threadIdx.x; t < R * MV_COLS; t += blockDim.x) {
        const int r = t / MV_COLS, cc = t % MV_COLS, col = blockIdx.x * MV_COLS + cc;
        float s = 0;
        for (int i = 0; i < MV_KS; ++i) s += red[i][r][cc];
        if (col < N) part[((size_t)blockIdx.y * R + r) * N + col] = s;
    }
}

// y[M, N] = (sum over splits of part[split][M][N]) * scale + bias, in a fixed order.
__global__ void splitk_reduce_k(float* y, const float* part, const float* bias, const float* scale, int M, int N, int splits) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * N) return;
    const int c = (int)(idx % N);
    float s = 0;
    for (int i = 0; i < splits; ++i) s += part[(size_t)i * M * N + idx];
    if (scale) s *= scale[c];
    if (bias) s += bias[c];
    y[idx] = s;
}

static float* g_part = nullptr;
static size_t g_part_cap = 0;

static float* part_buf(size_t n) {
    if (n > g_part_cap) { free(g_part); g_part_cap = n; g_part = (float*)alloc(n * sizeof(float)); }
    return g_part;
}

// Number of K splits so that the grid has at least `target` blocks; k_per is rounded to `align`.
static int choose_splits(int blocks, int K, int target, int align, int* k_per) {
    int splits = max(1, min((target + blocks - 1) / blocks, K / 64));
    *k_per = ((K + splits - 1) / splits + align - 1) / align * align;
    return (K + *k_per - 1) / *k_per;
}

template <class TB, int R>
static void matvec_t(float* y, const float* x, const TB* W, const float* scale, const float* bias, int K, int N) {
    // Aim for >= 112 blocks (8 per SM) so enough loads are in flight to saturate DRAM.
    const int col_blocks = (N + MV_COLS - 1) / MV_COLS;
    int k_per;
    const int splits = choose_splits(col_blocks, K, 112, MV_KS, &k_per);
    float* part = part_buf((size_t)splits * R * N);
    matvec_k<TB, R><<<dim3(col_blocks, splits), 256>>>(part, x, W, K, N, k_per);
    LAUNCHED();
    splitk_reduce_k<<<blocks_for((size_t)R * N), 256>>>(y, part, bias, scale, R, N, splits);
    LAUNCHED();
}

template <class TB>
static void linear_t(float* y, const float* x, const TB* W, const float* scale, const float* bias, int M, int K, int N) {
    switch (M) {
        case 1: return matvec_t<TB, 1>(y, x, W, scale, bias, K, N);
        case 2: return matvec_t<TB, 2>(y, x, W, scale, bias, K, N);
        case 3: return matvec_t<TB, 3>(y, x, W, scale, bias, K, N);
        case 4: return matvec_t<TB, 4>(y, x, W, scale, bias, K, N);
        case 5: return matvec_t<TB, 5>(y, x, W, scale, bias, K, N);
        case 6: return matvec_t<TB, 6>(y, x, W, scale, bias, K, N);
        case 7: return matvec_t<TB, 7>(y, x, W, scale, bias, K, N);
        case 8: return matvec_t<TB, 8>(y, x, W, scale, bias, K, N);
        default: break;
    }
    // Tiled GEMM, split along K when the M x N grid alone has too few blocks (< 2 per SM).
    const int nb = (N + TN - 1) / TN, mb = (M + TM - 1) / TM;
    int k_per;
    // 112 blocks (8 per SM) won a sweep over 28..448 on the GTX 1650 (see RESULTS.md).
    static const int target = getenv("GPU_GEMM_BLOCKS") ? atoi(getenv("GPU_GEMM_BLOCKS")) : 112;
    const int splits = choose_splits(nb * mb, K, target, TK, &k_per);
    float* part = splits > 1 ? part_buf((size_t)splits * M * N) : nullptr;
    if (!g_gemm_variant) g_gemm_variant = getenv("GPU_GEMM") ? atoi(getenv("GPU_GEMM")) : 8;
    if (g_gemm_variant == 4) gemm_k<TB><<<dim3(nb, mb, splits), 256>>>(y, part, x, W, bias, scale, M, K, N, k_per);
    else gemm8_k<TB><<<dim3(nb, mb, splits), 64>>>(y, part, x, W, bias, scale, M, K, N, k_per);
    LAUNCHED();
    if (part) {
        splitk_reduce_k<<<blocks_for((size_t)M * N), 256>>>(y, part, bias, scale, M, N, splits);
        LAUNCHED();
    }
}

void linear(float* y, const float* x, const float* Wf, const int8_t* Wq, const float* scale, const float* bias,
            int M, int K, int N) {
    if (Wq) linear_t(y, x, Wq, scale, bias, M, K, N);
    else linear_t(y, x, Wf, nullptr, bias, M, K, N);
}

// ------------------------------------------------------------------ attention
// One 128-thread block per (head, query). Scores for all T keys live in shared memory.
// Scores: one warp per key, lanes split the head dimension, so each warp reads one
// contiguous K row (coalesced) and combines with a shuffle sum.
// Output: thread t handles dim (t % hd) for keys t' = t / hd (mod 128 / hd), then the
// 128 / hd partial sums per dim are added.
constexpr int ATT_T = 128;

__global__ void attention_k(float* out, int out_stride, const float* q, int q_stride, const float* kc, const float* vc,
                            int kv_stride, int H, int KVH, int hd, int pos0, float scale) {
    extern __shared__ float sm[];
    const int h = blockIdx.x, s = blockIdx.y, kvh = h / (H / KVH), T = pos0 + s + 1;
    float* qs = sm;                 // [hd]
    float* red = qs + hd;           // [ATT_T]
    float* sc = red + ATT_T;        // [T]
    for (int i = threadIdx.x; i < hd; i += ATT_T) qs[i] = q[(size_t)s * q_stride + h * hd + i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = ATT_T / 32;
    for (int t = warp; t < T; t += n_warps) {
        const float* k = kc + (size_t)t * kv_stride + kvh * hd;
        float d = 0;
        for (int i = lane; i < hd; i += 32) d = fmaf(qs[i], k[i], d);
        d = warp_sum(d);
        if (lane == 0) sc[t] = d * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int t = threadIdx.x; t < T; t += ATT_T) mx = fmaxf(mx, sc[t]);
    mx = block_reduce<true>(mx, red);
    float sum = 0;
    for (int t = threadIdx.x; t < T; t += ATT_T) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
    const float inv = 1.0f / block_reduce<false>(sum, red);
    __syncthreads();
    const int groups = ATT_T / hd, g = threadIdx.x / hd, i = threadIdx.x % hd;
    float acc = 0;
    if (g < groups)
        for (int t = g; t < T; t += groups) acc = fmaf(sc[t], vc[(size_t)t * kv_stride + kvh * hd + i], acc);
    red[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x < hd) {
        float o = 0;
        for (int gg = 0; gg < groups; ++gg) o += red[gg * hd + threadIdx.x];
        out[(size_t)s * out_stride + h * hd + threadIdx.x] = o * inv;
    }
}

void attention(float* out, int out_stride, const float* q, int q_stride, const float* k_cache, const float* v_cache,
               int kv_stride, int S, int H, int KVH, int hd, int pos0) {
    if (hd > ATT_T || ATT_T % hd) { std::fprintf(stderr, "attention: head_dim %d unsupported\n", hd); std::abort(); }
    const size_t smem = (size_t)(hd + ATT_T + pos0 + S) * sizeof(float);
    attention_k<<<dim3(H, S), ATT_T, smem>>>(out, out_stride, q, q_stride, k_cache, v_cache, kv_stride, H, KVH, hd, pos0,
                                             1.0f / sqrtf((float)hd));
    LAUNCHED();
}

// ------------------------------------------------------------------ LM head + argmax
// One warp per vocabulary row: the 32 lanes read consecutive float4s of the row (coalesced)
// and combine with a warp shuffle sum.
__global__ void lm_head_k(float* logits, const float* x, const float* W, int V, int C) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= V) return;
    const float* w = W + (size_t)warp * C;
    float s = 0;
    if ((C & 3) == 0) {
        for (int i = lane * 4; i < C; i += 128) {
            const float4 a = *reinterpret_cast<const float4*>(x + i), b = *reinterpret_cast<const float4*>(w + i);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = lane; i < C; i += 32) s += x[i] * w[i];
    }
    s = warp_sum(s);
    if (lane == 0) logits[warp] = s;
}
void lm_head(float* logits, const float* x, const float* W, int V, int C) {
    lm_head_k<<<blocks_for((size_t)V * 32), 256>>>(logits, x, W, V, C);
    LAUNCHED();
}

__global__ void argmax_k(int* out, const float* x, int n) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > best) { best = x[i]; idx = i; }
    bv[threadIdx.x] = best; bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) { bv[threadIdx.x] = ov; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}
static int* g_argmax = nullptr;
int argmax(const float* x, int n) {
    if (!g_argmax) g_argmax = (int*)alloc(sizeof(int));
    argmax_k<<<1, 1024>>>(g_argmax, x, n);
    LAUNCHED();
    int r;
    d2h(&r, g_argmax, sizeof(int));  // cudaMemcpy waits for all queued kernels
    return r;
}

}  // namespace gpu
