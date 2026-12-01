// CUDA backend interface. Plain C++ (no CUDA types), so main.cpp still builds with g++ alone;
// the kernels live in gpu.cu (compiled by nvcc). All pointers are device pointers unless the
// name says host. Every op is launched on the default stream, in order.
#pragma once
#include <cstddef>
#include <cstdint>

namespace gpu {

void init();                                   // select device 0, print its name
void* alloc(size_t bytes);
void free(void* p);
void h2d(void* dst, const void* host_src, size_t bytes);
void d2h(void* host_dst, const void* src, size_t bytes);
void sync();
size_t used_bytes();                           // device memory in use (cudaMemGetInfo)

template <class T> T* upload(const T* host, size_t n) {
    T* d = static_cast<T*>(alloc(n * sizeof(T)));
    h2d(d, host, n * sizeof(T));
    return d;
}

// x[s, :] = table[toks[s], :] (+ pos_table[pos0 + s, :] when pos_table != nullptr)
void embed(float* x, const int* toks, const float* table, const float* pos_table, int S, int C, int pos0);
void layernorm(float* out, const float* x, const float* g, const float* b, int M, int C, float eps);
void rmsnorm(float* out, const float* x, const float* w, int M, int C, float eps);

// y[M, N] = x[M, K] @ W[K, N] (+ bias). W is fp32 (Wf) or int8 row-major (Wq) with a
// per-column scale. M == 1 uses a split-K matvec, M > 1 a shared-memory tiled GEMM.
void linear(float* y, const float* x, const float* Wf, const int8_t* Wq, const float* scale, const float* bias,
            int M, int K, int N);

void gelu_new(float* x, size_t n);
void silu_mul(float* g, const float* u, size_t n);         // g = silu(g) * u
void add(float* x, const float* y, size_t n);               // x += y
// Rotate pairs (i, i + hd/2) of every head of v[S, n_heads * hd] for positions pos0 + s.
void rope(float* v, const float* cos_tab, const float* sin_tab, int S, int n_heads, int hd, int pos0);
// dst[r, 0:width] = src[r, 0:width] for r < rows (row pitches in floats).
void copy_rows(float* dst, int dst_pitch, const float* src, int src_pitch, int width, int rows);
// Causal attention for S queries at positions pos0.. over the KV cache (GQA: head h reads
// kv head h / (H / KVH)). q and out rows have stride q_stride / out_stride floats.
void attention(float* out, int out_stride, const float* q, int q_stride, const float* k_cache,
               const float* v_cache, int kv_stride, int S, int H, int KVH, int hd, int pos0);
// logits[v] = dot(x, W[v, :]) for v < V (W row-major [V, C]).
void lm_head(float* logits, const float* x, const float* W, int V, int C);
int argmax(const float* x, int n);             // first index of the max; synchronizes

}  // namespace gpu
