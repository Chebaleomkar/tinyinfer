# Results

All numbers are measured on the machine below, copied from `results/<label>.json` by
`make_tables.py`. Medians of 3 timed runs after 1 warmup, greedy, 32 new tokens.

## Setup

- CPU: AMD Ryzen 5 4600H (Zen 2), 6 cores / 12 threads, AVX2 + FMA, no AVX-512.
  L1d 32 KB and L2 512 KB per core, 2 x 4 MB L3. Laptop: `schedutil` governor with boost
  enabled, so clocks move between 1.4 and ~4 GHz. Expect roughly ±10% run-to-run noise on
  whole-model timings.
- RAM: 22 GB. OS: Linux 7.0. Compiler: g++ 15.2.0.
- PyTorch 2.15.0+cpu, transformers 5.24.1, Python 3.12, fp32.
- Pinning: 1-thread runs use `taskset -c 2`. 6-thread runs use `taskset -c 0,2,4,6,8,10`,
  which is one logical CPU per physical core. Both engines get the same CPUs and the
  same thread count (`torch.set_num_threads`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`).
- TTFT is prefill plus argmax of the first token. Decode tok/s is 31 tokens divided by the
  time of the 31 single-token steps that follow.
- Both engines compute logits only for the last position during prefill. PyTorch does this
  with `logits_to_keep=1`.
- Correctness gate: the C++ greedy tokens must equal HF `generate(do_sample=False)` for all
  32 tokens on all 3 prompts, with EOS disabled because the C++ loop never stops early.
  The C++ tokenizer's prompt ids must also equal the HF tokenizer's.
- Prompts are 6, 33 and 117 GPT-2 tokens (`run_all.py: PROMPTS`).

## Milestone 1: tiled matmul for prefill (GPT-2 124M, fp32)

**Gate: PASS.** Every row matches HF 32/32. TTFT on the 117-token prompt at 1 thread went
from 2320.1 ms to 266.0 ms. Decode at 1 thread went from 18.8–21.2 tok/s to 35.8–40.5 tok/s.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| baseline_O3 | 1 | 6 | 131.8 | 79.7 | 21.2 | 28.6 | 32/32 |
| baseline_O3 | 1 | 33 | 607.8 | 134.3 | 20.8 | 30.9 | 32/32 |
| baseline_O3 | 1 | 117 | 2320.1 | 396.4 | 18.8 | 27.7 | 32/32 |
| baseline_native | 1 | 6 | 139.6 | 81.9 | 19.2 | 29.4 | 32/32 |
| baseline_native | 1 | 33 | 558.5 | 133.3 | 21.5 | 30.9 | 32/32 |
| baseline_native | 1 | 117 | 1890.2 | 361.7 | 21.3 | 29.4 | 32/32 |
| m1_tiled_t1 | 1 | 6 | 46.2 | 79.9 | 36.3 | 27.5 | 32/32 |
| m1_tiled_t1 | 1 | 33 | 117.6 | 153.3 | 35.8 | 27.6 | 32/32 |
| m1_tiled_t1 | 1 | 117 | 266.0 | 357.0 | 40.5 | 27.1 | 32/32 |
| m1_tiled_t6 | 6 | 6 | 19.5 | 59.6 | 59.8 | 30.2 | 32/32 |
| m1_tiled_t6 | 6 | 33 | 34.4 | 64.6 | 55.3 | 23.7 | 32/32 |
| m1_tiled_t6 | 6 | 117 | 74.7 | 135.7 | 59.2 | 30.5 | 32/32 |

What each row is:

- `baseline_O3`: naive m-k-n matmul, scalar dot products, `-O3`.
- `baseline_native`: the same code built with `-O3 -march=native`.
- `m1_tiled_*`: the Milestone 1 code. It has:
  - the blocked GEMM for prefill (S > 1) with an AVX2 6x16 micro-kernel (scalar fallback
    under `#ifndef __AVX2__`);
  - an AVX2 `dot()` for the LM head and the attention scores;
  - a `std::thread` pool.

  The decode matvec (S = 1) is still the original k-n streaming loop. The only change to it
  is that its output columns are split across threads.

Where the decode gain at 1 thread comes from: the matvec is unchanged. The gain comes from
the LM head. Without `-ffast-math`, GCC cannot vectorize a float reduction, so the original
50257 x 768 scalar dot loop ran unvectorized. The explicit AVX2 `dot()` vectorizes it.

### Tile-size tuning (`tune_tiles.py`, 1 thread, in-process `--bench-gemm`)

The sweep measures the four GPT-2 prefill shapes for a 117-token prompt (qkv 768→2304,
proj 768→768, fc 768→3072, mlp_proj 3072→768). Values are the median time of one layer's
four matmuls. The full log is `results/tune_1thread.txt`.

| tiles MC x NC x KC | one-layer matmul ms |
|---|---|
| 64 x 64 x 64 (starting point) | 20.05 |
| 96 x 256 x 256 (**chosen default**) | 18.42 |
| 96 x 128 x 256 | 18.52 |
| 48 x 256 x 256 | 18.58 |
| 192 x 512 x 768 (worst) | 22.20 |

The landscape is flat, with a 20% spread between best and worst. KC = 256 appears in 4 of
the top 5. A 256 x 16 fp32 B micro-panel is 16 KB, so it fits in the 32 KB L1 together with
the 6 KB A panel.

What I tried, in order:

1. **Tiled GEMM with an `__m256 c[6][2]` accumulator array.** This gave about 47 GFLOP/s,
   5x faster than naive (about 9 GFLOP/s). Tile sizes barely mattered: whole-model TTFT for
   the 117-token prompt stayed between 421 and 500 ms across 120 configurations.
2. **Packing A per column task.** This was slower: the 64³ configuration went from 453 ms to
   550 ms. Each column-block task re-packed all of A, which is 48 times per matmul for `fc`
   at NC = 64.
3. **Packing A once per GEMM, shared by all tasks.** About the same as step 1.
4. **Reading the assembly (`g++ -S`).** GCC had kept the accumulator array on the stack and
   stored all 12 accumulators after every FMA. Rewriting the full 6x16 kernel with 12 named
   `__m256` locals raised it to **85–90 GFLOP/s**, about 9x naive and roughly 70% of the
   ~125 GFLOP/s single-core FMA peak. The result is bit-identical to the naive loop
   (`maxdiff 0`).
5. **Re-sweeping tile sizes on the fixed kernel.** That sweep is the table above.

Profile of a 117-token prefill (`PROFILE=1`) before step 4: matmul 88%, GELU 7% (scalar
`std::tanh`), attention 3%, LM head 2%.

## Milestone 2: int8 weight-only quantization (GPT-2 124M)

`--int8` quantizes `attn_w`, `proj_w`, `fc_w` and `mlp_proj_w` at load time:

- symmetric, one fp32 scale per output channel, so `w ~= q * scale` with `q` in [-127, 127];
- embeddings, the tied LM head, layernorms and biases stay fp32;
- activations stay fp32. Dequantization is fused into the kernels: the decode matvec
  converts int8 to fp32 in registers, and the prefill GEMM converts while packing B. The
  per-channel scale is applied once, after the full K reduction.

The fp32 rows were re-measured in the same session as the int8 rows.

**Gate:**

- First generated token equals the fp32 engine on all 3 prompts: **PASS**. The fp32 engine
  matches HF 32/32, so "match vs HF" below is also the match against the fp32 engine.
- Token match over 32 tokens: **78/96 (81%)**, not 100%. The prompts stay identical for
  29, 17 and 32 tokens respectively. After the first divergence the two continuations are
  different texts. Example, 33-token prompt at token 17: fp32 gives "...was the first",
  int8 gives "..., which was". This is a near-tie between two fluent continuations.
- Memory, from `/proc/self/status` VmRSS and the engine's own byte count:

| | fp32 | int8 | ratio |
|---|---|---|---|
| projection weights (4 per layer x 12) | 324.0 MB | 81.3 MB | 3.99x |
| process RSS after load | 551.4 MB | 308.5 MB | 1.79x |
| process RSS at end of generation | 569.9 MB | 327.9 MB | 1.74x |

  The prompt's target of "about 548 MB to about 160 MB total" cannot be reached while the
  embeddings stay fp32:
  - `wte` (50257 x 768) alone is 154 MB;
  - the KV cache (12 layers x 1024 positions x 768 x 2 x 4 B) is 75 MB.

  The 4x applies to the quantized weights only.

- Decode improves at both thread counts. At 1 thread: 40.0–42.9 to 61.6–72.3 tok/s. At
  6 threads: 59.5–64.0 to 146.1–149.3 tok/s.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m2_fp32_t1 | 1 | 6 | 48.6 | 70.7 | 42.9 | 31.6 | 32/32 |
| m2_fp32_t1 | 1 | 33 | 104.5 | 134.1 | 42.3 | 31.4 | 32/32 |
| m2_fp32_t1 | 1 | 117 | 275.7 | 357.8 | 40.0 | 30.2 | 32/32 |
| m2_int8_t1 | 1 | 6 | 27.0 | 72.5 | 72.3 | 30.4 | 29/32 |
| m2_int8_t1 | 1 | 33 | 80.6 | 132.6 | 71.8 | 30.8 | 17/32 |
| m2_int8_t1 | 1 | 117 | 254.2 | 377.4 | 61.6 | 27.1 | 32/32 |
| m2_fp32_t6 | 6 | 6 | 20.0 | 59.6 | 64.0 | 32.0 | 32/32 |
| m2_fp32_t6 | 6 | 33 | 32.1 | 68.3 | 59.5 | 31.4 | 32/32 |
| m2_fp32_t6 | 6 | 117 | 68.4 | 132.6 | 60.4 | 30.4 | 32/32 |
| m2_int8_t6 | 6 | 6 | 9.7 | 52.3 | 146.1 | 31.4 | 29/32 |
| m2_int8_t6 | 6 | 33 | 22.8 | 69.6 | 149.3 | 30.6 | 17/32 |
| m2_int8_t6 | 6 | 117 | 59.3 | 141.7 | 146.2 | 29.9 | 32/32 |

### What mattered

1. **Weight layout, not arithmetic.** The first int8 matvec read the row-major [K, N] int8
   matrix 64 columns at a time, which is a strided walk down the matrix. It gave no
   speedup (decode 39.4 tok/s at 1 thread, the same as fp32). An isolated test showed:

   | access pattern on 85 MB of weights, 1 thread | bandwidth |
   |---|---|
   | int8, strided walk down the columns | 4.2 GB/s |
   | fp32, row-streaming | 16.6 GB/s |
   | int8, same kernel with the matrix in cache | 13 G weights/s |

   The fix was to store int8 weights column-blocked as `[N/64][K][64]`, so each 64-column
   strip is one sequential stream. That took decode on the 6-token prompt from 39.4 to
   65.7 tok/s at 1 thread and from 101.3 to 145.3 tok/s at 6 threads (`PROFILE=1`,
   128 tokens).
2. **The LM head is now the bottleneck.** With int8 projections at 6 threads, the fp32
   tied LM head (154 MB per token) takes 57% of decode time and the int8 matvecs take 35%.
   The int8 matvec reaches about 35 GB/s at 6 threads, close to this laptop's DRAM limit.
   Quantizing the LM head would be the next decode win. It was out of scope by spec.

## Milestone 3: LLaMA architecture

Added in `main.cpp` (`class Llama`, next to the untouched `class Gpt2`):

- RMSNorm;
- RoPE with HF's rotate_half pairing (i, i + d/2) and fp32 tables precomputed at load;
- SwiGLU MLP;
- separate q/k/v/o projections with no biases;
- grouped-query attention, with the KV cache sized to `n_kv_heads`;
- untied `lm_head`.

`config.json`'s `model_type` selects the architecture. HF `[out, in]` Linear weights are
transposed to `[in, out]` at load, so the Milestone 1 and 2 kernels (fp32 GEMM and matvec,
int8 blocked matvec and GEMM) are reused unchanged. The fp32 LLaMA path in the C++ engine
needs no PyTorch: bf16 safetensors are widened to fp32 by the loader.

**Tokenizer decision: SentencePiece encoding is deferred.** The benchmark passes ids from
the HF tokenizer (`--ids`). Reasons:

- tokenization is not on the timed path;
- TinyLlama's tokenizer is SentencePiece BPE with byte fallback, a dummy-prefix rule and a
  protobuf model file, and a subtle bug there would look like a model bug.

Decoding (id to text) is implemented by reading `tokenizer.json` with `json.hpp`.

### Gate 1: exact greedy match on hf-internal-testing/tiny-random-LlamaForCausalLM: PASS

The model has hidden 16, 4 heads of dim 4, 2 layers and vocab 32000. It has no GQA
(kv heads = heads). The outputs are not degenerate: 24, 25 and 27 distinct tokens out of 32.
`debug_compare.py` (the `DEBUG_LAYER` trace against HF `output_hidden_states`) shows
layer 0 within 4.5e-07 of HF.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m3_tiny_fp32 | 1 | 7 | 0.1 | - | 10047.2 | - | 32/32 |
| m3_tiny_fp32 | 1 | 45 | 0.3 | - | 9598.9 | - | 32/32 |
| m3_tiny_fp32 | 1 | 151 | 1.1 | - | 9572.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 7 | 0.1 | - | 11077.8 | - | 32/32 |
| m3_tiny_int8 | 1 | 45 | 0.2 | - | 10395.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 151 | 1.1 | - | 10017.5 | - | 32/32 |

### TinyLlama-1.1B-Chat-v1.0 (22 layers, 32 q heads / 4 kv heads, bf16 checkpoint)

- **C++ fp32 matches HF exactly: 32/32 on all 3 prompts at 1 and 6 threads.** This is the
  check that exercises GQA, since the tiny model has none. `debug_compare.py` agrees with HF
  to within 3.5e-06 on the first 6 values of the residual stream through layer 20.
- **C++ int8 vs HF fp32:**
  - first token matches on all 3 prompts;
  - identical prefix of 32, 18 and 16 tokens;
  - positional match 81/96.

  The 151-token prompt differs by a single word, "store, access, and share data" (fp32) versus
  "store, process, and share data" (int8), and is otherwise identical.
- Memory: int8 projections 925.5 MB versus 3696.0 MB in fp32. Process RSS after load is
  1542.8 MB versus 4313.6 MB.

Comparisons below: **C++ int8 vs PyTorch fp32** (the requested comparison) and **C++ fp32 vs
PyTorch fp32** (same precision). Both engines get the same thread count and the same pinned
cores. Prompt token counts include BOS.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m3_tinyllama_int8_t1 | 1 | 7 | 301.8 | 896.7 | 11.3 | 5.8 | 32/32 |
| m3_tinyllama_int8_t1 | 1 | 45 | 1164.5 | 1975.3 | 8.9 | 6.2 | 18/32 |
| m3_tinyllama_int8_t1 | 1 | 151 | 2923.3 | 4559.2 | 11.7 | 6.3 | 31/32 |
| m3_tinyllama_fp32_t1 | 1 | 7 | 612.8 | 828.2 | 5.1 | 6.3 | 32/32 |
| m3_tinyllama_fp32_t1 | 1 | 45 | 1290.2 | 1913.0 | 5.1 | 6.3 | 32/32 |
| m3_tinyllama_fp32_t1 | 1 | 151 | 3304.2 | 4561.8 | 5.0 | 6.2 | 32/32 |
| m3_tinyllama_int8_t6 | 6 | 7 | 78.3 | 623.2 | 31.2 | 6.3 | 32/32 |
| m3_tinyllama_int8_t6 | 6 | 45 | 247.6 | 755.0 | 31.0 | 6.4 | 18/32 |
| m3_tinyllama_int8_t6 | 6 | 151 | 744.5 | 1323.4 | 30.8 | 6.3 | 31/32 |
| m3_tinyllama_fp32_t6 | 6 | 7 | 225.2 | 582.8 | 8.0 | 6.5 | 32/32 |
| m3_tinyllama_fp32_t6 | 6 | 45 | 356.5 | 733.8 | 7.6 | 6.3 | 32/32 |
| m3_tinyllama_fp32_t6 | 6 | 151 | 868.2 | 1367.3 | 7.6 | 6.3 | 32/32 |

Notes:

- **Decode.** At 6 threads, C++ int8 decode (30.8–31.2 tok/s) reads about 0.93 GB of int8
  projections plus the 0.26 GB fp32 `lm_head` per token, about 37 GB/s. That is this
  laptop's DRAM limit.
- **C++ fp32 decode at 1 thread is slower than PyTorch** (5.0–5.1 vs 6.2–6.3 tok/s). The
  fp32 matvec is still the original k-n loop. Milestone 2 only rewrote the int8 path.
- **Noise.** The int8 1-thread decode on the 45-token prompt (8.9 tok/s) is below the other
  two prompts (11.3 and 11.7). It was not re-measured, and the number is reported as it came.

## Milestone 4: CUDA backend (GTX 1650)

The user lifted the CPU-only rule once this machine was available. The engine now has an
optional GPU backend:

- `gpu.cu` holds the kernels, with no cuBLAS and only the CUDA runtime.
- `gpu.hpp` is a plain C++ interface, so `main.cpp` still builds with g++ alone.
- `gpu_models.hpp` holds the GPU forward passes.

Weights are loaded and quantized by the CPU code, uploaded once, and the whole forward pass
runs on the GPU. Each step sends token ids in and gets one argmax back.

Build:

```sh
/usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -c gpu.cu -o gpu.o
g++ -O3 -march=native -DUSE_CUDA main.cpp gpu.o -L/usr/local/cuda/lib64 -lcudart -o engine_gpu
```

Run it with `./engine_gpu --gpu [--int8] ...` or `python run_all.py --gpu`.

**Setup:**

- GPU: GTX 1650 laptop (TU117, sm_75, 14 SMs, 4 GB). Measured with `bw.cu`:
  180 GB/s DRAM read and 2.4 TFLOP/s fp32 FMA.
- CUDA 13.1 (`/usr/local/cuda`). The machine also has Ubuntu's CUDA 12.4 `nvcc` in
  `/usr/bin`. Mixing the two fails to link, so the build uses full paths.
- PyTorch 2.15.0+cpu for the CPU reference. PyTorch **2.14.1+cu130** in `.venv-cuda`, the
  newest CUDA 13 wheel, for GPU timings.
- The reference tokens for the gate always come from CPU fp32 HF.

**Gate:**

| check | result |
|---|---|
| GPT-2 fp32 vs HF | **PASS**, 32/32 on all prompts |
| tiny-random-Llama vs HF | **PASS**, fp32 and int8 32/32 |
| GPU tokens vs CPU engine tokens | identical 32/32 on every prompt for GPT-2 fp32, GPT-2 int8 and TinyLlama int8 |

The last check confirms the GPU GQA/RoPE path, because CPU fp32 TinyLlama matches HF
exactly.

### GPT-2 124M on GPU (PyTorch timed on CUDA, fp32)

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_gpt2_fp32 | 1 | 6 | 4.1 | 6.2 | 286.8 | 174.2 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 33 | 9.6 | 8.0 | 286.3 | 173.7 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 117 | 20.1 | 14.0 | 252.7 | 169.0 | 32/32 |
| m4_gpu_gpt2_int8 | 1 | 6 | 4.0 | 7.3 | 347.2 | 147.2 | 29/32 |
| m4_gpu_gpt2_int8 | 1 | 33 | 8.9 | 8.8 | 383.4 | 174.3 | 17/32 |
| m4_gpu_gpt2_int8 | 1 | 117 | 19.0 | 14.6 | 340.8 | 173.4 | 32/32 |

### Tiny random LLaMA on GPU (gate only)

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_tiny_fp32 | 1 | 7 | 0.2 | - | 4118.5 | - | 32/32 |
| m4_gpu_tiny_fp32 | 1 | 45 | 0.3 | - | 3852.1 | - | 32/32 |
| m4_gpu_tiny_fp32 | 1 | 151 | 0.5 | - | 3187.9 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 7 | 0.2 | - | 4157.8 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 45 | 0.4 | - | 4210.6 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 151 | 0.5 | - | 3561.0 | - | 32/32 |

### TinyLlama-1.1B on GPU: C++ int8 vs PyTorch **fp16**

fp32 TinyLlama (4.4 GB) does not fit on the 4 GB card for either engine. C++ int8 uses
2257.9 MB of GPU memory.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_tinyllama_int8 | 1 | 7 | 28.7 | 419.9 | 65.0 | 56.9 | 32/32 |
| m4_gpu_tinyllama_int8 | 1 | 45 | 87.6 | 459.8 | 60.5 | 49.5 | 18/32 |
| m4_gpu_tinyllama_int8 | 1 | 151 | 280.6 | 1881.2 | 54.7 | 46.1 | 31/32 |

**Caveat on the PyTorch fp16 TTFT column.** PyTorch's fp16 prefill is consistently slow on
this card: 416–450 ms for 7 tokens over 6 repeated runs. The torch profiler shows 99% of the
time in cuBLAS `volta_*_s884gemm_fp16*` tensor-core (HMMA) kernels, at about 2.8 ms per
linear layer. The GTX 1650's TU117 chip is the Turing variant without tensor cores. So this
column reflects how fp16 GEMM behaves on this particular GPU, not PyTorch-on-GPU in general.
The decode columns (GEMV) do not have this problem.

### What it took (nsys / isolated benchmarks)

`nsys` needs its importer run by hand on this install:
`/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i x.qdstrm`.

1. **First version.** It used a 64x64 tile GEMM (4x4 per thread) for every prefill. On the
   6-token prompt the GEMM took 91.6% of the time, at 262 µs per call, because 58 of every 64
   tile rows were zeros. Fix: a multi-row split-K matvec for M ≤ 8 rows. TTFT on 6 tokens went
   from 13.4 to 3.9 ms.
2. **117-token prefill stuck at about 28 ms** for both a 4x4 and an 8x8 per-thread GEMM.
   - Raising split-K parallelism (28 to 448 blocks) did not help either.
   - An isolated GEMM benchmark showed the kernel itself capped at about 1.0–1.2 TFLOP/s,
     even at 1024³.
   - `-Xptxas -v` reported a 256-byte stack frame: `acc[8][8]` had been moved to local
     memory by a non-unrolled epilogue loop.
   - Shared-memory stores of transposed A had a 16-way bank conflict (row stride of 64
     floats).
   - Fix: unrolled epilogue, +4 padding and `float4` global loads. The 1024³ GEMM went from
     1.1 to 1.57 TFLOP/s.
   - A sweep over the split-K block target (28, 56, 112, 224, 448) picked 112.
3. **Attention** read one K row per thread, which is uncoalesced. Switching to one warp per
   key took it from 6.9 to 2.95 ms per 117-token prefill.
4. **Remaining gap.** PyTorch fp32 (cuBLAS) still wins GPT-2 prefill at 33 and 117 tokens
   (14.0 vs 20.1 ms at 117). The GEMM is 74% of our prefill time at about 1.2 TFLOP/s.
   Next steps would be double-buffered shared memory and larger tiles.
5. **Decode.** GPT-2 fp32 decode is 252.7–286.8 tok/s, about 3.5 ms per token against a 2.8 ms
   roofline (500 MB per token at 180 GB/s).
