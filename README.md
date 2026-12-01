# inference-project

A GPT-2 and LLaMA inference engine in C++17 with **no dependencies**: the standard library
plus x86 intrinsics. The CUDA runtime is used only by the optional GPU backend. It runs greedy decoding with a KV cache, in fp32 or int8 weight-only
quantization, single- or multi-threaded (`std::thread`). It benchmarks itself against
PyTorch on the same model, the same prompts and the same pinned CPU cores.

| file | what it is |
|---|---|
| `main.cpp` | safetensors loader (F32/F16/BF16), kernels (blocked AVX2 GEMM, matvec, int8 matvec/GEMM), thread pool, GPT-2 and LLaMA models, driver |
| `tokenizer.hpp` | GPT-2 byte-level BPE (vocab.json + merges.txt) |
| `json.hpp` | minimal JSON parser (config, safetensors header, vocab) |
| `run_all.py` | builds, runs both engines on 3 fixed prompts, prints the table, runs the correctness gate |
| `bench_torch.py` | PyTorch reference (HF `generate` for reference tokens and a timed KV-cache loop) |
| `debug_compare.py` | layer-by-layer comparison of the `DEBUG_LAYER` trace against HF hidden states |
| `tune_tiles.py` | GEMM tile-size sweep |
| `make_tables.py` | renders the tables below from `results/*.json` |
| `gpu.cu`, `gpu.hpp`, `gpu_models.hpp` | optional CUDA backend: kernels, plain-C++ interface, GPU forward passes |
| `RESULTS.md` | full per-milestone log: what was tried, what won, profiles |

## Build and run

```sh
g++ -O3 -march=native -std=c++17 -o engine main.cpp
./engine --model models/gpt2 --prompt "The capital city of France is" --threads 6
./engine --model models/tinyllama-1.1b --int8 --threads 6 --ids 1,450,7483,4272,310,3444,338
python run_all.py --model models/gpt2 --threads 6 [--engine-args=--int8]   # benchmark + gate
```

Debug and tuning switches:

- `DEBUG_LAYER=all|<i>` prints the residual stream after each layer.
- `DEBUG_ATTN=<layer>` prints head-0 attention probabilities.
- `PROFILE=1` prints time per operation.
- `TILE_MC`, `TILE_NC` and `TILE_KC` set GEMM tile sizes.
- `--bench-gemm M,K,N` times the naive and tiled GEMM in-process.

## Hardware and method

- AMD Ryzen 5 4600H laptop (Zen 2, 6 cores / 12 threads, AVX2 + FMA, no AVX-512), 22 GB
  RAM, Linux 7.0.
- g++ 15.2.0 `-O3 -march=native`.
- PyTorch 2.15.0+cpu, transformers 5.24.1, fp32.
- 1-thread runs are pinned to CPU 2. 6-thread runs are pinned to CPUs 0,2,4,6,8,10, one per
  physical core. Both engines use the same cores and thread count.
- Greedy decoding, 32 new tokens, median of 3 runs after 1 warmup.
- TTFT is prefill plus the first argmax. Decode tok/s is 31 divided by the time of the
  remaining 31 steps.
- Both engines compute last-position logits only in prefill (`logits_to_keep=1` in
  PyTorch).
- The CPU boosts freely (`schedutil`), so expect about ±10% run-to-run noise.

## Correctness gates that were run

- **GPT-2 fp32**: greedy tokens equal HF `generate` 32/32 on all 3 prompts on:
  - the baseline (1 thread);
  - Milestones 1 and 2 (1 and 6 threads);
  - the final code after the LLaMA refactor (1 and 6 threads, `results/final_gpt2_*`).

  The C++ tokenizer's prompt ids equal HF's.
- **GPT-2 int8**: first token equals fp32 on all 3 prompts. Identical-prefix match is
  78/96 tokens (29, 17 and 32).
- **tiny-random-LlamaForCausalLM**: exact 32/32 on all 3 prompts in fp32 and in int8.
- **TinyLlama-1.1B fp32**: exact 32/32 on all 3 prompts at 1 and 6 threads. Layer trace
  within 3.5e-06 of HF.
- **TinyLlama-1.1B int8**: first token equals HF fp32 on all 3 prompts. Identical-prefix
  lengths are 32, 18 and 16. Positional match is 81/96.

## Milestone 1: cache-blocked GEMM for prefill (GPT-2 124M, fp32)

The milestone added:

- a BLIS-style blocked GEMM: packed A and B, a 6x16 AVX2 FMA micro-kernel, and tiles
  96x256x256 picked by sweep;
- AVX2 dot products for the LM head and attention;
- a thread pool.

The tiled GEMM runs at 85–90 GFLOP/s on one core, versus about 9 for the naive loop.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| baseline_O3 | 1 | 6 | 131.8 | 79.7 | 21.2 | 28.6 | 32/32 |
| baseline_O3 | 1 | 33 | 607.8 | 134.3 | 20.8 | 30.9 | 32/32 |
| baseline_O3 | 1 | 117 | 2320.1 | 396.4 | 18.8 | 27.7 | 32/32 |
| m1_tiled_t1 | 1 | 6 | 46.2 | 79.9 | 36.3 | 27.5 | 32/32 |
| m1_tiled_t1 | 1 | 33 | 117.6 | 153.3 | 35.8 | 27.6 | 32/32 |
| m1_tiled_t1 | 1 | 117 | 266.0 | 357.0 | 40.5 | 27.1 | 32/32 |
| m1_tiled_t6 | 6 | 6 | 19.5 | 59.6 | 59.8 | 30.2 | 32/32 |
| m1_tiled_t6 | 6 | 33 | 34.4 | 64.6 | 55.3 | 23.7 | 32/32 |
| m1_tiled_t6 | 6 | 117 | 74.7 | 135.7 | 59.2 | 30.5 | 32/32 |

`baseline_O3` is the naive engine built with `-O3`. Measured within that milestone,
`-march=native` alone took the 117-token TTFT from 2320.1 ms to 1890.2 ms (see RESULTS.md).

## Milestone 2: int8 weight-only quantization (GPT-2 124M)

Per-output-channel symmetric int8 for the four projections, stored column-blocked
`[N/64][K][64]`, with dequantization fused into the kernels. Embeddings and the tied head
stay fp32.

| memory | fp32 | int8 |
|---|---|---|
| projection weights | 324.0 MB | 81.3 MB (3.99x smaller) |
| process RSS after load | 551.4 MB | 308.5 MB |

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

"match vs HF" counts positions equal to HF fp32 greedy output.

## Milestone 3: LLaMA (RMSNorm, RoPE, SwiGLU, GQA, untied head)

Tiny-model gate:

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m3_tiny_fp32 | 1 | 7 | 0.1 | - | 10047.2 | - | 32/32 |
| m3_tiny_fp32 | 1 | 45 | 0.3 | - | 9598.9 | - | 32/32 |
| m3_tiny_fp32 | 1 | 151 | 1.1 | - | 9572.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 7 | 0.1 | - | 11077.8 | - | 32/32 |
| m3_tiny_int8 | 1 | 45 | 0.2 | - | 10395.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 151 | 1.1 | - | 10017.5 | - | 32/32 |

TinyLlama-1.1B-Chat-v1.0. Rows labelled `int8` are **C++ int8 vs PyTorch fp32**. Rows
labelled `fp32` are C++ fp32 vs PyTorch fp32.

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

| TinyLlama memory | C++ fp32 | C++ int8 |
|---|---|---|
| projection weights | 3696.0 MB | 925.5 MB |
| process RSS after load | 4313.6 MB | 1542.8 MB |

## Milestone 4: CUDA backend (GTX 1650, 4 GB)

Hand-written kernels with no cuBLAS:

- a tiled GEMM with an 8x8 per-thread tile, padded shared memory and split-K;
- a multi-row split-K matvec for 8 rows or fewer, and for decode;
- warp-per-key attention;
- a warp-per-row LM head;
- block reductions for the norms and the argmax.

Build:

```sh
/usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -c gpu.cu -o gpu.o
g++ -O3 -march=native -DUSE_CUDA main.cpp gpu.o -L/usr/local/cuda/lib64 -lcudart -o engine_gpu
python run_all.py --gpu [--engine-args=--int8] [--torch-dtype float16]
```

Gates:

- GPT-2 fp32 matches HF 32/32 on all prompts.
- tiny-random-Llama matches HF 32/32 in fp32 and int8.
- GPU tokens are identical to the CPU engine's for GPT-2 fp32, GPT-2 int8 and TinyLlama
  int8.

The measured device limits are 180 GB/s and 2.4 TFLOP/s fp32. PyTorch is 2.14.1+cu130,
timed on CUDA.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_gpt2_fp32 | 1 | 6 | 4.1 | 6.2 | 286.8 | 174.2 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 33 | 9.6 | 8.0 | 286.3 | 173.7 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 117 | 20.1 | 14.0 | 252.7 | 169.0 | 32/32 |
| m4_gpu_gpt2_int8 | 1 | 6 | 4.0 | 7.3 | 347.2 | 147.2 | 29/32 |
| m4_gpu_gpt2_int8 | 1 | 33 | 8.9 | 8.8 | 383.4 | 174.3 | 17/32 |
| m4_gpu_gpt2_int8 | 1 | 117 | 19.0 | 14.6 | 340.8 | 173.4 | 32/32 |

TinyLlama-1.1B, C++ int8 vs PyTorch **fp16**. fp32 does not fit in 4 GB. On this card
PyTorch's fp16 prefill runs cuBLAS tensor-core kernels on a chip without tensor cores
(TU117), at about 2.8 ms per linear layer. Its TTFT column reflects that hardware quirk,
not PyTorch-on-GPU in general. See RESULTS.md.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_tinyllama_int8 | 1 | 7 | 28.7 | 419.9 | 65.0 | 56.9 | 32/32 |
| m4_gpu_tinyllama_int8 | 1 | 45 | 87.6 | 459.8 | 60.5 | 49.5 | 18/32 |
| m4_gpu_tinyllama_int8 | 1 | 151 | 280.6 | 1881.2 | 54.7 | 46.1 | 31/32 |

## Known limits

- **No SentencePiece encoder.** LLaMA prompts are passed as ids. Decoding is implemented.
- **GPT-2 tokenizer non-ASCII handling.** Every non-ASCII code point is treated as a letter.
  The bench prompts are ASCII, and `run_all.py` checks ids against HF.
- **fp32 decode matvec.** It is the original k-n loop and is slower than PyTorch on
  TinyLlama at 1 thread.
- **fp32 LM head.** It stays fp32 by design and dominates int8 decode time.
- **The GPU GEMM is behind cuBLAS.** It reaches about 1.2–1.6 TFLOP/s, so PyTorch still
  wins GPT-2 fp32 prefill at 33 and 117 tokens on the GPU.
