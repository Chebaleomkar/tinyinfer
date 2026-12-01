# tinyinfer

C++ LLM inference from scratch.

A GPT-2 and LLaMA inference engine written from scratch:

- **CPU:** C++17 with no dependencies. It uses the standard library and AVX2 intrinsics
  only, with its own JSON parser, safetensors loader and BPE tokenizer.
- **GPU (optional):** hand-written CUDA kernels. It uses the CUDA runtime only, with no
  cuBLAS.
- **Benchmarking:** it is measured against PyTorch on the same machine, with the same
  prompts and the same cores.

![benchmark](docs/benchmark.png)

**Correctness gate.** A speed number counts only after the greedy output matches
HuggingFace token-for-token for 32 tokens on every bench prompt.

## Highlights

GPT-2 124M, fp32 on both sides, 117-token prompt:

| | time to first token | generation speed |
|---|---|---|
| Naive starting point, 1 CPU core | 2320 ms | 19 tok/s |
| Blocked AVX2 matmul, 1 core | **266 ms** (PyTorch 357) | **41 tok/s** (PyTorch 27) |
| Same code, 6 cores | **75 ms** (PyTorch 136) | **59 tok/s** (PyTorch 31) |
| CUDA, GTX 1650 | 20 ms (PyTorch **14**) | **253 tok/s** (PyTorch 169) |

Quantization and LLaMA:

- **int8 weights** cut the projection weights 4x (324 MB to 81 MB). GPT-2 decode on 6
  cores goes from 59.5-64.0 to 146.1-149.3 tok/s.
- **TinyLlama-1.1B** runs in 1.5 GB of RAM instead of 4.3 GB.
- **TinyLlama in fp32** matches HuggingFace exactly. That model exercises grouped-query
  attention, RoPE and SwiGLU.

PyTorch still wins GPU prefill on longer prompts. cuBLAS is better tuned than this
project's GEMM, which reaches about 1.2-1.6 TFLOP/s of the card's 2.4.

## Quick start

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # harness only
.venv/bin/python download_models.py                                  # GPT-2, tiny LLaMA, TinyLlama-1.1B

# CPU engine
g++ -O3 -march=native -std=c++17 -o engine main.cpp
./engine --model models/gpt2 --prompt "The capital city of France is" --threads 6
./engine --model models/gpt2 --prompt "The capital city of France is" --threads 6 --int8

# GPU engine (CUDA 13, sm_75; change -arch for your card)
nvcc -O3 -arch=sm_75 -c gpu.cu -o gpu.o
g++ -O3 -march=native -std=c++17 -DUSE_CUDA main.cpp gpu.o -L/usr/local/cuda/lib64 -lcudart -o engine_gpu
./engine_gpu --gpu --int8 --model models/tinyllama-1.1b --ids 1,450,7483,4272,310,3444,338

# Benchmark against PyTorch and run the correctness gate
.venv/bin/python run_all.py --threads 6 [--engine-args=--int8] [--model models/tinyllama-1.1b]
.venv/bin/python run_all.py --gpu        # needs a CUDA build of PyTorch in .venv-cuda
```

LLaMA prompts are passed as token ids (`--ids`) because there is no SentencePiece encoder;
`run_all.py` tokenizes them with HF.

Engine flags:

| flag | effect |
|---|---|
| `--threads N` | number of CPU threads |
| `--int8` | quantize the projection weights to int8 at load time |
| `--gpu` | run on the GPU |
| `--n` | number of tokens to generate |
| `--runs`, `--warmup` | timed runs and warmup runs |

Debug and tuning:

| switch | effect |
|---|---|
| `DEBUG_LAYER=all` | per-layer trace; compare with HF using `debug_compare.py` |
| `PROFILE=1` | time per operation |
| `TILE_MC`, `TILE_NC`, `TILE_KC` | CPU GEMM tile sizes |
| `--bench-gemm M,K,N` | in-process GEMM benchmark |

## How it works

**1. Cache-blocked GEMM for prefill.** The naive loop re-read each weight matrix from RAM
once per prompt token.

- A BLIS-style blocked GEMM packs A and B into contiguous panels.
- It runs a 6x16 AVX2 FMA micro-kernel that keeps 12 accumulators in registers.
- It reaches 85-90 GFLOP/s on one Zen 2 core, against about 9 GFLOP/s naive.
- The largest single win came from reading the assembly. GCC had kept an `__m256` array on
  the stack, and switching to named locals gave 1.8x.

**2. int8 weight-only quantization.** It is symmetric, with one scale per output channel,
and quantizes at load time. Dequantization is fused into the kernels.

- The first version gave no speedup. It walked the row-major matrix down its columns, which
  reached only 4.2 GB/s from DRAM against 16.6 GB/s for sequential reads.
- Storing weights column-blocked (`[N/64][K][64]`) fixed it.
- On 6 cores, decode now runs near this laptop's DRAM bandwidth (about 35 of 37 GB/s).

**3. LLaMA.** The `Llama` class sits next to the untouched GPT-2 class and reuses the same
kernels:

- RMSNorm and RoPE (HF's rotate-half convention);
- SwiGLU MLP;
- separate q/k/v/o projections;
- grouped-query attention;
- untied LM head.

**4. CUDA backend.**

- Split-K matvec for decode and for prompts of 8 tokens or fewer.
- Shared-memory tiled GEMM (8x8 per thread, padded to avoid bank conflicts) with split-K for
  longer prompts.
- Warp-per-key attention, warp-per-row LM head, and block reductions.

The whole forward pass stays on the GPU; each step sends token ids in and gets one argmax
back. Profiling with `nsys` drove every change. `RESULTS.md` has the full story, including
the attempts that failed.

## Correctness gates that were run

| check | result |
|---|---|
| GPT-2 fp32 vs HF | 32/32 on all 3 prompts, CPU 1 and 6 threads, every milestone, and the GPU |
| GPT-2 tokenizer | prompt ids equal HF's |
| tiny-random-LlamaForCausalLM vs HF | 32/32, fp32 and int8, CPU and GPU |
| TinyLlama-1.1B fp32 vs HF | 32/32 at 1 and 6 threads; layer trace within 3.5e-6 of HF |
| int8 vs fp32 | first token always matches; identical-prefix 78/96 tokens on GPT-2, 32/18/16 on TinyLlama |
| GPU vs CPU engine | identical tokens for GPT-2 fp32, GPT-2 int8 and TinyLlama int8 |

## Hardware and method

- **Machine.** AMD Ryzen 5 4600H laptop: Zen 2, 6 cores / 12 threads, AVX2, 22 GB RAM.
- **GPU.** GTX 1650 4 GB (TU117, sm_75). Measured 180 GB/s and 2.4 TFLOP/s fp32.
- **Software.** g++ 15.2, CUDA 13.1. PyTorch 2.15.0+cpu for the CPU runs and
  2.14.1+cu130 for the GPU runs; transformers 5.24.1.
- **Pinning.** 1 thread uses CPU 2. 6 threads use CPUs 0,2,4,6,8,10, one per physical core.
  Both engines get the same cores and thread count.
- **Timing.**
  - Greedy decoding, 32 new tokens, median of 3 runs after 1 warmup.
  - Time to first token = prefill + argmax.
  - Generation speed = 31 tokens / the time of the remaining 31 steps.
  - Both engines compute only the last position's logits during prefill.
- **Noise.** The CPU boosts freely, so expect about ±10% run-to-run variation.

## Full results

Rendered from `results/*.json` by `make_tables.py`. "match vs HF" counts positions equal to
HF fp32 greedy output.

<details><summary>Milestone 1: blocked GEMM (GPT-2 fp32, CPU)</summary>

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

</details>

<details><summary>Milestone 2: int8 weights (GPT-2, CPU)</summary>

| memory | fp32 | int8 |
|---|---|---|
| projection weights | 324.0 MB | 81.3 MB |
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

</details>

<details><summary>Milestone 3: LLaMA (tiny model gate, TinyLlama-1.1B on CPU)</summary>

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m3_tiny_fp32 | 1 | 7 | 0.1 | - | 10047.2 | - | 32/32 |
| m3_tiny_fp32 | 1 | 45 | 0.3 | - | 9598.9 | - | 32/32 |
| m3_tiny_fp32 | 1 | 151 | 1.1 | - | 9572.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 7 | 0.1 | - | 11077.8 | - | 32/32 |
| m3_tiny_int8 | 1 | 45 | 0.2 | - | 10395.4 | - | 32/32 |
| m3_tiny_int8 | 1 | 151 | 1.1 | - | 10017.5 | - | 32/32 |

TinyLlama-1.1B. The `int8` rows compare C++ int8 against PyTorch fp32. RSS after load is
1542.8 MB for int8 and 4313.6 MB for fp32.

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

</details>

<details><summary>Milestone 4: CUDA (GTX 1650)</summary>

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_gpt2_fp32 | 1 | 6 | 4.1 | 6.2 | 286.8 | 174.2 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 33 | 9.6 | 8.0 | 286.3 | 173.7 | 32/32 |
| m4_gpu_gpt2_fp32 | 1 | 117 | 20.1 | 14.0 | 252.7 | 169.0 | 32/32 |
| m4_gpu_gpt2_int8 | 1 | 6 | 4.0 | 7.3 | 347.2 | 147.2 | 29/32 |
| m4_gpu_gpt2_int8 | 1 | 33 | 8.9 | 8.8 | 383.4 | 174.3 | 17/32 |
| m4_gpu_gpt2_int8 | 1 | 117 | 19.0 | 14.6 | 340.8 | 173.4 | 32/32 |
| m4_gpu_tiny_fp32 | 1 | 7 | 0.2 | - | 4118.5 | - | 32/32 |
| m4_gpu_tiny_fp32 | 1 | 45 | 0.3 | - | 3852.1 | - | 32/32 |
| m4_gpu_tiny_fp32 | 1 | 151 | 0.5 | - | 3187.9 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 7 | 0.2 | - | 4157.8 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 45 | 0.4 | - | 4210.6 | - | 32/32 |
| m4_gpu_tiny_int8 | 1 | 151 | 0.5 | - | 3561.0 | - | 32/32 |

TinyLlama-1.1B, C++ int8 against PyTorch **fp16**, because fp32 does not fit in 4 GB.
Caveat: on this card, PyTorch's fp16 prefill runs cuBLAS tensor-core kernels on a chip
without tensor cores (TU117), at about 2.8 ms per linear layer. Its time-to-first-token
column reflects that hardware quirk, not PyTorch on GPUs in general.

| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |
|---|---|---|---|---|---|---|---|
| m4_gpu_tinyllama_int8 | 1 | 7 | 28.7 | 419.9 | 65.0 | 56.9 | 32/32 |
| m4_gpu_tinyllama_int8 | 1 | 45 | 87.6 | 459.8 | 60.5 | 49.5 | 18/32 |
| m4_gpu_tinyllama_int8 | 1 | 151 | 280.6 | 1881.2 | 54.7 | 46.1 | 31/32 |

</details>

## Files

| file | contents |
|---|---|
| `main.cpp` | loader, CPU kernels, thread pool, GPT-2 and LLaMA models, driver |
| `tokenizer.hpp`, `json.hpp` | GPT-2 byte-level BPE; minimal JSON parser |
| `gpu.cu`, `gpu.hpp`, `gpu_models.hpp` | CUDA kernels, their plain-C++ interface, GPU forward passes |
| `run_all.py`, `bench_torch.py` | benchmark and correctness harness; PyTorch reference |
| `debug_compare.py`, `tune_tiles.py` | layer-by-layer diff against HF; GEMM tile sweep |
| `make_tables.py`, `docs/make_chart.py` | tables and chart generated from `results/*.json` |
| `RESULTS.md` | the full per-milestone log, including the attempts that failed |

## Limitations

- **No SentencePiece encoder.** LLaMA prompts are passed as ids; decoding is implemented.
- **GPT-2 tokenizer and non-ASCII text.** It approximates Unicode categories for non-ASCII
  text. The bench prompts are ASCII and are checked against HF.
- **fp32 CPU decode matvec.** It is still the simple k-n loop. PyTorch beats it on
  TinyLlama at 1 thread.
- **fp32 LM head.** It stays fp32 and dominates int8 decode time.
- **GPU GEMM.** It is behind cuBLAS, and there is no fp16 path yet.
