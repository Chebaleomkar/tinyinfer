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
