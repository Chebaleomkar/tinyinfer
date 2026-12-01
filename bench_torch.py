"""PyTorch reference: same model, same prompts, fp32, pinned to 1 thread.

Prints one JSON object: reference greedy tokens (HF generate) and timings of a manual
KV-cached greedy loop measured exactly like the C++ engine (TTFT = prefill + argmax,
decode tok/s = (n-1) / time of the remaining n-1 single-token steps).
"""
import argparse
import json
import os
import time

import sys  # noqa: E402

# Thread count must be fixed before torch initializes its thread pools.
THREADS = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 1
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)


def greedy_timed(model, ids, n_new):
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(ids, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        t1 = time.perf_counter()
        past = out.past_key_values
        toks = [int(nxt)]
        for _ in range(n_new - 1):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            toks.append(int(nxt))
        t2 = time.perf_counter()
    return toks, (t1 - t0) * 1000.0, (n_new - 1) / (t2 - t1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated prompt token ids")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-timing", action="store_true", help="only produce reference tokens")
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.eval()
    ids = torch.tensor([[int(t) for t in a.ids.split(",")]])

    # The C++ engine never stops at EOS, so disable EOS here too (min_new_tokens would
    # instead mask the EOS logit and change the argmax).
    model.generation_config.eos_token_id = None
    with torch.inference_mode():
        gen = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=a.n, pad_token_id=0)
    ref = gen[0, ids.shape[1]:].tolist()

    res = {"ref_tokens": ref, "ttft_ms": [], "decode_tok_s": []}
    if not a.no_timing:
        for r in range(a.warmup + a.runs):
            toks, ttft, tps = greedy_timed(model, ids, a.n)
            if r >= a.warmup:
                res["ttft_ms"].append(ttft)
                res["decode_tok_s"].append(tps)
        res["loop_tokens"] = toks
    print(json.dumps(res))


if __name__ == "__main__":
    main()
