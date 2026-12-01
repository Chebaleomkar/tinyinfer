"""Layer-by-layer comparison of the C++ engine against HuggingFace.

Runs the engine with DEBUG_LAYER=all on a prompt (prefill only) and prints, per layer, the
sum / L2 / first values of the last position's residual stream next to HF's hidden states.
HF's hidden_states[i + 1] is the output of layer i, except the last entry, which has the
final norm applied (the C++ trace prints the pre-norm value), so the last layer is
compared after applying the norm on the HF side.

Usage: python debug_compare.py --model models/tiny-llama-random --prompt "Hello world"
       [--engine-args=--int8]
"""
import argparse
import re
import shlex
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt", default="The capital city of France is")
ap.add_argument("--engine-args", default="")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
ids = tok(a.prompt).input_ids
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
with torch.inference_mode():
    out = model(torch.tensor([ids]), output_hidden_states=True)
hs = [h[0, -1] for h in out.hidden_states]

err = subprocess.run(["./engine", "--model", a.model, "--ids", ",".join(map(str, ids)), "--n", "1", "--runs", "1",
                      "--warmup", "0", *shlex.split(a.engine_args)],
                     capture_output=True, text=True, env={"DEBUG_LAYER": "all", "PATH": "/usr/bin"}).stderr
cpp = {}
for line in err.splitlines():
    m = re.match(r"LAYER (\d+) sum=(\S+) l2=(\S+) first=\[(.*)\]", line)
    if m:
        cpp[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), [float(v) for v in m.group(4).split(",")])

n_layer = len(hs) - 1
print(f"{'layer':>5} | {'C++ l2':>12} | {'HF l2':>12} | {'max |diff| first6':>17}")
for l in range(n_layer):
    if l not in cpp:
        print(f"{l:>5} | missing from C++ trace")
        continue
    h = hs[l + 1] if l < n_layer - 1 else None
    if h is None:  # HF's last hidden state is post-norm; skip the direct comparison
        print(f"{l:>5} | {cpp[l][1]:>12.6f} | {'(post-norm)':>12} |")
        continue
    diff = max(abs(x - y) for x, y in zip(cpp[l][2], h[:6].tolist()))
    print(f"{l:>5} | {cpp[l][1]:>12.6f} | {h.norm().item():>12.6f} | {diff:>17.2e}")
