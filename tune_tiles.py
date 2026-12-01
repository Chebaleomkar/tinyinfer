"""Sweep GEMM tile sizes (TILE_MC/NC/KC env vars).

Measures with the engine's in-process --bench-gemm mode on the four GPT-2 prefill matmul
shapes for a 117-token prompt (qkv, attn proj, fc, mlp proj). In-process timing avoids
the run-to-run clock noise of whole-model runs on this laptop.
Usage: python tune_tiles.py [--threads 1] [--core 2]
"""
import argparse
import itertools
import os
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--core", default="2")
ap.add_argument("--m", type=int, default=117)
ap.add_argument("--mc", default="48,96,144,192")
ap.add_argument("--nc", default="64,128,256,512")
ap.add_argument("--kc", default="128,256,384,768")
a = ap.parse_args()

SHAPES = [(a.m, 768, 2304), (a.m, 768, 768), (a.m, 768, 3072), (a.m, 3072, 768)]
results = []
for mc, nc, kc in itertools.product(*(map(int, x.split(",")) for x in (a.mc, a.nc, a.kc))):
    env = {**os.environ, "TILE_MC": str(mc), "TILE_NC": str(nc), "TILE_KC": str(kc)}
    total, parts = 0.0, []
    for m, k, n in SHAPES:
        out = subprocess.run(["taskset", "-c", a.core, "./engine", "--threads", str(a.threads),
                              "--bench-gemm", f"{m},{k},{n}"], capture_output=True, text=True, env=env).stdout
        ms = float(re.search(r"tiled ([\d.]+) ms", out).group(1))
        total += ms
        parts.append(ms)
    results.append((total, mc, nc, kc))
    print(f"MC={mc:>4} NC={nc:>4} KC={kc:>4}  one-layer matmul time={total:7.2f} ms  "
          f"(qkv {parts[0]:.2f}, proj {parts[1]:.2f}, fc {parts[2]:.2f}, mlp_proj {parts[3]:.2f})", flush=True)

results.sort()
print("\nbest 5:")
for t, mc, nc, kc in results[:5]:
    print(f"  MC={mc} NC={nc} KC={kc}: {t:.2f} ms per layer")
print("worst:", f"MC={results[-1][1]} NC={results[-1][2]} KC={results[-1][3]}: {results[-1][0]:.2f} ms")
