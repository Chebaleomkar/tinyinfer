"""Render docs/benchmark.png from results/*.json (GPT-2 124M, fp32, 117-token prompt).

Two panels with one axis each (time to first token, decode speed), our engine vs PyTorch
at three hardware settings. Values are medians copied from the result files.
Usage: python docs/make_chart.py
"""
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = [("CPU, 1 core", "m1_tiled_t1"), ("CPU, 6 cores", "m1_tiled_t6"), ("GPU (GTX 1650)", "m4_gpu_gpt2_fp32")]
PROMPT_TOKENS = 117

OURS, TORCH = "#257de0", "#f47230"          # validated categorical slots 1 and 2 (light surface)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def row(label):
    with open(os.path.join(ROOT, "results", f"{label}.json")) as f:
        r = json.load(f)
    return next(x for x in r["rows"] if x["prompt_tokens"] == PROMPT_TOKENS)


data = {"ttft": ([], []), "tps": ([], [])}
for _, label in SETTINGS:
    x = row(label)
    data["ttft"][0].append(statistics.median(x["cpp"]["ttft_ms"]))
    data["ttft"][1].append(statistics.median(x["torch"]["ttft_ms"]))
    data["tps"][0].append(statistics.median(x["cpp"]["decode_tok_s"]))
    data["tps"][1].append(statistics.median(x["torch"]["decode_tok_s"]))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), dpi=150, facecolor=SURFACE)
panels = [("ttft", "Time to first token (ms)", "lower is better", "{:.0f}"),
          ("tps", "Generation speed (tokens/s)", "higher is better", "{:.0f}")]
w = 0.36
for ax, (key, title, sub, fmt) in zip(axes, panels):
    ours, torch = data[key]
    xs = range(len(SETTINGS))
    top = max(ours + torch)
    for dx, vals, color, name in ((-w / 2 - 0.01, ours, OURS, "My C++ engine"), (w / 2 + 0.01, torch, TORCH, "PyTorch")):
        bars = ax.bar([x + dx for x in xs], vals, width=w, color=color, edgecolor=SURFACE, linewidth=2, label=name, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.015, fmt.format(v), ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=TEXT, zorder=4)
    ax.set_xticks(list(xs), [s for s, _ in SETTINGS])
    ax.set_ylim(0, top * 1.15)
    ax.set_title(f"{title}\n", loc="left", fontsize=15, fontweight="bold", color=TEXT)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=12, color=TEXT2)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=8)

axes[0].legend(loc="upper right", frameon=False, fontsize=13)
fig.suptitle("A from-scratch C++ inference engine vs PyTorch", x=0.02, y=0.98, ha="left",
             fontsize=20, fontweight="bold", color=TEXT)
fig.text(0.02, 0.905, "GPT-2 124M, fp32 on both sides, 117-token prompt, greedy decoding; output matches HuggingFace token-for-token",
         fontsize=12.5, color=TEXT2)
fig.text(0.02, 0.02, "Ryzen 5 4600H laptop + GTX 1650 (4 GB). Median of 3 runs. PyTorch 2.15 (CPU) / 2.14 cu130 (GPU), same cores and thread count.",
         fontsize=10.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.05, 1, 0.9))
out = os.path.join(ROOT, "docs", "benchmark.png")
fig.savefig(out, facecolor=SURFACE)
print("wrote", out, {k: [[round(v, 1) for v in s] for s in vals] for k, vals in data.items()})
