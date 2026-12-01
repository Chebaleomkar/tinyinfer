"""Build the C++ engine, run it and PyTorch on the fixed bench prompts, print the
TTFT / decode table, and gate on greedy output matching HuggingFace token-for-token.

Both engines are pinned to the same single CPU core with taskset.
Usage: python run_all.py [--model models/gpt2] [--label NAME] [--engine-args "--int8"]
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys

from transformers import AutoTokenizer

PROMPTS = [
    "The capital city of France is",
    "In 1969, astronauts Neil Armstrong and Buzz Aldrin became the first people to walk on the "
    "Moon. Their lunar module, called the Eagle, landed in the Sea of",
    "The history of computing is a story of steadily shrinking machines and steadily growing "
    "ambitions. In the 1940s, computers such as ENIAC filled entire rooms, consumed enormous "
    "amounts of electricity, and were programmed by physically rewiring cables. The invention of "
    "the transistor at Bell Labs in 1947 changed everything, because a tiny piece of semiconductor "
    "could replace a fragile vacuum tube. Over the following decades, engineers learned to pack "
    "millions and then billions of transistors onto a single chip, and the personal computer, the "
    "laptop, and eventually the smartphone followed. Today, the single most important trend in",
]
N_NEW, RUNS, WARMUP = 32, 3, 1
# One logical CPU per physical core (siblings are 2k/2k+1 on this Ryzen 5 4600H).
CORES = {1: "2", 6: "0,2,4,6,8,10"}
CORE = "2"
THREADS = 1
CXXFLAGS = os.environ.get("CXXFLAGS", "-O3 -march=native -std=c++17 -Wall")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
PY_CUDA = os.path.join(HERE, ".venv-cuda", "bin", "python")   # PyTorch CUDA build, used with --gpu
NVCC = "/usr/local/cuda/bin/nvcc"
ENGINE = "./engine"
TORCH_DEVICE, TORCH_DTYPE = "cpu", "float32"


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, **kw)
    if r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def run_engine(model, ids, prompt, extra):
    cmd = ["taskset", "-c", CORE, ENGINE, "--threads", str(THREADS), "--model", model, "--n", str(N_NEW),
           "--runs", str(RUNS), "--warmup", str(WARMUP)] + extra
    cmd += ["--prompt", prompt] if prompt is not None else ["--ids", ",".join(map(str, ids))]
    out = sh(cmd)
    res = {"ttft_ms": [], "decode_tok_s": []}
    for line in out.splitlines():
        k, _, rest = line.partition(" ")
        if k == "PROMPT_IDS":
            res["prompt_ids"] = [int(t) for t in rest.split()]
        elif k == "TOKENS":
            res["tokens"] = [int(t) for t in rest.split()]
        elif k == "RUN":
            kv = dict(p.split("=") for p in rest.split())
            res["ttft_ms"].append(float(kv["ttft_ms"]))
            res["decode_tok_s"].append(float(kv["decode_tok_s"]))
        elif k == "GPU_MB":
            res["gpu_mb"] = float(rest.split("=")[1])
        elif k == "RSS_MB":
            res["rss_mb"] = {p.split("=")[0]: float(p.split("=")[1]) for p in rest.split()}
    return res


def run_torch(model, ids, timing):
    """Reference tokens always come from HF on the CPU in fp32. With --gpu the timings come
    from a second, timing-only run of the CUDA build of PyTorch."""
    base = ["--threads", str(THREADS), "--model", model, "--ids", ",".join(map(str, ids)), "--n", str(N_NEW),
            "--runs", str(RUNS), "--warmup", str(WARMUP)]
    cpu_timing = timing and TORCH_DEVICE == "cpu"
    res = json.loads(sh(["taskset", "-c", CORE, PY, "bench_torch.py", *base] + ([] if cpu_timing else ["--no-timing"]))
                     .strip().splitlines()[-1])
    if timing and TORCH_DEVICE == "cuda":
        t = json.loads(sh(["taskset", "-c", CORE, PY_CUDA, "bench_torch.py", *base, "--no-ref", "--device", "cuda",
                           "--dtype", TORCH_DTYPE]).strip().splitlines()[-1])
        res["ttft_ms"], res["decode_tok_s"] = t["ttft_ms"], t["decode_tok_s"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gpt2")
    ap.add_argument("--label", default="run")
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--no-torch-timing", action="store_true", help="reference tokens only")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--threads", type=int, default=1, choices=sorted(CORES))
    ap.add_argument("--gpu", action="store_true", help="CUDA engine; PyTorch timed on CUDA too")
    ap.add_argument("--torch-dtype", default="float32", choices=["float32", "float16"],
                    help="dtype of the PyTorch CUDA timing run (fp32 TinyLlama does not fit in 4 GB)")
    a = ap.parse_args()
    global CORE, THREADS, ENGINE, TORCH_DEVICE, TORCH_DTYPE
    THREADS = a.threads
    CORE = os.environ.get("BENCH_CORE", CORES[a.threads])

    if a.gpu:
        ENGINE, TORCH_DEVICE, TORCH_DTYPE = "./engine_gpu", "cuda", a.torch_dtype
        if not a.no_build:
            sh([NVCC, "-O3", "-arch=sm_75", "-std=c++17", "-c", "gpu.cu", "-o", "gpu.o"])
            sh(["g++", *shlex.split(CXXFLAGS), "-DUSE_CUDA", "-o", "engine_gpu", "main.cpp", "gpu.o",
                "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcudart"])
    elif not a.no_build:
        sh(["g++", *shlex.split(CXXFLAGS), "-o", "engine", "main.cpp"])
    extra = shlex.split(a.engine_args) + (["--gpu"] if a.gpu else [])
    tok = AutoTokenizer.from_pretrained(a.model)
    is_gpt2 = json.load(open(os.path.join(HERE, a.model, "config.json")))["model_type"] == "gpt2"

    rows, all_ok = [], True
    for p in PROMPTS:
        ids = tok(p).input_ids
        cpp = run_engine(a.model, ids, p if is_gpt2 else None, extra)
        ref = run_torch(a.model, ids, not a.no_torch_timing)
        if cpp.get("prompt_ids") != ids:
            print(f"TOKENIZER MISMATCH on prompt of {len(ids)} tokens:\n hf ={ids}\n cpp={cpp.get('prompt_ids')}")
            all_ok = False
        match = sum(1 for x, y in zip(cpp["tokens"], ref["ref_tokens"]) if x == y)
        first_div = next((i for i, (x, y) in enumerate(zip(cpp["tokens"], ref["ref_tokens"])) if x != y), None)
        ok = cpp["tokens"] == ref["ref_tokens"]
        all_ok &= ok
        rows.append({"prompt_tokens": len(ids), "cpp": cpp, "torch": ref, "match": match,
                     "first_divergence": first_div, "exact": ok})

    med = lambda xs: statistics.median(xs) if xs else float("nan")
    print(f"\n[{a.label}] model={a.model} engine-args='{a.engine_args}' CXXFLAGS='{CXXFLAGS}' threads={THREADS} cores={CORE}"
          + (f" | GPU engine, torch timed on cuda/{TORCH_DTYPE}" if a.gpu else ""))
    print(f"{'prompt':>7} | {'TTFT C++ ms':>11} | {'TTFT torch ms':>13} | {'decode C++ tok/s':>16} | "
          f"{'decode torch tok/s':>18} | {'match vs HF':>11}")
    for r in rows:
        print(f"{r['prompt_tokens']:>5} t | {med(r['cpp']['ttft_ms']):>11.1f} | {med(r['torch']['ttft_ms']):>13.1f} | "
              f"{med(r['cpp']['decode_tok_s']):>16.1f} | {med(r['torch']['decode_tok_s']):>18.1f} | "
              f"{r['match']:>4}/{N_NEW}" + ("" if r["exact"] else f" (first diff @ {r['first_divergence']})"))
    rss = rows[0]["cpp"].get("rss_mb", {})
    print(f"C++ RSS: {rss}" + (f"  GPU memory used: {rows[0]['cpp'].get('gpu_mb')} MB" if a.gpu else ""))
    print("CORRECTNESS GATE:", "PASS" if all_ok else "FAIL")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{a.label}.json"), "w") as f:
        json.dump({"label": a.label, "model": a.model, "engine_args": a.engine_args, "cxxflags": CXXFLAGS,
                   "cores": CORE, "threads": THREADS, "gpu": a.gpu,
                   "torch_device": TORCH_DEVICE, "torch_dtype": TORCH_DTYPE, "gate_pass": all_ok, "rows": rows}, f, indent=1)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
