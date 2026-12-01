"""Render markdown tables from results/<label>.json files written by run_all.py, so the
numbers in RESULTS.md / README.md are copied from measurements, never retyped.
Usage: python make_tables.py label1 label2 ...   (one table row per prompt per label)
"""
import json
import statistics
import sys

med = statistics.median


def load(label):
    with open(f"results/{label}.json") as f:
        return json.load(f)


def table(labels):
    out = ["| run | threads | prompt tok | TTFT C++ ms | TTFT torch ms | decode C++ tok/s | decode torch tok/s | match vs HF |",
           "|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        r = load(lab)
        for row in r["rows"]:
            c, t = row["cpp"], row["torch"]
            tt = f"{med(t['ttft_ms']):.1f}" if t["ttft_ms"] else "-"
            td = f"{med(t['decode_tok_s']):.1f}" if t["decode_tok_s"] else "-"
            out.append(f"| {lab} | {r.get('threads', 1)} | {row['prompt_tokens']} | {med(c['ttft_ms']):.1f} | {tt} | "
                       f"{med(c['decode_tok_s']):.1f} | {td} | {row['match']}/{len(row['torch']['ref_tokens'])} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(table(sys.argv[1:]))
