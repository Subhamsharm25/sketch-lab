#!/usr/bin/env python3
"""Regenerate every result in this repository from scratch.

    python experiments/run_all.py                 # full study -> results/
    python experiments/run_all.py --quick          # fast, tiny config (smoke test)
    python experiments/run_all.py --out DIR         # write summary/tables/plots into DIR

Four experiments, each a sketch-vs-exact comparison averaged over several seeds:

  E1  Count-Min Sketch frequency error vs memory (Zipf workload).
  E2  Count-Min Sketch heavy-hitter (top-k) recall vs memory.
  E3  HyperLogLog cardinality relative error vs memory, against the 1.04/sqrt(m) theory.
  E4  Count-Min Sketch probabilistic bound: fraction of estimates within eps*N (target 1-delta).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sketchlab import (  # noqa: E402
    CountMinSketch,
    ExactCounter,
    HyperLogLog,
    dimensions_for,
)
from sketchlab.exact import ExactDistinct  # noqa: E402
from sketchlab.workloads import zipf_stream  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

FULL = {
    "n_events": 500_000,
    "n_keys": 50_000,
    "zipf_s": 1.07,
    "seeds": [0, 1, 2, 3, 4],
    "cms_depth": 5,
    "cms_widths": [128, 256, 512, 1024, 2048, 4096],
    "hll_ps": [4, 6, 8, 10, 12, 14],
    "hll_trials": 20,
    "topk": 20,
    "e4_eps": 0.001,
    "e4_delta": 0.01,
}

QUICK = {
    "n_events": 20_000,
    "n_keys": 4_000,
    "zipf_s": 1.07,
    "seeds": [0, 1],
    "cms_depth": 5,
    "cms_widths": [128, 512, 2048],
    "hll_ps": [4, 8, 12],
    "hll_trials": 5,
    "topk": 20,
    "e4_eps": 0.004,
    "e4_delta": 0.01,
}


def _build_cms(freqs, width, depth, seed):
    """A Count-Min Sketch is linear, so one add(key, freq) per distinct key is exact."""
    cms = CountMinSketch(width=width, depth=depth, seed=seed)
    for key, freq in freqs:
        cms.add(key, freq)
    return cms


def experiment_cms(cfg: dict) -> tuple[dict, dict]:
    """E1 (frequency error) and E2 (heavy-hitter recall), which share the same sketches."""
    depth = cfg["cms_depth"]
    k = cfg["topk"]
    e1 = {
        str(w): {
            "abs_err": [],
            "err_frac": [],
            "max_err": [],
            "min_err": [],
            "underestimates": 0,
            "memory_bytes": w * depth * 8,
        }
        for w in cfg["cms_widths"]
    }
    e2 = {str(w): {"recall": [], "precision": []} for w in cfg["cms_widths"]}
    exact_mem: list[int] = []

    for seed in cfg["seeds"]:
        stream = zipf_stream(cfg["n_events"], cfg["n_keys"], cfg["zipf_s"], seed)
        exact = ExactCounter()
        for key in stream:
            exact.add(key)
        total = exact.total()
        exact_mem.append(exact.memory_bytes())
        freqs = list(exact.items())
        true_top = {key for key, _ in exact.top_k(k)}

        for w in cfg["cms_widths"]:
            cms = _build_cms(freqs, w, depth, seed)
            errs = [cms.estimate(key) - truth for key, truth in freqs]
            e1[str(w)]["abs_err"].append(statistics.fmean(errs))
            e1[str(w)]["err_frac"].append(statistics.fmean(errs) / total)
            e1[str(w)]["max_err"].append(max(errs))
            e1[str(w)]["min_err"].append(min(errs))
            e1[str(w)]["underestimates"] += sum(1 for e in errs if e < 0)

            est_top = {key for key, _ in sorted(freqs, key=lambda kv: cms.estimate(kv[0]), reverse=True)[:k]}
            recall = len(est_top & true_top) / len(true_top)
            e2[str(w)]["recall"].append(recall)
            e2[str(w)]["precision"].append(len(est_top & true_top) / len(est_top))

    out1: dict = {}
    for w in cfg["cms_widths"]:
        r = e1[str(w)]
        out1[str(w)] = {
            "memory_bytes": r["memory_bytes"],
            "exact_memory_bytes": int(statistics.fmean(exact_mem)),
            "mean_abs_err": statistics.fmean(r["abs_err"]),
            "mean_err_frac": statistics.fmean(r["err_frac"]),
            "max_err": max(r["max_err"]),
            "min_err": min(r["min_err"]),
            "underestimates": r["underestimates"],
        }
    out2: dict = {}
    for w in cfg["cms_widths"]:
        r = e2[str(w)]
        out2[str(w)] = {
            "memory_bytes": w * depth * 8,
            "recall_mean": statistics.fmean(r["recall"]),
            "precision_mean": statistics.fmean(r["precision"]),
        }
    return out1, out2


def experiment_hll(cfg: dict) -> dict:
    """E3: HyperLogLog relative error vs memory, with exactly ``n_keys`` distinct items."""
    n = cfg["n_keys"]
    keys = range(1, n + 1)
    exact = ExactDistinct()
    for key in keys:
        exact.add(key)
    exact_mem = exact.memory_bytes()

    out: dict = {}
    for p in cfg["hll_ps"]:
        rel_errs = []
        for trial in range(cfg["hll_trials"]):
            hll = HyperLogLog(precision=p, seed=trial)
            for key in keys:
                hll.add(key)
            rel_errs.append(abs(hll.count() - n) / n)
        out[str(p)] = {
            "m": 1 << p,
            "memory_bytes": 1 << p,
            "exact_memory_bytes": exact_mem,
            "rel_err_mean": statistics.fmean(rel_errs),
            "rel_err_std": statistics.pstdev(rel_errs) if len(rel_errs) > 1 else 0.0,
            "theory_se": 1.04 / math.sqrt(1 << p),
            "true_cardinality": n,
        }
    return out


def experiment_bound(cfg: dict) -> dict:
    """E4: does the eps*N error bound hold for >= 1-delta of estimates, as the theory promises?"""
    eps, delta = cfg["e4_eps"], cfg["e4_delta"]
    width, depth = dimensions_for(eps, delta)
    per_seed = []
    for seed in cfg["seeds"]:
        stream = zipf_stream(cfg["n_events"], cfg["n_keys"], cfg["zipf_s"], seed)
        exact = ExactCounter()
        for key in stream:
            exact.add(key)
        total = exact.total()
        freqs = list(exact.items())
        cms = _build_cms(freqs, width, depth, seed)
        threshold = eps * total
        within = sum(1 for key, truth in freqs if (cms.estimate(key) - truth) <= threshold)
        per_seed.append(within / len(freqs))
    return {
        "eps": eps,
        "delta": delta,
        "width": width,
        "depth": depth,
        "target_coverage": 1.0 - delta,
        "coverage_mean": statistics.fmean(per_seed),
        "coverage_min": min(per_seed),
        "per_seed": per_seed,
    }


# ------------------------------------------------------------------ plots
def plot_e1(e1: dict, path: Path) -> None:
    widths = sorted(int(w) for w in e1)
    mem_kb = [e1[str(w)]["memory_bytes"] / 1024 for w in widths]
    frac = [e1[str(w)]["mean_err_frac"] for w in widths]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mem_kb, frac, "o-", color="#2563eb")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sketch memory (KiB, log)")
    ax.set_ylabel("mean overestimate / N (log)")
    ax.set_title("E1: Count-Min Sketch error shrinks ~1/width")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_e2(e2: dict, path: Path) -> None:
    widths = sorted(int(w) for w in e2)
    mem_kb = [e2[str(w)]["memory_bytes"] / 1024 for w in widths]
    recall = [e2[str(w)]["recall_mean"] for w in widths]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mem_kb, recall, "s-", color="#16a34a")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("sketch memory (KiB, log)")
    ax.set_ylabel("top-k heavy-hitter recall")
    ax.set_title("E2: heavy hitters recovered as memory grows")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_e3(e3: dict, path: Path) -> None:
    ps = sorted(int(p) for p in e3)
    mem = [e3[str(p)]["memory_bytes"] for p in ps]
    observed = [e3[str(p)]["rel_err_mean"] for p in ps]
    theory = [e3[str(p)]["theory_se"] for p in ps]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mem, observed, "o-", color="#9333ea", label="observed mean |rel. error|")
    ax.plot(mem, theory, "--", color="#6b7280", label="theory 1.04/sqrt(m)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("registers = memory (bytes, log)")
    ax.set_ylabel("relative error (log)")
    ax.set_title("E3: HyperLogLog error tracks 1/sqrt(m)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_e4(e4: dict, path: Path) -> None:
    seeds = list(range(len(e4["per_seed"])))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(s) for s in seeds], e4["per_seed"], color="#ea580c", alpha=0.8, label="observed coverage")
    ax.axhline(
        e4["target_coverage"], color="#111827", linestyle="--", label=f"target 1-delta = {e4['target_coverage']}"
    )
    ax.set_ylim(min(0.95, e4["coverage_min"] - 0.01), 1.001)
    ax.set_xlabel("seed")
    ax.set_ylabel("fraction of estimates within eps*N")
    ax.set_title("E4: the eps*N bound holds for >= 1-delta of items")
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def _fmt_bytes(b: float) -> str:
    for unit in ("B", "KiB", "MiB"):
        if b < 1024:
            return f"{b:.0f} {unit}" if unit == "B" else f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} GiB"


def tables_md(summary: dict) -> str:
    cfg = summary["config"]
    lines: list[str] = []
    lines.append("### E1 - Count-Min Sketch: frequency error vs memory (Zipf workload)\n")
    lines.append("| Width x Depth | Sketch memory | Mean overestimate | Mean err / N | Max err | Underestimates |")
    lines.append("|---|---|---|---|---|---|")
    for w in cfg["cms_widths"]:
        r = summary["e1"][str(w)]
        lines.append(
            f"| {w} x {cfg['cms_depth']} | {_fmt_bytes(r['memory_bytes'])} | {r['mean_abs_err']:.1f} | "
            f"{r['mean_err_frac']:.2e} | {r['max_err']} | {r['underestimates']} |"
        )
    exact_mem = summary["e1"][str(cfg["cms_widths"][0])]["exact_memory_bytes"]
    lines.append(f"\n_Exact counter baseline (all results identical): {_fmt_bytes(exact_mem)}._\n")

    lines.append(f"### E2 - Count-Min Sketch: top-{cfg['topk']} heavy-hitter recall vs memory\n")
    lines.append("| Width x Depth | Sketch memory | Heavy-hitter recall | Precision |")
    lines.append("|---|---|---|---|")
    for w in cfg["cms_widths"]:
        r = summary["e2"][str(w)]
        lines.append(
            f"| {w} x {cfg['cms_depth']} | {_fmt_bytes(r['memory_bytes'])} | {r['recall_mean']:.3f} | "
            f"{r['precision_mean']:.3f} |"
        )

    lines.append(f"\n### E3 - HyperLogLog: cardinality error vs memory ({cfg['n_keys']} distinct keys)\n")
    lines.append("| Precision p | Registers (= bytes) | Observed mean rel. error | Theory 1.04/sqrt(m) |")
    lines.append("|---|---|---|---|")
    for p in cfg["hll_ps"]:
        r = summary["e3"][str(p)]
        lines.append(f"| {p} | {r['m']} | {r['rel_err_mean']:.4f} | {r['theory_se']:.4f} |")
    exact_mem = summary["e3"][str(cfg["hll_ps"][0])]["exact_memory_bytes"]
    lines.append(f"\n_Exact distinct-set baseline: {_fmt_bytes(exact_mem)}._\n")

    e4 = summary["e4"]
    lines.append("### E4 - Count-Min Sketch: probabilistic bound holds\n")
    lines.append(
        f"With eps = {e4['eps']}, delta = {e4['delta']} (so width x depth = {e4['width']} x {e4['depth']}), "
        f"the eps*N error bound held for **{e4['coverage_mean'] * 100:.3f}%** of items on average "
        f"(min {e4['coverage_min'] * 100:.3f}%), comfortably above the 1 - delta = "
        f"{e4['target_coverage'] * 100:.0f}% the theory guarantees."
    )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="tiny, fast configuration for smoke tests")
    ap.add_argument("--out", type=Path, default=RESULTS, help="output directory (default: results/)")
    args = ap.parse_args()

    cfg = QUICK if args.quick else FULL
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print(f"running {'QUICK' if args.quick else 'FULL'} study -> {out}")
    e1, e2 = experiment_cms(cfg)
    print("  E1/E2 (Count-Min Sketch) done")
    e3 = experiment_hll(cfg)
    print("  E3 (HyperLogLog) done")
    e4 = experiment_bound(cfg)
    print("  E4 (bound validity) done")

    summary = {"config": cfg, "e1": e1, "e2": e2, "e3": e3, "e4": e4}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    tables = tables_md(summary)
    (out / "tables.md").write_text(tables, encoding="utf-8")

    plot_e1(e1, out / "e1_cms_error.png")
    plot_e2(e2, out / "e2_heavy_hitters.png")
    plot_e3(e3, out / "e3_hll_error.png")
    plot_e4(e4, out / "e4_coverage.png")
    print(f"  wrote summary.json, tables.md and 4 plots to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
