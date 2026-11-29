#!/usr/bin/env python3
"""Single source of truth for the pipeline (Jenkinsfile, GitHub Actions and laptops run these).

python ci.py lint        ruff lint + format check
python ci.py unit        unit + property tests (hypothesis), coverage >= 90%
python ci.py smoke       experiments/run_all.py --quick into reports/quick: every output is produced
python ci.py reproduce   full study into reports/repro; must match committed results/summary.json
python ci.py claims      every claim the README makes is asserted against results/summary.json (and the
                         reproduced run, if present); README tables must equal results/tables.md
python ci.py all         everything above, in order
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"
OUTPUTS = [
    "summary.json",
    "tables.md",
    "e1_cms_error.png",
    "e2_heavy_hitters.png",
    "e3_hll_error.png",
    "e4_coverage.png",
]


def run(*cmd: str) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"command failed ({res.returncode}): {' '.join(cmd)}")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"FAILED: {msg}")
    print(f"  ok  {msg}")


# ------------------------------------------------------------------ stages
def lint() -> None:
    run(PY, "-m", "ruff", "check", "src", "tests", "experiments", "ci.py")
    run(PY, "-m", "ruff", "format", "--check", "src", "tests", "experiments", "ci.py")


def unit() -> None:
    run(
        PY,
        "-m",
        "pytest",
        "-q",
        "--cov=sketchlab",
        "--cov-report=term-missing",
        "--cov-fail-under=90",
        "--junitxml=reports/unit.xml",
    )


def smoke() -> None:
    out = REPORTS / "quick"
    run(PY, "experiments/run_all.py", "--quick", "--out", str(out))
    for f in OUTPUTS:
        check((out / f).stat().st_size > 0, f"quick run wrote {f}")


def reproduce() -> None:
    out = REPORTS / "repro"
    run(PY, "experiments/run_all.py", "--out", str(out))
    ref = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    new = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    check(ref["config"] == new["config"], "same configuration as the committed results")
    worst = 0.0
    for exp in ("e1", "e2", "e3", "e4"):
        for path, a, b in _cells(ref[exp], new[exp], exp):
            denom = max(1.0, abs(a))
            if abs(a - b) > 1e-6 * denom:
                raise SystemExit(f"FAILED: {path} drifted: committed {a}, reproduced {b}")
            worst = max(worst, abs(a - b) / denom)
    print(f"  ok  reproduced run matches committed results (largest relative drift {worst:.2e})")


def _cells(a, b, path: str):
    """Yield (path, committed, reproduced) for every comparable number in the summary."""
    if isinstance(a, dict):
        for k, va in a.items():
            yield from _cells(va, b[k], f"{path}.{k}")
    elif isinstance(a, list):
        for i, va in enumerate(a):
            yield from _cells(va, b[i], f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        yield path, float(a), float(b)


def _assert_claims(s: dict, label: str) -> None:
    print(f"\nclaims on {label}:")
    cfg = s["config"]
    widths = [str(w) for w in cfg["cms_widths"]]
    n = cfg["n_events"]

    # E1 - Count-Min Sketch frequency error.
    e1 = s["e1"]
    check(all(e1[w]["underestimates"] == 0 for w in widths), "E1: the sketch never underestimates (0 cases)")
    fracs = [e1[w]["mean_err_frac"] for w in widths]
    check(fracs == sorted(fracs, reverse=True), "E1: mean error fraction shrinks monotonically as width grows")
    check(fracs[0] / fracs[-1] >= 8.0, "E1: widest sketch is >= 8x more accurate than the narrowest")
    check(
        all(e1[w]["mean_abs_err"] <= 2.0 * n / int(w) for w in widths),
        "E1: mean overestimate stays within the ~N/width scale the theory predicts",
    )

    # E2 - heavy hitters.
    e2 = s["e2"]
    recalls = [e2[w]["recall_mean"] for w in widths]
    check(recalls == sorted(recalls), "E2: heavy-hitter recall is non-decreasing in memory")
    check(e2[widths[-1]]["recall_mean"] == 1.0, "E2: the widest sketch recovers every true heavy hitter (recall 1.0)")

    # E3 - HyperLogLog cardinality.
    e3 = s["e3"]
    ps = [str(p) for p in cfg["hll_ps"]]
    errs = [e3[p]["rel_err_mean"] for p in ps]
    check(errs == sorted(errs, reverse=True), "E3: HLL relative error shrinks monotonically as m grows")
    check(errs[0] / errs[-1] >= 8.0, "E3: the largest HLL is >= 8x more accurate than the smallest")
    for p in ps:
        if e3[p]["m"] >= 1024:  # p >= 10: large enough that the 1.04/sqrt(m) theory is tight
            se = e3[p]["theory_se"]
            obs = e3[p]["rel_err_mean"]
            check(0.2 * se <= obs <= 3.0 * se, f"E3: p={p} observed error is within 0.2-3x the 1.04/sqrt(m) theory")

    # E4 - probabilistic bound.
    e4 = s["e4"]
    check(e4["coverage_mean"] >= e4["target_coverage"], "E4: eps*N bound holds for >= 1-delta of items (mean)")
    check(e4["coverage_min"] >= e4["target_coverage"] - 0.01, "E4: and for every individual seed")
    check(e4["width"] == math.ceil(math.e / e4["eps"]), "E4: width matches ceil(e/eps)")


def claims() -> None:
    _assert_claims(json.loads((RESULTS / "summary.json").read_text(encoding="utf-8")), "committed results/summary.json")
    repro = REPORTS / "repro" / "summary.json"
    if repro.exists():
        _assert_claims(json.loads(repro.read_text(encoding="utf-8")), "reproduced reports/repro/summary.json")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tables = (RESULTS / "tables.md").read_text(encoding="utf-8").strip()
    check(tables in readme, "README result tables are exactly results/tables.md")
    for f in OUTPUTS[2:]:
        check(f"results/{f}" in readme and (RESULTS / f).exists(), f"README shows committed plot results/{f}")


STAGES = {"lint": lint, "unit": unit, "smoke": smoke, "reproduce": reproduce, "claims": claims}


def main(argv: list[str]) -> int:
    names = list(STAGES) if argv in ([], ["all"]) else argv
    unknown = [x for x in names if x not in STAGES]
    if unknown:
        print(f"unknown stage(s) {unknown}; choose from {list(STAGES)} or all")
        return 2
    REPORTS.mkdir(exist_ok=True)
    for x in names:
        t0 = time.monotonic()
        print(f"\n===== stage: {x} =====", flush=True)
        STAGES[x]()
        print(f"===== {x} passed in {time.monotonic() - t0:.1f}s =====", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
