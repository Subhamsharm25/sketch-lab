"""The experiment driver runs end to end and produces well-formed, sane output."""

from __future__ import annotations

import json

from experiments.run_all import QUICK, experiment_bound, experiment_cms, experiment_hll, tables_md


def test_cms_experiment_outputs_sane():
    e1, e2 = experiment_cms(QUICK)
    widths = [str(w) for w in QUICK["cms_widths"]]
    # Never underestimates, in any configuration.
    assert all(e1[w]["underestimates"] == 0 for w in widths)
    # More memory -> smaller error fraction.
    fracs = [e1[w]["mean_err_frac"] for w in widths]
    assert fracs == sorted(fracs, reverse=True)
    # More memory -> at least as good heavy-hitter recall.
    recalls = [e2[w]["recall_mean"] for w in widths]
    assert recalls == sorted(recalls)


def test_hll_experiment_error_decreases_with_memory():
    e3 = experiment_hll(QUICK)
    ps = [str(p) for p in QUICK["hll_ps"]]
    errs = [e3[p]["rel_err_mean"] for p in ps]
    assert errs[-1] < errs[0]


def test_bound_experiment_meets_target():
    e4 = experiment_bound(QUICK)
    assert e4["coverage_mean"] >= e4["target_coverage"]


def test_tables_md_renders():
    e1, e2 = experiment_cms(QUICK)
    e3 = experiment_hll(QUICK)
    e4 = experiment_bound(QUICK)
    md = tables_md({"config": QUICK, "e1": e1, "e2": e2, "e3": e3, "e4": e4})
    assert "E1 -" in md and "E3 -" in md


def test_quick_run_writes_files(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["run_all.py", "--quick", "--out", str(tmp_path)])
    from experiments.run_all import main as run_main

    assert run_main() == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"config", "e1", "e2", "e3", "e4"}
    for f in ("tables.md", "e1_cms_error.png", "e2_heavy_hitters.png", "e3_hll_error.png", "e4_coverage.png"):
        assert (tmp_path / f).stat().st_size > 0
