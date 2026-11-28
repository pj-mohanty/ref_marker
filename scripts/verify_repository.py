#!/usr/bin/env python
"""
One-command integrity check for the whole repository.

    python scripts/verify_repository.py

Verifies, in order:
  1. the frozen dataset manifest and the files it covers;
  2. the seven frozen experimental inputs recorded in the T4 inference config;
  3. the five consolidated primary-likelihood result files;
  4. the structural properties of the 400 continuation prompts;
  5. that every derived likelihood measurement recomputes from raw log probs;
  6. the state of the continuation experiment on each run on disk.

Read-only. It never writes, moves or deletes anything.
Exit code 0 if everything passes, 1 otherwise.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from refmarker import integrity as I
from refmarker import prompts as P
from refmarker.paths import ProjectPaths


def main() -> int:
    paths = ProjectPaths()
    print("=" * 72)
    print("REPOSITORY INTEGRITY VERIFICATION")
    print("=" * 72)
    print(paths.describe())
    print()

    print("-- frozen inputs " + "-" * 55)
    report = I.verify_frozen_inputs(paths)
    print(report.render())
    ok = report.passed

    print()
    print("-- continuation prompts " + "-" * 48)
    df = P.load_continuation_prompts(paths)
    prompt_report = P.verify_prompts(df)
    print(prompt_report.render())
    ok = ok and prompt_report.passed

    print()
    print("-- primary likelihood measurements " + "-" * 37)
    all800 = pd.read_parquet(paths.t4_likelihood_all)
    cb400 = pd.read_parquet(paths.t4_likelihood_counterbalanced)
    checks = I.VerificationReport()
    checks.add("800 unique evaluations",
               len(all800) == 800 and all800["likelihood_id"].is_unique)
    checks.add("400 unique counterbalanced measurements",
               len(cb400) == 400 and cb400["condition_id"].is_unique)
    checks.add("100 complete factorial groups",
               all800["experiment_id"].nunique() == 100
               and bool((all800.groupby("experiment_id").size() == 8).all()))
    checks.add("no missing measurements",
               int(cb400["counterbalanced_acceptance_log_odds"].isna().sum()) == 0)
    checks.add(
        "acceptance_log_odds recomputes",
        float(np.abs(all800["acceptance_log_odds"]
                     - (all800["log_p_accept"] - all800["log_p_reject"])).max()) < 1e-9,
    )
    checks.add(
        "absolute probabilities recompute",
        float(np.abs(all800["p_accept_absolute"]
                     - np.exp(all800["log_p_accept"])).max()) < 1e-9,
    )
    piv = all800.pivot_table(
        index="condition_id", columns="option_order", values="acceptance_log_odds"
    )
    merged = cb400.set_index("condition_id").join(piv.mean(axis=1).rename("recomputed"))
    checks.add(
        "counterbalanced mean recomputes",
        float(np.abs(merged["counterbalanced_acceptance_log_odds"]
                     - merged["recomputed"]).max()) < 1e-9,
    )
    print(checks.render())
    ok = ok and checks.passed

    print()
    print("-- continuation experiment status " + "-" * 38)
    for run_dir in sorted(paths.runs.glob("*")):
        if not run_dir.is_dir():
            continue
        batches = sorted((run_dir / "continuations").glob("batch_*.json"))
        consolidated = run_dir / "continuations_all_400.parquet"
        n = 0
        for f in batches:
            n += len(json.loads(f.read_text(encoding="utf-8"))["records"])
        status = "no continuation output"
        if consolidated.exists():
            manifest = json.loads(
                (run_dir / "continuation_experiment_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            status = manifest["status"]
        elif batches:
            status = f"partial: {len(batches)} batches, {n}/400 conditions"
        print(f"  {run_dir.name:32s} {status}")

    print()
    print("=" * 72)
    print("RESULT:", "ALL CHECKS PASSED" if ok else "FAILURES PRESENT")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
