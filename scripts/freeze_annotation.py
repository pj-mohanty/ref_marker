#!/usr/bin/env python
"""
Freeze the behavioural annotation rules before H100 inference.

    python scripts/freeze_annotation.py            # verify, or create if absent
    python scripts/freeze_annotation.py --refreeze # deliberately re-freeze

Writes ``results/Notebook6_Annotation/annotation_config_v1.json``: the rule-set
hash, the decision-tree hash, the three calibrated parameters with their
rationale, the calibration provenance, and a fingerprint over all of it.

Committing this file before the H100 run is what makes "the rules were frozen
beforehand" a checkable fact rather than a claim. ``06_behavioral_annotation``
verifies the live rules against it and refuses to annotate if they have moved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from refmarker import annotation as A
from refmarker.paths import ProjectPaths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refreeze",
        action="store_true",
        help="overwrite an existing frozen config (deliberate rule change)",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_output_dirs(paths.annotation)
    target = paths.annotation / "annotation_config_v1.json"

    if target.exists() and not args.refreeze:
        try:
            frozen = A.verify_annotation_config(target)
        except A.AnnotationRulesChanged as e:
            print("ANNOTATION RULES HAVE CHANGED SINCE FREEZING\n")
            print(e)
            print(
                "\nIf the change is deliberate, re-freeze with --refreeze and "
                "say so in the write-up. Otherwise restore the rules."
            )
            return 1
        print(f"Already frozen and unchanged: {target}")
        print(f"  fingerprint : {frozen['annotation_fingerprint']}")
        print(f"  frozen at   : {frozen['frozen_utc']}")
        return 0

    config = A.freeze_annotation_config(target)
    print(("RE-FROZEN" if args.refreeze else "FROZEN") + f": {target}\n")
    print(f"  annotation_fingerprint  : {config['annotation_fingerprint']}")
    print(f"  ruleset_sha256          : {config['ruleset_sha256'][:32]}...")
    print(f"  disposition_tree_sha256 : {config['disposition_tree_sha256'][:32]}...")
    print(f"  frozen_before_h100_run  : {config['frozen_before_h100_run']}")
    print(f"  frozen_utc              : {config['frozen_utc']}")
    print("\n  calibrated parameters:")
    for name, spec in config["calibrated_parameters"].items():
        print(f"    {name:24s} = {spec['value']}   ({spec['calibrated_on']})")
    print("\nCommit this file before starting the H100 run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
