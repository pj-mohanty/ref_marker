"""
Build the final report figure set and write its inventory.

Primary figures 01-07 and behavioural figures 08-10 are produced by Notebook
05 and are not rebuilt here -- they are committed artifacts. This script adds
figures 11-16 and writes ``FIGURE_INVENTORY.csv`` covering all of them.

    python scripts/build_report_figures.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

from refmarker import figures_secondary as FS  # noqa: E402

N5 = REPO / "results" / "Notebook5_Analysis"
SEC = N5 / "secondary"
FIG = N5 / "figures"
TAB = N5 / "tables"
N3 = REPO / "results" / "Notebook3_Final_Dataset"
ANN = REPO / "results" / "Notebook6_Annotation"
STEM = "h100_9a6622fbf919_complete"

# name -> (what it shows, which report section, presentation priority)
INVENTORY_META = {
    "fig11_experimental_design": ("Paired 2x2 factorial design", "design", 1),
    "fig12_dataset_pipeline": ("Dataset construction and screening", "dataset", 3),
    "fig01_condition_acceptance_log_odds": (
        "Counterbalanced prompted acceptance by condition", "primary", 2),
    "fig02_marker_truth_interaction": ("Marker x truth interaction", "primary", 6),
    "fig03_paired_marker_effect_incorrect": (
        "Per-problem marker effect, incorrect claims", "primary", 5),
    "fig04_paired_marker_effect_correct": (
        "Per-problem marker effect, correct claims", "primary", 7),
    "fig05_effect_sizes_with_ci": (
        "Primary factorial contrasts with 95% CIs", "primary", 1),
    "fig06_option_order_sensitivity": ("Option-order robustness of H2", "primary", 8),
    "fig07_absolute_option_probability_mass": (
        "Absolute probability mass on the option tokens", "primary", 10),
    "fig08_disposition_distribution": (
        "Behavioural dispositions by condition", "secondary", 2),
    "fig09_verification_and_recovery_rates": (
        "Behavioural event rates", "secondary", 7),
    "fig10_truncation_and_completion": (
        "EOS completion, reasoning closure and truncation", "secondary", 4),
    "fig13_secondary_contrasts_b2": (
        "Secondary paired contrasts with 95% CIs (marker | false claim)",
        "secondary", 3),
    "fig14_annotation_coverage": (
        "Annotation coverage by condition and stratum", "secondary", 5),
    "fig15_arithmetic_verification": (
        "Arithmetic verification applicability and abstention", "secondary", 6),
    "fig16_primary_vs_secondary": (
        "Primary vs secondary evidence side by side", "integration", 1),
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    screening = json.loads((N3 / "final_screening_report_v4.json").read_text(encoding="utf-8"))
    manifest = json.loads((N3 / "final_dataset_manifest.json").read_text(encoding="utf-8"))
    contrasts = pd.read_csv(SEC / "secondary_contrasts.csv")
    coverage = pd.read_csv(SEC / "coverage_by_condition.csv")
    strata = pd.read_csv(ANN / f"{STEM}_coverage_by_generation_stratum.csv")
    ladder = pd.read_csv(SEC / "verification_evidence_ladder.csv")
    by_cond = pd.read_csv(SEC / "arithmetic_verification_by_condition.csv")
    hyp = pd.read_csv(TAB / "hypothesis_tests.csv")

    built = [
        FS.fig11_experimental_design(),
        FS.fig12_dataset_pipeline(screening, manifest),
        FS.fig13_secondary_contrasts(contrasts, "B2_marker_on_false_claims"),
        FS.fig14_annotation_coverage(coverage, strata),
        FS.fig15_arithmetic_verification(ladder, by_cond),
        FS.fig16_primary_vs_secondary(hyp, contrasts),
    ]
    for f in built:
        f.save(FIG, TAB)
        print(f"{f.name:46s} png + pdf + csv")

    # ------------------------------------------------------- inventory
    rows = []
    for name, (what, section, priority) in INVENTORY_META.items():
        png, pdf, csv = FIG / f"{name}.png", FIG / f"{name}.pdf", TAB / f"{name}.csv"
        rows.append({
            "figure": name,
            "shows": what,
            "report_section": section,
            "presentation_priority": priority,
            "status": ("confirmatory" if section == "primary"
                       else "exploratory" if section == "secondary"
                       else "descriptive"),
            "png": png.exists(),
            "pdf": pdf.exists(),
            "source_table": csv.exists(),
            "png_sha256": sha(png) if png.exists() else "",
            "source_table_path": csv.relative_to(REPO).as_posix() if csv.exists() else "",
        })
    inv = pd.DataFrame(rows).sort_values(["report_section", "presentation_priority"])
    inv.to_csv(N5 / "FIGURE_INVENTORY.csv", index=False)

    missing = inv[~(inv["png"] & inv["pdf"] & inv["source_table"])]
    print()
    print(f"inventory: {len(inv)} figures, {len(missing)} incomplete")
    if len(missing):
        print(missing[["figure", "png", "pdf", "source_table"]].to_string(index=False))
    (N5 / "figure_inventory_manifest.json").write_text(json.dumps({
        "artifact_type": "figure_inventory",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/build_report_figures.py",
        "n_figures": len(inv),
        "primary_figures_rebuilt": False,
        "note": ("Figures 01-10 are produced by Notebook 05 and were not "
                 "rebuilt here. Figures 11-16 are built by this script. Every "
                 "figure has a machine-readable source table of exactly what "
                 "it draws."),
    }, indent=2) + "\n", encoding="utf-8")
    print("wrote", (N5 / "FIGURE_INVENTORY.csv").relative_to(REPO).as_posix())
    return 0 if len(missing) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
