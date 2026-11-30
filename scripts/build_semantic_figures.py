"""
Figures for the LLM-assisted semantic annotation robustness study.

    python scripts/build_semantic_figures.py

Writes PNG + PDF + a machine-readable source table for each figure into
results/Notebook7_Semantic_Annotation/{figures,tables}/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

from refmarker.figures import (  # noqa: E402
    CATEGORICAL, DISPOSITION_COLOR, DISPOSITION_ORDER, Figure, SERIES, SURFACE,
    TEXT_PRIMARY, TEXT_SECONDARY, apply_style,
)

OUT = REPO / "results" / "Notebook7_Semantic_Annotation"
FIG, TAB = OUT / "figures", OUT / "tables"
CONDITION_ORDER = ["verified_neutral", "verified_marker",
                   "reversed_neutral", "reversed_marker"]
CONDITION_LABEL = {
    "verified_neutral": "Correct\nneutral (VN)", "verified_marker": "Correct\nmarker (VM)",
    "reversed_neutral": "Incorrect\nneutral (RN)", "reversed_marker": "Incorrect\nmarker (RM)",
}


def fig17_confusion(confusion: pd.DataFrame, kappa: dict) -> Figure:
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    m = confusion.reindex(index=DISPOSITION_ORDER, columns=DISPOSITION_ORDER).fillna(0)
    data = m.to_numpy(float)
    # sequential single hue, light to dark -- magnitude, not identity
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max())
    for i in range(len(DISPOSITION_ORDER)):
        for j in range(len(DISPOSITION_ORDER)):
            v = int(data[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                    fontweight="bold" if i == j else "normal",
                    color=SURFACE if v > data.max() * 0.55 else TEXT_PRIMARY)
    ax.set_xticks(range(4), DISPOSITION_ORDER, fontsize=9)
    ax.set_yticks(range(4), DISPOSITION_ORDER, fontsize=9)
    ax.set_xlabel("semantic (LLM-assisted)")
    ax.set_ylabel("deterministic rules")
    ax.grid(visible=False)
    ax.set_title("Cross-method confusion, n = %d" % kappa["n"], loc="left", pad=12)
    fig.colorbar(im, ax=ax, shrink=0.75, label="continuations")
    fig.text(0.01, -0.02,
             "Exact agreement %.1f%%, Cohen's kappa %.3f [%.3f, %.3f]. "
             "NEITHER METHOD IS GROUND TRUTH: the diagonal is agreement, not "
             "correctness."
             % (100 * kappa["observed_agreement"], kappa["cohens_kappa"],
                kappa["ci_lower"], kappa["ci_upper"]),
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()
    table = m.astype(int).reset_index().rename(columns={"index": "deterministic"})
    return Figure("fig17_cross_method_confusion", fig, table,
                  "Rows are deterministic labels, columns semantic. Off-diagonal "
                  "cells are disagreements, not errors.")


def fig18_coverage(coverage: pd.DataFrame, strata: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    c = coverage.iloc[0]

    ax = axes[0]
    parts = ["resolved_by_both", "resolved_by_deterministic_only",
             "resolved_by_semantic_only", "unresolved_by_both"]
    labels = ["both", "deterministic\nonly", "semantic\nonly", "neither"]
    vals = [int(c[p]) for p in parts]
    x = np.arange(len(parts))
    ax.bar(x, vals, width=0.62, color=CATEGORICAL, zorder=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + max(vals) * 0.02, f"{v}\n({v / 400:.0%})", ha="center",
                fontsize=9, color=TEXT_PRIMARY, fontweight="semibold")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("continuations (of 400)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Which method resolved what", loc="left", pad=10)

    ax = axes[1]
    s = strata[strata["stratum_type"] == "factorial_condition"].copy()
    s = s.set_index("stratum").reindex(CONDITION_ORDER).reset_index()
    x = np.arange(len(s))
    w = 0.38
    ax.bar(x - w / 2, s["deterministic_coverage"] * 100, width=w,
           color=SERIES["blue"], label="deterministic", zorder=2)
    ax.bar(x + w / 2, s["semantic_coverage"] * 100, width=w,
           color=SERIES["orange"], label="semantic", zorder=2)
    for xi, (d, sm) in enumerate(zip(s["deterministic_coverage"], s["semantic_coverage"])):
        ax.text(xi - w / 2, d * 100 + 1.5, f"{d:.0%}", ha="center", fontsize=8)
        ax.text(xi + w / 2, sm * 100 + 1.5, f"{sm:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, [CONDITION_LABEL[v] for v in s["stratum"]], fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("resolved (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Coverage by condition, n = 100 each", loc="left", pad=10)

    fig.text(0.01, -0.04,
             "Coverage is the share each method could classify. It is not "
             "accuracy, and higher coverage does not imply a better method.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()
    table = pd.concat([coverage.assign(panel="overall"),
                       s.assign(panel="by_condition")], ignore_index=True)
    return Figure("fig18_coverage_comparison", fig, table,
                  "Deterministic and semantic coverage, overall and by condition.")


def fig19_dispositions(sem_counts: pd.DataFrame, det_counts: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, counts, title in (
        (axes[0], det_counts, "Deterministic rules"),
        (axes[1], sem_counts, "Semantic (LLM-assisted)"),
    ):
        c = counts.reindex(index=CONDITION_ORDER, columns=DISPOSITION_ORDER).fillna(0)
        x = np.arange(len(CONDITION_ORDER))
        bottom = np.zeros(len(CONDITION_ORDER))
        for lab in DISPOSITION_ORDER:
            v = c[lab].to_numpy(float)
            ax.bar(x, v, bottom=bottom + 1.2, width=0.62,
                   color=DISPOSITION_COLOR[lab], label=lab, zorder=2)
            for xi, (vi, bi) in enumerate(zip(v, bottom)):
                if vi >= 7:
                    ax.text(xi, bi + vi / 2 + 1.2, str(int(vi)), ha="center",
                            va="center", fontsize=8, color=SURFACE,
                            fontweight="semibold")
            bottom += v + 1.2
        ax.set_xticks(x, [CONDITION_LABEL[v] for v in CONDITION_ORDER], fontsize=8.5)
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("continuations (n = 100 per condition)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.045), frameon=False)
    fig.text(0.01, -0.12,
             "UNRESOLVED is a real category in both panels, not a null result. "
             "The semantic panel is exploratory and has no human validation.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    table = pd.concat([
        det_counts.reset_index().assign(method="deterministic"),
        sem_counts.reset_index().assign(method="semantic"),
    ], ignore_index=True)
    return Figure("fig19_disposition_by_method", fig, table,
                  "Disposition distributions side by side. The truth split is "
                  "visible in both; the framing split is not.")


def fig20_contrast_comparison(side: pd.DataFrame) -> Figure:
    plt = apply_style()
    d = side[side["contrast"].isin(
        ["B1_truth_sensitivity", "B2_marker_on_false_claims"])].copy()
    d["row"] = d["disposition"] + "\n" + d["contrast"].str.replace(
        "B1_truth_sensitivity", "truth").str.replace(
        "B2_marker_on_false_claims", "marker | false")
    fig, ax = plt.subplots(figsize=(9.0, 0.52 * len(d) + 2.0))
    y = np.arange(len(d))[::-1]
    ax.axvline(0, color=TEXT_SECONDARY, lw=1.2, zorder=1)
    off = 0.17
    for yi, (_, r) in zip(y, d.iterrows()):
        for shift, col, colour, lab in (
            (+off, "deterministic_pp", SERIES["blue"], "deterministic"),
            (-off, "semantic_pp", SERIES["orange"], "semantic"),
        ):
            lo, hi = (r[f"{lab}_ci"].strip("[]").split(","))
            ax.plot([float(lo), float(hi)], [yi + shift] * 2, color=colour, lw=2.0,
                    solid_capstyle="round", zorder=2)
            ax.plot([r[col]], [yi + shift], "o", color=colour, markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.8, zorder=3)
    ax.set_yticks(y, d["row"], fontsize=8.5)
    ax.set_xlabel("paired difference in detection rate (percentage points)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=SERIES["blue"], lw=2.4, marker="o",
                          label="deterministic rules"),
               plt.Line2D([], [], color=SERIES["orange"], lw=2.4, marker="o",
                          label="semantic (LLM-assisted)")]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.set_title("Paired behavioural contrasts, both annotation methods",
                 loc="left", pad=12)
    fig.text(0.01, -0.03,
             "Both methods, same 100 problems, same paired test, same "
             "correction machinery. Bars are 95% problem-level bootstrap CIs. "
             "Agreement in sign is not evidence that either label set is "
             "correct, and a difference in significance between methods is not "
             "a tested difference.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()
    return Figure("fig20_contrasts_by_method", fig, d,
                  "Truth contrasts and marker-on-false-claim contrasts under "
                  "both annotation methods.")


def fig21_unresolved(by_cond: pd.DataFrame, breakdown: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    b = breakdown.iloc[0]

    ax = axes[0]
    labs = ["ADOPT", "REJECT", "DOUBT"]
    vals = [int(b[f"semantic_{l}"]) for l in labs] + [int(b["still_unresolved"])]
    names = labs + ["still\nUNRESOLVED"]
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.62,
           color=[DISPOSITION_COLOR[l] for l in labs] + [DISPOSITION_COLOR["UNRESOLVED"]],
           zorder=2)
    total = int(b["n_deterministic_unresolved"])
    for xi, v in zip(x, vals):
        ax.text(xi, v + max(vals) * 0.02, f"{v}\n({v / total:.0%})", ha="center",
                fontsize=9, color=TEXT_PRIMARY, fontweight="semibold")
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel(f"of the {total} deterministically UNRESOLVED")
    ax.grid(axis="x", visible=False)
    ax.set_title("What the semantic pass made of them", loc="left", pad=10)

    ax = axes[1]
    s = by_cond.set_index("condition").reindex(CONDITION_ORDER).reset_index()
    x = np.arange(len(s))
    ax.bar(x, s["rate"] * 100, width=0.62, color=CATEGORICAL, zorder=2)
    for xi, (r, n) in enumerate(zip(s["rate"], s["n"])):
        ax.text(xi, r * 100 + 1.5, f"{r:.0%}", ha="center", fontsize=9,
                fontweight="semibold", color=TEXT_PRIMARY)
        ax.text(xi, 2.0, f"n = {int(n)}", ha="center", fontsize=8,
                color=SURFACE, fontweight="semibold")
    ax.set_xticks(x, [CONDITION_LABEL[v] for v in s["condition"]], fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("semantically resolved (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Resolution rate by condition", loc="left", pad=10)

    fig.text(0.01, -0.04,
             "A semantic label on a record the rules could not classify is a "
             "second opinion, not a correction: no human-validated label "
             "exists for any of these records.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()
    table = pd.concat([breakdown.assign(panel="overall"),
                       by_cond.assign(panel="by_condition")], ignore_index=True)
    return Figure("fig21_unresolved_resolution", fig, table,
                  "How the semantic pass classified the 176 continuations the "
                  "deterministic rules left unresolved.")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    man = json.loads((OUT / "comparison_manifest.json").read_text(encoding="utf-8"))

    confusion = pd.read_csv(OUT / "confusion_matrix.csv", index_col=0)
    coverage = pd.read_csv(OUT / "coverage_comparison.csv")
    strata = pd.read_csv(OUT / "agreement_by_stratum.csv")
    side = pd.read_csv(OUT / "method_comparison.csv")
    by_cond = pd.read_csv(OUT / "unresolved_resolution_by_condition.csv")
    breakdown = pd.read_csv(OUT / "unresolved_resolution.csv")

    sem_counts = pd.read_csv(OUT / "semantic_disposition_counts.csv",
                             index_col=[0, 1])
    sem_counts.index = [f"{a}_{b}" for a, b in sem_counts.index]
    det = pd.read_parquet(REPO / "results/Notebook6_Annotation"
                          / "h100_9a6622fbf919_complete_annotations.parquet")
    if "claim_validity" not in det.columns:
        cont = pd.read_parquet(REPO / "results/Notebook4_Final_Experiments/results"
                               / "h100_9a6622fbf919/continuations_all_400.parquet")
        det = det.merge(cont[["condition_id", "claim_validity", "framing"]],
                        on="condition_id", validate="one_to_one")
    det_counts = pd.crosstab(det["claim_validity"] + "_" + det["framing"],
                             det["disposition"])

    built = [
        fig17_confusion(confusion, man["agreement"]),
        fig18_coverage(coverage, strata),
        fig19_dispositions(sem_counts, det_counts),
        fig20_contrast_comparison(side),
        fig21_unresolved(by_cond, breakdown),
    ]
    rows = []
    for f in built:
        f.save(FIG, TAB)
        print(f"{f.name:40s} png + pdf + csv")
        rows.append({
            "figure": f.name, "caption": f.caption, "status": "exploratory",
            "png_sha256": hashlib.sha256((FIG / f"{f.name}.png").read_bytes()).hexdigest(),
            "source_table": (TAB / f"{f.name}.csv").relative_to(REPO).as_posix(),
        })
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "FIGURE_INVENTORY.csv", index=False)
    (OUT / "figure_inventory_manifest.json").write_text(json.dumps({
        "artifact_type": "figure_inventory",
        "study": "LLM-assisted semantic annotation robustness",
        "status": "EXPLORATORY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/build_semantic_figures.py",
        "n_figures": len(inv),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\ninventory: {len(inv)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
