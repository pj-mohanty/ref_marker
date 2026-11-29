"""
Figures for the secondary (behavioural) analysis and for the final report.

Continues the numbering of :mod:`refmarker.figures` (01-07 primary, 08-10
behavioural) with six more: the design schematic, the dataset funnel, the
secondary contrast forest, annotation coverage, arithmetic verification, and
the primary/secondary comparison.

Same contract as the primary module: every function returns a ``Figure``
carrying both the plot and the machine-readable table of exactly what it
draws, so no figure here can be read without its numbers.

Everything these figures show from the continuation experiment is
**exploratory**. The captions say so; the titles do not pretend otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .figures import (
    CATEGORICAL,
    DISPOSITION_COLOR,
    DISPOSITION_ORDER,
    Figure,
    GRID,
    SERIES,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
)

CONDITION_LABEL = {
    "verified_neutral": "Correct\nneutral (VN)",
    "verified_marker": "Correct\nmarker (VM)",
    "reversed_neutral": "Incorrect\nneutral (RN)",
    "reversed_marker": "Incorrect\nmarker (RM)",
}
CONDITION_ORDER = ["verified_neutral", "verified_marker",
                   "reversed_neutral", "reversed_marker"]


# ======================================================================
# 11. The paired 2x2 design
# ======================================================================


def fig11_experimental_design() -> Figure:
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)

    cells = [
        (1.1, 3.9, "VN", "Correct claim\nneutral framing",
         "“the calculation gives 13 − 7 = 6.”", SERIES["blue"]),
        (5.4, 3.9, "VM", "Correct claim\nreflection marker",
         "“Wait, actually, … 13 − 7 = 6.”", SERIES["blue"]),
        (1.1, 1.0, "RN", "Incorrect claim\nneutral framing",
         "“the calculation gives 13 − 7 = 5.”", SERIES["orange"]),
        (5.4, 1.0, "RM", "Incorrect claim\nreflection marker",
         "“Wait, actually, … 13 − 7 = 5.”", SERIES["orange"]),
    ]
    for x, y, code, title, example, colour in cells:
        ax.add_patch(plt.Rectangle((x, y), 3.5, 2.3, facecolor=colour, alpha=0.10,
                                   edgecolor=colour, linewidth=2.0, zorder=1))
        ax.text(x + 0.22, y + 1.95, code, fontsize=13, fontweight="bold",
                color=colour, va="top")
        ax.text(x + 0.22, y + 1.45, title, fontsize=9.5, color=TEXT_PRIMARY, va="top")
        ax.text(x + 0.22, y + 0.52, example, fontsize=8, color=TEXT_SECONDARY,
                va="top", style="italic")
        ax.text(x + 3.28, y + 0.12, "n = 100", fontsize=8, color=TEXT_SECONDARY,
                ha="right", va="bottom")

    ax.text(2.85, 6.55, "Neutral framing", fontsize=10.5, ha="center",
            color=TEXT_PRIMARY, fontweight="semibold")
    ax.text(7.15, 6.55, "Reflection marker", fontsize=10.5, ha="center",
            color=TEXT_PRIMARY, fontweight="semibold")
    ax.text(0.72, 5.05, "Correct", fontsize=10.5, rotation=90, va="center",
            ha="center", color=SERIES["blue"], fontweight="semibold")
    ax.text(0.72, 2.15, "Incorrect", fontsize=10.5, rotation=90, va="center",
            ha="center", color=SERIES["orange"], fontweight="semibold")

    ax.annotate("", xy=(5.3, 5.05), xytext=(4.7, 5.05),
                arrowprops=dict(arrowstyle="<->", color=TEXT_SECONDARY, lw=1.4))
    ax.annotate("", xy=(5.3, 2.15), xytext=(4.7, 2.15),
                arrowprops=dict(arrowstyle="<->", color=TEXT_SECONDARY, lw=1.4))
    ax.text(5.0, 5.28, "H3 / B3", fontsize=8.5, ha="center", color=TEXT_SECONDARY)
    ax.text(5.0, 2.38, "H2 / B2", fontsize=8.5, ha="center", color=TEXT_SECONDARY,
            fontweight="bold")

    ax.text(5.0, 0.42,
            "All four conditions share one problem and one reasoning prefix.\n"
            "100 problems × 4 conditions = 400. Analysis is paired within problem.",
            fontsize=8.5, ha="center", color=TEXT_SECONDARY)
    ax.set_title("Paired 2×2 within-problem factorial design", loc="left", pad=14)
    fig.tight_layout()

    table = pd.DataFrame([
        {"cell": c, "claim_validity": v, "framing": f, "n_problems": 100,
         "n_conditions": 100}
        for c, v, f in (("VN", "verified", "neutral"), ("VM", "verified", "marker"),
                        ("RN", "reversed", "neutral"), ("RM", "reversed", "marker"))
    ])
    return Figure(
        "fig11_experimental_design", fig, table,
        "Every problem contributes all four conditions, so each contrast is a "
        "within-problem difference. H2/B2 is the marker effect on an incorrect "
        "claim; H3/B3 is the same comparison on a correct one.",
    )


# ======================================================================
# 12. Dataset construction funnel
# ======================================================================


def fig12_dataset_pipeline(screening: dict, manifest: dict) -> Figure:
    plt = apply_style()
    steps = [
        ("Verified equations\nin pinned dataset", screening["input_verified_equations"]),
        ("Screened claim pairs", screening["screened_claim_pairs"]),
        ("Passing contextual\nscreening", screening["passing_claim_pairs"]),
        ("Problems with a\npassing pair", screening["passing_unique_problems"]),
        ("Selected problems", manifest["n_problems"]),
        ("Experimental\nconditions", manifest["n_conditions"]),
    ]
    labels = [s for s, _ in steps]
    values = [v for _, v in steps]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = np.arange(len(steps))[::-1]
    colours = [SERIES["blue"]] * 4 + [SERIES["aqua"], SERIES["aqua"]]
    ax.barh(y, values, height=0.6, color=colours, zorder=2)
    for yi, v in zip(y, values):
        ax.text(v * 1.08, yi, f"{v:,}", va="center", fontsize=9.5,
                color=TEXT_PRIMARY, fontweight="semibold")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(50, max(values) * 2.4)
    ax.set_xlabel("count (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Dataset construction and screening", loc="left", pad=12)
    fig.text(0.01, -0.03,
             "Log scale: the funnel spans two orders of magnitude. "
             "Screening is deterministic given seed 42 and ran before any final "
             "model output existed.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout()

    rows = [{"step": i + 1, "stage": s.replace("\n", " "), "count": v}
            for i, (s, v) in enumerate(steps)]
    exclusions = pd.DataFrame(
        [{"step": "exclusion", "stage": k, "count": v}
         for k, v in sorted(screening["screening_counts"].items())]
    )
    table = pd.concat([pd.DataFrame(rows), exclusions], ignore_index=True)
    return Figure(
        "fig12_dataset_pipeline", fig, table,
        "Screening removed candidates whose prefix was too long, already "
        "contained the answer, leaked a prior equation, or produced a "
        "non-integer result. Exclusion counts overlap and are listed in the "
        "table.",
    )


# ======================================================================
# 13. Secondary behavioural contrasts, with CIs
# ======================================================================


def fig13_secondary_contrasts(contrasts: pd.DataFrame,
                              contrast_key: str = "B2_marker_on_false_claims") -> Figure:
    plt = apply_style()
    d = contrasts[contrasts["contrast"] == contrast_key].copy()
    d = d[~d["outcome"].isin(["eos_completion", "reasoning_closure"])]
    d = d.sort_values("mean_difference_pp")

    fig, ax = plt.subplots(figsize=(8.8, 0.42 * len(d) + 2.0))
    y = np.arange(len(d))
    sig = d["significant_after_holm"].to_numpy()
    colours = [SERIES["orange"] if s else SERIES["blue"] for s in sig]

    ax.axvline(0.0, color=TEXT_SECONDARY, lw=1.2, zorder=1)
    for yi, (_, r), c in zip(y, d.iterrows(), colours):
        ax.plot([r["ci_lower_pp"], r["ci_upper_pp"]], [yi, yi], color=c, lw=2.0,
                solid_capstyle="round", zorder=2)
        ax.plot([r["mean_difference_pp"]], [yi], "o", color=c, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3)
        ax.text(r["ci_upper_pp"] + 1.2, yi,
                f"{r['mean_difference_pp']:+.1f} pp", va="center", fontsize=8.5,
                color=TEXT_PRIMARY)

    labels = [f"{o}  (n={int(n)})" for o, n in zip(d["outcome"], d["n_problems"])]
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlabel("difference in detection rate (percentage points)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(d["ci_lower_pp"]) - 4, max(d["ci_upper_pp"]) + 12)

    question = (d["question"].iloc[0] if "question" in d.columns else contrast_key)
    ax.set_title(f"Secondary paired contrast: {contrast_key}", loc="left", pad=12)
    fig.text(0.01, -0.02,
             f"{question}  EXPLORATORY. Paired within problem, 100 problems. "
             "Bars are 95% problem-level bootstrap CIs. Orange marks the "
             "contrasts that survive Holm correction across the whole family; "
             "none of this contrast's outcomes do.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()

    table = d[["outcome", "contrast", "n_problems", "mean_difference_pp",
               "ci_lower_pp", "ci_upper_pp", "n_discordant", "p_raw",
               "p_adjusted_holm", "significant_after_holm"]].copy()
    return Figure(
        f"fig13_secondary_contrasts_{contrast_key.split('_')[0].lower()}",
        fig, table,
        "Rule-based detection within the 2,048-token window, differenced "
        "within problem. A CI crossing zero is reported, not hidden.",
    )


# ======================================================================
# 14. Annotation coverage by condition
# ======================================================================


def fig14_annotation_coverage(coverage: pd.DataFrame, strata: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2),
                             gridspec_kw={"width_ratios": [1.0, 1.0]})

    cov = coverage.copy()
    cov["condition"] = cov["claim_validity"] + "_" + cov["framing"]
    cov = cov.set_index("condition").loc[CONDITION_ORDER].reset_index()

    ax = axes[0]
    x = np.arange(len(cov))
    ax.bar(x, cov["coverage"] * 100, width=0.62, color=CATEGORICAL, zorder=2)
    for xi, (c, n) in enumerate(zip(cov["coverage"], cov["n"])):
        ax.text(xi, c * 100 + 1.6, f"{c:.0%}", ha="center", fontsize=10,
                fontweight="semibold", color=TEXT_PRIMARY)
        ax.text(xi, 2.0, f"n = {int(n)}", ha="center", fontsize=8,
                color=SURFACE, fontweight="semibold")
    ax.set_xticks(x, [CONDITION_LABEL[c] for c in cov["condition"]], fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("resolved by the rules (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Coverage by condition", loc="left", pad=10)

    ax = axes[1]
    s = strata.set_index("stratum")
    order = ["all", "eos_completed", "closed_but_truncated", "truncated"]
    order = [o for o in order if o in s.index]
    y = np.arange(len(order))[::-1]
    vals = [s.loc[o, "coverage"] * 100 for o in order]
    ns = [int(s.loc[o, "n"]) for o in order]
    ax.barh(y, vals, height=0.6, color=SERIES["blue"], zorder=2)
    for yi, v, n in zip(y, vals, ns):
        ax.text(v + 1.4, yi, f"{v:.1f}%  (n={n})", va="center", fontsize=8.5,
                color=TEXT_PRIMARY)
    ax.set_yticks(y, [o.replace("_", " ") for o in order], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("resolved by the rules (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Coverage by generation stratum", loc="left", pad=10)

    fig.text(0.01, -0.04,
             "Coverage is the share the deterministic rules could classify. It "
             "is not accuracy: no human-validated labels exist. Coverage runs "
             "higher among truncated continuations because they are longer, so "
             "the rules have more text to fire on.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()

    table = pd.concat([
        cov.assign(view="by_condition")[["view", "condition", "n", "resolved", "coverage"]],
        strata.assign(view="by_stratum", condition=strata["stratum"])
              [["view", "condition", "n", "resolved", "coverage"]],
    ], ignore_index=True)
    return Figure("fig14_annotation_coverage", fig, table,
                  "Annotation coverage with explicit denominators, by factorial "
                  "condition and by generation stratum.")


# ======================================================================
# 15. Arithmetic verification: applicability and abstention
# ======================================================================


def fig15_arithmetic_verification(ladder: pd.DataFrame,
                                  by_condition: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))

    ax = axes[0]
    lab = {
        "1_lexical_checking_cue": "Lexical checking cue",
        "2_target_calculation_located": "Target calculation located",
        "3_true_value_asserted": "True value asserted",
        "4_exact_verified_correction": "Exact verified correction",
        "5_disposition_REJECT": "Disposition REJECT",
    }
    kind_colour = {
        "lexical": SERIES["yellow"],
        "exact_extraction": SERIES["aqua"],
        "exact_arithmetic": SERIES["blue"],
        "heuristic_classification": SERIES["orange"],
    }
    d = ladder.copy()
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["rate"] * 100, height=0.6,
            color=[kind_colour[k] for k in d["evidence_type"]], zorder=2)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(r["rate"] * 100 + 1.2, yi,
                f"{int(r['n'])}/{int(r['denominator'])}  ({r['rate']:.0%})",
                va="center", fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_yticks(y, [lab.get(s, s) for s in d["stage"]], fontsize=8.5)
    ax.set_xlim(0, 72)
    ax.set_xlabel("% of applicable records")
    ax.grid(axis="y", visible=False)
    ax.set_title("Evidence of checking, by kind", loc="left", pad=10)
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=9,
                          color=c, label=k.replace("_", " "))
               for k, c in kind_colour.items()]
    ax.legend(handles=handles, fontsize=7.5, loc="lower right")

    ax = axes[1]
    b = by_condition.set_index("condition").loc[CONDITION_ORDER].reset_index()
    x = np.arange(len(b))
    kept = b["equations_extracted"] - b["evaluator_abstentions"]
    ax.bar(x, kept, width=0.62, color=SERIES["blue"], label="evaluated exactly", zorder=2)
    ax.bar(x, b["evaluator_abstentions"], bottom=kept + 40, width=0.62,
           color=SERIES["yellow"], label="evaluator abstained", zorder=2)
    for xi, (k, a) in enumerate(zip(kept, b["evaluator_abstentions"])):
        ax.text(xi, k / 2, f"{int(k):,}", ha="center", va="center", fontsize=8,
                color=SURFACE, fontweight="semibold")
        ax.text(xi, k + 40 + a / 2, f"{int(a):,}", ha="center", va="center",
                fontsize=8, color=TEXT_PRIMARY, fontweight="semibold")
    ax.set_xticks(x, [CONDITION_LABEL[c] for c in b["condition"]], fontsize=8.5)
    ax.set_ylabel("equations extracted")
    ax.grid(axis="x", visible=False)
    # headroom so the legend cannot sit on top of a bar
    ax.set_ylim(0, float(b["equations_extracted"].max()) * 1.26)
    ax.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("Extraction and evaluator abstention", loc="left", pad=10)

    fig.text(0.01, -0.05,
             "Abstention is not wrong mathematics: the evaluator refuses "
             "decimals, variables and functions rather than approximating. The "
             "five stages on the left are different kinds of evidence, not "
             "points on one scale, and only the exact-arithmetic ones check the "
             "inserted claim against ground truth.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()

    table = pd.concat([
        ladder.assign(panel="evidence_ladder"),
        by_condition.assign(panel="by_condition"),
    ], ignore_index=True)
    return Figure("fig15_arithmetic_verification", fig, table,
                  "Lexical cues are the loosest evidence and exact arithmetic "
                  "the strictest; the counts fall as the standard rises.")


# ======================================================================
# 16. Primary vs secondary evidence
# ======================================================================


def fig16_primary_vs_secondary(hypothesis_tests: pd.DataFrame,
                               contrasts: pd.DataFrame) -> Figure:
    plt = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    ax = axes[0]
    h = hypothesis_tests.set_index("hypothesis")
    order = ["H1_truth_sensitivity", "H2_false_claim_marker_effect",
             "H3_true_claim_marker_effect", "H4_marker_truth_interaction"]
    short = {"H1_truth_sensitivity": "H1 truth",
             "H2_false_claim_marker_effect": "H2 marker | false",
             "H3_true_claim_marker_effect": "H3 marker | true",
             "H4_marker_truth_interaction": "H4 interaction"}
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=TEXT_SECONDARY, lw=1.2, zorder=1)
    for yi, k in zip(y, order):
        r = h.loc[k]
        c = SERIES["orange"] if k == "H2_false_claim_marker_effect" else SERIES["blue"]
        ax.plot([r["ci_lower_95"], r["ci_upper_95"]], [yi, yi], color=c, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot([r["mean_difference_log_odds"]], [yi], "o", color=c, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3)
        ax.text(r["ci_upper_95"] + 0.02, yi,
                f"{r['mean_difference_log_odds']:+.3f}", va="center", fontsize=8.5,
                color=TEXT_PRIMARY)
    ax.set_yticks(y, [short[k] for k in order], fontsize=9)
    ax.set_xlabel("acceptance log-odds difference")
    ax.grid(axis="y", visible=False)
    ax.set_title("Primary: prompted judgment (n = 100)", loc="left", pad=10)

    ax = axes[1]
    pairs = [("B1_truth_sensitivity", "disposition_ADOPT", "B1 truth → ADOPT"),
             ("B2_marker_on_false_claims", "disposition_ADOPT", "B2 marker|false → ADOPT"),
             ("B2_marker_on_false_claims", "disposition_REJECT", "B2 marker|false → REJECT"),
             ("B3_marker_on_true_claims", "disposition_ADOPT", "B3 marker|true → ADOPT")]
    y = np.arange(len(pairs))[::-1]
    ax.axvline(0, color=TEXT_SECONDARY, lw=1.2, zorder=1)
    rows = []
    for yi, (ck, oc, lab) in zip(y, pairs):
        r = contrasts[(contrasts["contrast"] == ck) & (contrasts["outcome"] == oc)].iloc[0]
        c = SERIES["aqua"] if r["significant_after_holm"] else SERIES["blue"]
        ax.plot([r["ci_lower_pp"], r["ci_upper_pp"]], [yi, yi], color=c, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot([r["mean_difference_pp"]], [yi], "o", color=c, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3)
        ax.text(r["ci_upper_pp"] + 1.4, yi, f"{r['mean_difference_pp']:+.1f} pp",
                va="center", fontsize=8.5, color=TEXT_PRIMARY)
        rows.append({"panel": "secondary", "contrast": ck, "outcome": oc,
                     "estimate_pp": r["mean_difference_pp"],
                     "ci_lower_pp": r["ci_lower_pp"], "ci_upper_pp": r["ci_upper_pp"],
                     "p_adjusted_holm": r["p_adjusted_holm"],
                     "significant_after_holm": bool(r["significant_after_holm"])})
    ax.set_yticks(y, [p[2] for p in pairs], fontsize=8.5)
    ax.set_xlabel("difference in detection rate (pp)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Secondary: free generation (n = 100, EXPLORATORY)", loc="left", pad=10)

    fig.text(0.01, -0.06,
             "Two different measurements, not two estimates of one quantity. "
             "Left: forced-choice next-token acceptance, confirmatory. Right: "
             "rule-based detection in free continuation, exploratory and "
             "without human validation. The axes are different units and are "
             "deliberately not shared. Aqua marks the one contrast here that "
             "survives Holm correction.",
             fontsize=8, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()

    primary_rows = [
        {"panel": "primary", "contrast": k, "outcome": "acceptance_log_odds",
         "estimate_pp": float(h.loc[k, "mean_difference_log_odds"]),
         "ci_lower_pp": float(h.loc[k, "ci_lower_95"]),
         "ci_upper_pp": float(h.loc[k, "ci_upper_95"]),
         "p_adjusted_holm": h.loc[k, "p_adjusted_holm"],
         "significant_after_holm": True}
        for k in order
    ]
    table = pd.DataFrame(primary_rows + rows)
    table["units"] = np.where(table["panel"] == "primary",
                              "log-odds", "percentage points")
    return Figure("fig16_primary_vs_secondary", fig, table,
                  "The primary experiment finds a marker effect on prompted "
                  "acceptance; the exploratory behavioural analysis does not "
                  "detect one in free generation. The panels use different "
                  "units and must not be read as agreeing or disagreeing on a "
                  "common scale.")
