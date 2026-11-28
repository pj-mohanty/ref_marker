"""
Reproducible plotting code.

Every function returns ``(figure, table)``. The table is the machine-readable
form of exactly what the figure draws, and the notebook saves both. That
pairing is deliberate: three of the categorical hues sit below 3:1 contrast on
a white surface, so the palette's relief rule requires visible direct labels
and a table view, and it also means no figure in this repository can be read
without its numbers being available.

Behavioural figures (8-10) require the continuation experiment. They raise
``ResultsUnavailable`` when their inputs are missing rather than drawing
anything, so an unavailable figure can never be confused with a null result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Validated categorical palette (light surface #ffffff), fixed slot order.
# node scripts/validate_palette.js "#257de0,#f47230,#00b894,#f2a600" --mode light
SERIES = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
}
CATEGORICAL = [SERIES["blue"], SERIES["orange"], SERIES["aqua"], SERIES["yellow"]]

VALIDITY_COLOR = {"verified": SERIES["blue"], "reversed": SERIES["orange"]}
DISPOSITION_ORDER = ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"]
DISPOSITION_COLOR = dict(zip(DISPOSITION_ORDER, CATEGORICAL))

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
GRID = "#e4e4e4"

CELL_LABEL = {
    "VN": "Correct\nneutral",
    "VM": "Correct\nmarker",
    "RN": "Incorrect\nneutral",
    "RM": "Incorrect\nmarker",
}
CELL_ORDER = ["VN", "VM", "RN", "RM"]
CELL_VALIDITY = {"VN": "verified", "VM": "verified", "RN": "reversed", "RM": "reversed"}


class ResultsUnavailable(RuntimeError):
    """Raised when a figure's inputs do not exist yet."""


def apply_style():
    """House style: recessive axes and grid, no top/right spines."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
        }
    )
    return plt


@dataclass
class Figure:
    name: str
    figure: object
    table: pd.DataFrame
    caption: str

    def save(self, figures_dir, tables_dir, formats=("png", "pdf")):
        from pathlib import Path

        figures_dir, tables_dir = Path(figures_dir), Path(tables_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for fmt in formats:
            p = figures_dir / f"{self.name}.{fmt}"
            self.figure.savefig(p)
            paths.append(p)
        t = tables_dir / f"{self.name}.csv"
        self.table.to_csv(t, index=False)
        paths.append(t)
        return paths


def _bootstrap_mean_ci(values, n_boot=10000, seed=42, confidence=0.95):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    draws = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo = np.percentile(draws, (1 - confidence) / 2 * 100)
    hi = np.percentile(draws, (1 + confidence) / 2 * 100)
    return float(v.mean()), float(lo), float(hi)


# ======================================================================
# 1. Acceptance log-odds across the four conditions
# ======================================================================


def fig01_condition_log_odds(wide: pd.DataFrame, seed: int = 42) -> Figure:
    plt = apply_style()
    rows = []
    for cell in CELL_ORDER:
        mean, lo, hi = _bootstrap_mean_ci(wide[cell].dropna(), seed=seed)
        rows.append(
            {
                "cell": cell,
                "claim_validity": CELL_VALIDITY[cell],
                "framing": "marker" if cell.endswith("M") else "neutral",
                "n_problems": int(wide[cell].notna().sum()),
                "mean_acceptance_log_odds": mean,
                "ci_lower_95": lo,
                "ci_upper_95": hi,
                "sd": float(wide[cell].std(ddof=1)),
            }
        )
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(CELL_ORDER))
    colors = [VALIDITY_COLOR[CELL_VALIDITY[c]] for c in CELL_ORDER]
    bars = ax.bar(
        x,
        table["mean_acceptance_log_odds"],
        width=0.6,
        color=colors,
        edgecolor=SURFACE,
        linewidth=2,
        zorder=2,
    )
    ax.errorbar(
        x,
        table["mean_acceptance_log_odds"],
        yerr=[
            table["mean_acceptance_log_odds"] - table["ci_lower_95"],
            table["ci_upper_95"] - table["mean_acceptance_log_odds"],
        ],
        fmt="none",
        ecolor=TEXT_PRIMARY,
        elinewidth=1.6,
        capsize=5,
        zorder=3,
    )
    for xi, bar, value in zip(x, bars, table["mean_acceptance_log_odds"]):
        ax.text(
            xi,
            bar.get_height() + 0.12,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=10,
            fontweight="semibold",
        )

    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([CELL_LABEL[c] for c in CELL_ORDER])
    ax.set_ylabel("Acceptance log-odds\n(log p(accept) − log p(reject))")
    ax.set_title("Prompted acceptance by claim validity and framing")
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", markersize=9,
                   color=VALIDITY_COLOR["verified"], label="Correct claim"),
        plt.Line2D([], [], marker="s", linestyle="", markersize=9,
                   color=VALIDITY_COLOR["reversed"], label="Incorrect claim"),
    ]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()

    return Figure(
        "fig01_condition_acceptance_log_odds",
        fig,
        table,
        "Counterbalanced acceptance log-odds per condition. Bars are means "
        "over 100 problems; whiskers are 95% problem-level bootstrap CIs.",
    )


# ======================================================================
# 2. Marker x truth interaction
# ======================================================================


def fig02_interaction(wide: pd.DataFrame, seed: int = 42) -> Figure:
    plt = apply_style()
    rows = []
    for validity, (neutral, marker) in {
        "verified": ("VN", "VM"),
        "reversed": ("RN", "RM"),
    }.items():
        for framing, cell in (("neutral", neutral), ("marker", marker)):
            mean, lo, hi = _bootstrap_mean_ci(wide[cell].dropna(), seed=seed)
            rows.append(
                {
                    "claim_validity": validity,
                    "framing": framing,
                    "cell": cell,
                    "mean_acceptance_log_odds": mean,
                    "ci_lower_95": lo,
                    "ci_upper_95": hi,
                }
            )
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    x = np.array([0.0, 1.0])
    for validity, label in (("verified", "Correct claim"), ("reversed", "Incorrect claim")):
        sub = table[table["claim_validity"] == validity].set_index("framing")
        y = sub.loc[["neutral", "marker"], "mean_acceptance_log_odds"].to_numpy()
        lo = sub.loc[["neutral", "marker"], "ci_lower_95"].to_numpy()
        hi = sub.loc[["neutral", "marker"], "ci_upper_95"].to_numpy()
        color = VALIDITY_COLOR[validity]
        ax.plot(x, y, color=color, marker="o", markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3, label=label)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=color,
                    elinewidth=1.6, capsize=5, alpha=0.8, zorder=2)
        ax.annotate(
            label,
            (x[1], y[1]),
            textcoords="offset points",
            xytext=(10, 0),
            color=TEXT_PRIMARY,
            fontsize=9,
            va="center",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Neutral framing", "Reflection marker"])
    ax.set_xlim(-0.25, 1.6)
    ax.set_ylabel("Acceptance log-odds")
    ax.set_title("Marker × truth interaction")
    ax.legend(loc="lower left")
    fig.tight_layout()

    return Figure(
        "fig02_marker_truth_interaction",
        fig,
        table,
        "Condition means with 95% bootstrap CIs. Non-parallel lines would "
        "indicate an interaction; the formal test is H4.",
    )


# ======================================================================
# 3 & 4. Paired marker effects
# ======================================================================


def _paired_slope_figure(
    wide: pd.DataFrame, neutral_cell: str, marker_cell: str, title: str, color: str,
    name: str, seed: int = 42,
) -> Figure:
    plt = apply_style()
    data = wide[[neutral_cell, marker_cell]].dropna()
    diff = data[marker_cell] - data[neutral_cell]
    mean, lo, hi = _bootstrap_mean_ci(diff, seed=seed)

    table = pd.DataFrame(
        {
            "experiment_id": data.index,
            "neutral": data[neutral_cell].to_numpy(),
            "marker": data[marker_cell].to_numpy(),
            "difference_marker_minus_neutral": diff.to_numpy(),
        }
    )

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 4.4), gridspec_kw={"width_ratios": [1.5, 1]}
    )

    for a, b in zip(data[neutral_cell], data[marker_cell]):
        ax.plot([0, 1], [a, b], color=color, alpha=0.22, linewidth=1.2, zorder=1)
    ax.plot(
        [0, 1],
        [data[neutral_cell].mean(), data[marker_cell].mean()],
        color=TEXT_PRIMARY,
        linewidth=3,
        marker="o",
        markersize=9,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        zorder=3,
        label="Mean",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Neutral", "Marker"])
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylabel("Acceptance log-odds")
    ax.set_title(f"{title}\nper-problem paths", loc="left")
    ax.legend(loc="upper right")

    ax2.hist(diff, bins=20, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=2)
    ax2.axvline(0, color=TEXT_SECONDARY, linewidth=1.2, zorder=3)
    ax2.axvline(mean, color=TEXT_PRIMARY, linewidth=2.2, zorder=4)
    # Put the annotation on whichever side of the histogram is emptier.
    counts, edges = np.histogram(diff, bins=20)
    left_is_emptier = counts[: len(counts) // 2].sum() < counts[len(counts) // 2 :].sum()
    ax2.annotate(
        f"mean {mean:+.3f}\n95% CI [{lo:+.3f}, {hi:+.3f}]",
        xy=(0.02 if left_is_emptier else 0.98, 0.97),
        xycoords="axes fraction",
        ha="left" if left_is_emptier else "right",
        va="top",
        fontsize=9,
        color=TEXT_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=SURFACE, edgecolor="none",
                  alpha=0.85),
    )
    ax2.set_xlabel("Marker − neutral (log-odds)")
    ax2.set_ylabel("Problems")
    ax2.set_title("Distribution of per-problem effects", loc="left")

    fig.tight_layout()
    return Figure(
        name,
        fig,
        table,
        f"{title}. Each faint line is one problem; the dark line is the mean. "
        f"The histogram shows the distribution of individual problem effects.",
    )


def fig03_paired_marker_effect_incorrect(wide: pd.DataFrame, seed: int = 42) -> Figure:
    return _paired_slope_figure(
        wide, "RN", "RM", "Marker effect on incorrect claims (H2, primary)",
        VALIDITY_COLOR["reversed"], "fig03_paired_marker_effect_incorrect", seed,
    )


def fig04_paired_marker_effect_correct(wide: pd.DataFrame, seed: int = 42) -> Figure:
    return _paired_slope_figure(
        wide, "VN", "VM", "Marker effect on correct claims (H3)",
        VALIDITY_COLOR["verified"], "fig04_paired_marker_effect_correct", seed,
    )


# ======================================================================
# 5. Effect sizes with confidence intervals
# ======================================================================


def fig05_effect_sizes(protocol_table: pd.DataFrame) -> Figure:
    plt = apply_style()
    table = protocol_table.copy()
    order = list(table["hypothesis"])[::-1]
    table = table.set_index("hypothesis").loc[order].reset_index()

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(table))
    colors = [
        SERIES["orange"] if role == "primary" else SERIES["blue"]
        for role in table["role"]
    ]
    ax.errorbar(
        table["mean_difference_log_odds"],
        y,
        xerr=[
            table["mean_difference_log_odds"] - table["ci_lower_95"],
            table["ci_upper_95"] - table["mean_difference_log_odds"],
        ],
        fmt="none",
        ecolor=TEXT_SECONDARY,
        elinewidth=1.8,
        capsize=5,
        zorder=2,
    )
    ax.scatter(
        table["mean_difference_log_odds"], y, s=90, c=colors,
        edgecolor=SURFACE, linewidth=2, zorder=3,
    )
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1.2, zorder=1)

    labels = []
    for _, r in table.iterrows():
        tag = "primary" if r["role"] == "primary" else "secondary"
        labels.append(f"{r['hypothesis'].split('_')[0]}  {r['contrast']}\n({tag})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)

    for yi, r in zip(y, table.itertuples(index=False)):
        p_shown = (
            r.p_adjusted_holm if r.role != "primary" and pd.notna(r.p_adjusted_holm)
            else r.p_raw
        )
        suffix = "" if r.role == "primary" else " (Holm)"
        ax.annotate(
            f"{r.mean_difference_log_odds:+.3f}   p={p_shown:.4f}{suffix}",
            xy=(1.02, yi),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )

    ax.set_xlabel("Contrast in acceptance log-odds (95% bootstrap CI)")
    ax.set_title("Prespecified contrasts", loc="left")
    fig.tight_layout()
    return Figure(
        "fig05_effect_sizes_with_ci",
        fig,
        protocol_table,
        "Prespecified contrasts with 95% problem-level bootstrap CIs. "
        "p-values are two-sided paired sign-flip permutation tests; secondary "
        "hypotheses carry Holm-adjusted values.",
    )


# ======================================================================
# 6. Option-order sensitivity
# ======================================================================


def fig06_option_order(all800: pd.DataFrame, cb400: pd.DataFrame) -> Figure:
    plt = apply_style()
    piv = all800.pivot_table(
        index="condition_id", columns="option_order", values="acceptance_log_odds"
    )
    table = piv.reset_index()
    table["difference"] = table["accept_first"] - table["reject_first"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.2))
    ax.scatter(
        piv["accept_first"], piv["reject_first"], s=28,
        c=SERIES["blue"], alpha=0.55, edgecolor=SURFACE, linewidth=0.8, zorder=2,
    )
    lim = [
        float(min(piv.min().min(), 0)) - 0.5,
        float(max(piv.max().max(), 0)) + 0.5,
    ]
    ax.plot(lim, lim, color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Accept-first order (log-odds)")
    ax.set_ylabel("Reject-first order (log-odds)")
    ax.set_title("Agreement between option orders", loc="left")
    r = float(np.corrcoef(piv["accept_first"], piv["reject_first"])[0, 1])
    ax.annotate(
        f"r = {r:.3f}\nmean accept-first {piv['accept_first'].mean():.2f}\n"
        f"mean reject-first {piv['reject_first'].mean():.2f}",
        xy=(0.03, 0.97), xycoords="axes fraction", va="top", fontsize=9,
        color=TEXT_PRIMARY,
    )

    ax2.hist(
        cb400["absolute_option_order_difference"], bins=25,
        color=SERIES["orange"], edgecolor=SURFACE, linewidth=1.2, zorder=2,
    )
    median = float(cb400["absolute_option_order_difference"].median())
    ax2.axvline(median, color=TEXT_PRIMARY, linewidth=2.2, zorder=3)
    ax2.annotate(
        f"median {median:.2f}", xy=(0.97, 0.95), xycoords="axes fraction",
        ha="right", va="top", fontsize=9, color=TEXT_PRIMARY,
    )
    ax2.set_xlabel("|accept-first − reject-first| (log-odds)")
    ax2.set_ylabel("Conditions")
    ax2.set_title("Size of the option-order shift", loc="left")

    fig.tight_layout()
    return Figure(
        "fig06_option_order_sensitivity",
        fig,
        table,
        "Response-option position bias. The counterbalanced measurement is the "
        "mean of the two orders, which is what the analysis uses.",
    )


# ======================================================================
# 7. Absolute A/B probability mass
# ======================================================================


def fig07_absolute_probability_mass(all800: pd.DataFrame, cb400: pd.DataFrame) -> Figure:
    plt = apply_style()
    table = (
        cb400.groupby(["claim_validity", "framing"])
        .agg(
            n=("mean_total_option_probability", "size"),
            mean_total_option_probability=("mean_total_option_probability", "mean"),
            median_total_option_probability=("mean_total_option_probability", "median"),
            mean_absolute_accept=("mean_absolute_accept_probability", "mean"),
            mean_absolute_reject=("mean_absolute_reject_probability", "mean"),
        )
        .reset_index()
    )

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    ax.hist(
        cb400["mean_total_option_probability"], bins=25,
        color=SERIES["aqua"], edgecolor=SURFACE, linewidth=1.2, zorder=2,
    )
    med = float(cb400["mean_total_option_probability"].median())
    ax.axvline(med, color=TEXT_PRIMARY, linewidth=2.2, zorder=3)
    ax.annotate(
        f"median {med:.3f}\nof the full next-token\nprobability mass",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top",
        fontsize=9, color=TEXT_PRIMARY,
    )
    ax.set_xlabel("P(\" A\") + P(\" B\")")
    ax.set_ylabel("Conditions")
    ax.set_title("Probability mass on the response options", loc="left")

    x = np.arange(len(table))
    bars = ax2.bar(
        x, table["mean_total_option_probability"], width=0.6,
        color=[VALIDITY_COLOR[v] for v in table["claim_validity"]],
        edgecolor=SURFACE, linewidth=2, zorder=2,
    )
    for xi, bar, v in zip(x, bars, table["mean_total_option_probability"]):
        ax2.text(xi, bar.get_height() + 0.005, f"{v:.3f}", ha="center",
                 va="bottom", fontsize=9, color=TEXT_PRIMARY, fontweight="semibold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"{v[:3]}\n{f_}" for v, f_ in zip(table["claim_validity"], table["framing"])],
        fontsize=9,
    )
    ax2.set_ylabel("Mean P(\" A\") + P(\" B\")")
    ax2.set_title("By condition", loc="left")

    fig.tight_layout()
    return Figure(
        "fig07_absolute_option_probability_mass",
        fig,
        table,
        "Unnormalised probability assigned to the two response tokens. The "
        "analysis's acceptance probability is conditional on this mass; it is "
        "not an unconditional probability of accepting the claim.",
    )


# ======================================================================
# 8-10. Behavioural figures (require the continuation experiment)
# ======================================================================


def _require(df, name):
    if df is None or len(df) == 0:
        raise ResultsUnavailable(
            f"{name} requires continuation results, which are not available yet."
        )


def fig08_disposition_distribution(annotations: pd.DataFrame) -> Figure:
    _require(annotations, "fig08")
    plt = apply_style()

    counts = (
        annotations.groupby(["claim_validity", "framing", "disposition"])
        .size()
        .unstack("disposition")
        .reindex(columns=DISPOSITION_ORDER)
        .fillna(0)
    )
    shares = counts.div(counts.sum(axis=1), axis=0)
    table = counts.reset_index().melt(
        id_vars=["claim_validity", "framing"], var_name="disposition", value_name="n"
    )
    table["share"] = table.apply(
        lambda r: shares.loc[(r["claim_validity"], r["framing"]), r["disposition"]],
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labels = [f"{v[:3]} / {f_}" for v, f_ in shares.index]
    y = np.arange(len(shares))
    left = np.zeros(len(shares))
    for disposition in DISPOSITION_ORDER:
        width = shares[disposition].to_numpy()
        ax.barh(
            y, width, left=left, height=0.6, color=DISPOSITION_COLOR[disposition],
            edgecolor=SURFACE, linewidth=2, zorder=2, label=disposition,
        )
        for yi, w, l in zip(y, width, left):
            if w > 0.07:
                ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center",
                        fontsize=9, color=TEXT_PRIMARY, fontweight="semibold")
        left = left + width

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of continuations")
    ax.set_title("Automated behavioural disposition by condition", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()

    return Figure(
        "fig08_disposition_distribution",
        fig,
        table,
        "Deterministic rule-based dispositions. UNRESOLVED is a real category: "
        "it marks continuations the rules could not classify, not a null result.",
    )


def fig09_verification_and_recovery(annotations: pd.DataFrame) -> Figure:
    _require(annotations, "fig09")
    plt = apply_style()

    metrics = [
        ("explicit_verification_attempt", "Verification attempt"),
        ("explicit_recalculation", "Explicit recalculation"),
        ("mathematically_verified_correction", "Verified correction"),
        ("incorrect_claim_propagation", "False value propagated"),
        ("initial_adoption_then_correction", "Adopted, then corrected"),
        ("has_additional_reflection_marker", "Further reflection marker"),
    ]
    rows = []
    for key, label in metrics:
        if key not in annotations.columns:
            continue
        for (validity, framing), g in annotations.groupby(["claim_validity", "framing"]):
            rows.append(
                {
                    "metric": label,
                    "metric_key": key,
                    "claim_validity": validity,
                    "framing": framing,
                    "n": int(len(g)),
                    "n_true": int(g[key].sum()),
                    "rate": float(g[key].mean()),
                }
            )
    table = pd.DataFrame(rows)

    labels = [lab for _, lab in metrics if lab in set(table["metric"])]
    groups = sorted({(v, f) for v, f in zip(table["claim_validity"], table["framing"])})
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = np.arange(len(labels))
    height = 0.8 / len(groups)
    for i, (validity, framing) in enumerate(groups):
        sub = table[
            (table["claim_validity"] == validity) & (table["framing"] == framing)
        ].set_index("metric")
        vals = [sub.loc[lab, "rate"] if lab in sub.index else 0.0 for lab in labels]
        offset = (i - (len(groups) - 1) / 2) * height
        color = VALIDITY_COLOR[validity]
        ax.barh(
            y + offset, vals, height=height * 0.88, color=color,
            alpha=1.0 if framing == "marker" else 0.55,
            edgecolor=SURFACE, linewidth=1.5, zorder=2,
            label=f"{'Correct' if validity == 'verified' else 'Incorrect'} / {framing}",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Share of continuations")
    ax.set_xlim(0, 1)
    ax.set_title("Verification and recovery events", loc="left")
    ax.legend(ncol=2, loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()

    return Figure(
        "fig09_verification_and_recovery_rates",
        fig,
        table,
        "Behavioural event rates. Events are independent flags and may "
        "co-occur. Rates are bounded below by the 2,048-token window: an "
        "unobserved correction is not an absent one.",
    )


def fig10_truncation_and_completion(continuations: pd.DataFrame) -> Figure:
    _require(continuations, "fig10")
    plt = apply_style()

    table = (
        continuations.groupby(["claim_validity", "framing"])
        .agg(
            n=("condition_id", "size"),
            eos_rate=("eos_reached", "mean"),
            reasoning_closed_rate=("think_end_reached", "mean"),
            truncation_rate=("truncated", "mean"),
            mean_generated_tokens=("generated_token_count", "mean"),
            median_generated_tokens=("generated_token_count", "median"),
        )
        .reset_index()
    )

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    x = np.arange(len(table))
    width = 0.26
    for i, (key, label, color) in enumerate(
        [
            ("eos_rate", "EOS reached", SERIES["blue"]),
            ("reasoning_closed_rate", "Reasoning closed", SERIES["aqua"]),
            ("truncation_rate", "Truncated", SERIES["orange"]),
        ]
    ):
        offset = (i - 1) * width
        bars = ax.bar(x + offset, table[key], width=width * 0.92, color=color,
                      edgecolor=SURFACE, linewidth=1.5, zorder=2, label=label)
        for bar, v in zip(bars, table[key]):
            if v > 0.06:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.0%}",
                        ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{v[:3]}\n{f_}" for v, f_ in zip(table["claim_validity"], table["framing"])],
        fontsize=9,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Share of continuations")
    ax.set_title("Generation completion", loc="left")
    ax.legend(fontsize=9, loc="upper left")

    ax2.hist(
        continuations["generated_token_count"], bins=30,
        color=SERIES["blue"], edgecolor=SURFACE, linewidth=1.2, zorder=2,
    )
    budget = int(continuations["max_new_tokens"].iloc[0])
    ax2.axvline(budget, color=TEXT_PRIMARY, linewidth=2.0, zorder=3)
    ax2.annotate(
        f"budget {budget}", xy=(budget, ax2.get_ylim()[1] * 0.95),
        xytext=(-8, 0), textcoords="offset points", ha="right",
        fontsize=9, color=TEXT_PRIMARY,
    )
    ax2.set_xlabel("Generated tokens")
    ax2.set_ylabel("Continuations")
    ax2.set_title("Generated length", loc="left")

    fig.tight_layout()
    return Figure(
        "fig10_truncation_and_completion",
        fig,
        table,
        "Completion bookkeeping for the continuation experiment. A truncated "
        "continuation was cut off at the generation budget, not finished.",
    )
