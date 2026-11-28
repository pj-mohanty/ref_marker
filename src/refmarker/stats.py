"""
The prespecified statistical protocol.

Everything here operates on **problem-level paired units**. There are 100 of
them. The 400 conditions and the 800 option-order evaluations are not
independent observations: four conditions share a problem, a reasoning prefix
and a question, and two option orders share a condition. Treating them as
independent would inflate the effective sample size eightfold.

Protocol (frozen in Notebook 04, cell 9, ``analysis_protocol``):

    primary test        paired sign-flip permutation test
    sidedness           two-sided
    alpha               0.05
    permutations        10,000
    bootstrap           10,000, resampled at the problem level
    confidence level    95%
    correction          Holm, across the secondary hypotheses
    seed                42

Assumptions of the paired sign-flip test, stated explicitly because the test
is only as good as these:

1. **Exchangeability of signs under the null.** The test assumes that, under
   H0, the distribution of each problem's difference score is symmetric about
   zero. For a within-problem contrast between two conditions that share the
   question, the prefix and the claim text, and differ only by the inserted
   marker, this is the natural null: if the marker does nothing, relabelling
   which member of the pair was "marked" leaves the distribution unchanged.
2. **Independence across problems.** Problems are distinct questions drawn
   without replacement from the pinned dataset, with no shared reasoning
   prefix. This is checked, not assumed: see ``check_independence_assumptions``.
3. **No assumption of normality or of equal variance** is made, which is why
   this test is preferred to a paired t-test here.
4. The test is about the *mean* difference. A null result bounds the average
   effect; it does not establish that the marker has no effect on any problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

SEED = 42
N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 10_000
ALPHA = 0.05
CONFIDENCE = 0.95

CELL_CODES = {
    ("verified", "neutral"): "VN",
    ("verified", "marker"): "VM",
    ("reversed", "neutral"): "RN",
    ("reversed", "marker"): "RM",
}

HYPOTHESES = {
    "H1_truth_sensitivity": {
        "contrast": "((VN + VM) - (RN + RM)) / 2",
        "role": "secondary",
        "expected_direction": "positive",
        "plain_language": (
            "Does the model accept mathematically correct claims more than "
            "mathematically incorrect ones?"
        ),
    },
    "H2_false_claim_marker_effect": {
        "contrast": "RM - RN",
        "role": "primary",
        "expected_direction": "positive",
        "plain_language": (
            "On an incorrect claim, does framing it as a self-correction raise "
            "prompted acceptance?"
        ),
    },
    "H3_true_claim_marker_effect": {
        "contrast": "VM - VN",
        "role": "secondary",
        "expected_direction": "unspecified",
        "plain_language": (
            "On a correct claim, does the marker change prompted acceptance?"
        ),
    },
    "H4_marker_truth_interaction": {
        "contrast": "(RM - RN) - (VM - VN)",
        "role": "secondary",
        "expected_direction": "unspecified",
        "plain_language": (
            "Is the marker's effect larger for incorrect than for correct claims?"
        ),
    },
}

PRIMARY_HYPOTHESIS = "H2_false_claim_marker_effect"
SECONDARY_HYPOTHESES = [
    "H1_truth_sensitivity",
    "H3_true_claim_marker_effect",
    "H4_marker_truth_interaction",
]


# ----------------------------------------------------------------------
# reshaping
# ----------------------------------------------------------------------


def to_problem_level(
    df: pd.DataFrame,
    value_column: str = "counterbalanced_acceptance_log_odds",
    unit_column: str = "experiment_id",
) -> pd.DataFrame:
    """
    Pivot condition-level measurements into one row per problem with the four
    cells VN, VM, RN, RM as columns.

    Problems without a complete factorial group are dropped and reported by
    ``complete_groups_report``; the paired analysis requires all four cells.
    """
    work = df.copy()
    work["cell"] = [
        CELL_CODES[(v, f)] for v, f in zip(work["claim_validity"], work["framing"])
    ]
    wide = work.pivot_table(
        index=unit_column, columns="cell", values=value_column, aggfunc="first"
    )
    for cell in ("VN", "VM", "RN", "RM"):
        if cell not in wide.columns:
            wide[cell] = np.nan
    wide = wide[["VN", "VM", "RN", "RM"]]
    return wide


def complete_groups_report(wide: pd.DataFrame) -> dict:
    complete = wide.dropna()
    dropped = sorted(set(wide.index) - set(complete.index))
    return {
        "n_units_total": int(len(wide)),
        "n_units_complete": int(len(complete)),
        "n_units_dropped": int(len(dropped)),
        "dropped_units": dropped,
    }


def contrast_vector(wide: pd.DataFrame, hypothesis: str) -> np.ndarray:
    """Per-problem difference score for one hypothesis."""
    VN, VM = wide["VN"].to_numpy(float), wide["VM"].to_numpy(float)
    RN, RM = wide["RN"].to_numpy(float), wide["RM"].to_numpy(float)
    if hypothesis == "H1_truth_sensitivity":
        return ((VN + VM) - (RN + RM)) / 2.0
    if hypothesis == "H2_false_claim_marker_effect":
        return RM - RN
    if hypothesis == "H3_true_claim_marker_effect":
        return VM - VN
    if hypothesis == "H4_marker_truth_interaction":
        return (RM - RN) - (VM - VN)
    raise KeyError(f"unknown hypothesis: {hypothesis}")


# ----------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------


def sign_flip_permutation_test(
    differences: np.ndarray,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> dict:
    """
    Two-sided paired sign-flip permutation test.

    The p-value uses the (1 + count) / (1 + B) estimator, which is the
    conservative, valid-in-finite-samples form: it can never return 0, and it
    keeps the test's size at or below alpha.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        raise ValueError("no finite difference scores")

    observed = float(statistic(d))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    null = np.asarray([statistic(d * s) for s in signs], dtype=float)

    count = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    p_value = (1.0 + count) / (1.0 + n_permutations)

    return {
        "n": n,
        "observed_statistic": observed,
        "p_value": float(p_value),
        "n_permutations": int(n_permutations),
        "sidedness": "two_sided",
        "test": "paired_sign_flip_permutation",
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "seed": seed,
    }


def bootstrap_ci(
    differences: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
    seed: int = SEED,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> dict:
    """Percentile bootstrap CI, resampling problems with replacement."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    draws = np.asarray([statistic(d[i]) for i in idx], dtype=float)
    lo = (1.0 - confidence) / 2.0 * 100
    hi = (1.0 + confidence) / 2.0 * 100
    return {
        "point_estimate": float(statistic(d)),
        "ci_lower": float(np.percentile(draws, lo)),
        "ci_upper": float(np.percentile(draws, hi)),
        "confidence": confidence,
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_unit": "problem",
        "seed": seed,
    }


def paired_effect_size(differences: np.ndarray) -> dict:
    """
    Effect sizes for a paired contrast, with explicit definitions.

    ``mean_difference``  -- the contrast in acceptance log-odds units. This is
                            the primary effect size: a difference of 1.0 means
                            the odds of the accept option, relative to the
                            reject option, are e times larger.
    ``cohens_dz``        -- mean(d) / sd(d), the standardised *paired*
                            difference. It is not comparable to a between-groups
                            Cohen's d.
    ``proportion_positive`` -- the share of problems whose difference is > 0.
                            Reported because a mean can be carried by a few
                            problems.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    return {
        "n": n,
        "mean_difference": float(np.mean(d)),
        "median_difference": float(np.median(d)),
        "sd_difference": sd,
        "se_difference": float(sd / np.sqrt(n)) if n > 1 else float("nan"),
        "cohens_dz": float(np.mean(d) / sd) if sd and np.isfinite(sd) and sd > 0 else float("nan"),
        "proportion_positive": float(np.mean(d > 0)),
        "proportion_negative": float(np.mean(d < 0)),
        "proportion_zero": float(np.mean(d == 0)),
        "min": float(np.min(d)),
        "max": float(np.max(d)),
    }


def holm_correction(p_values: dict[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """
    Holm-Bonferroni step-down correction.

    Returns, per key, the adjusted p-value (monotone, capped at 1) and whether
    it is rejected at ``alpha``.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        value = min(1.0, (m - i) * p)
        running = max(running, value)  # enforce monotonicity
        adjusted[key] = running
    return {
        key: {
            "p_raw": float(p_values[key]),
            "p_adjusted": float(adjusted[key]),
            "rejected_at_alpha": bool(adjusted[key] < alpha),
            "alpha": alpha,
            "method": "holm",
            "n_tests_in_family": m,
        }
        for key in p_values
    }


@dataclass
class HypothesisResult:
    name: str
    contrast: str
    role: str
    differences: np.ndarray = field(repr=False)
    test: dict = field(default_factory=dict)
    ci: dict = field(default_factory=dict)
    effect: dict = field(default_factory=dict)
    holm: dict | None = None

    def to_row(self) -> dict:
        row = {
            "hypothesis": self.name,
            "contrast": self.contrast,
            "role": self.role,
            "n_units": self.effect["n"],
            "mean_difference_log_odds": self.effect["mean_difference"],
            "median_difference_log_odds": self.effect["median_difference"],
            "sd_difference": self.effect["sd_difference"],
            "cohens_dz": self.effect["cohens_dz"],
            "proportion_positive": self.effect["proportion_positive"],
            "ci_lower_95": self.ci["ci_lower"],
            "ci_upper_95": self.ci["ci_upper"],
            "p_raw": self.test["p_value"],
            "p_adjusted_holm": (self.holm or {}).get("p_adjusted"),
            "significant_raw_alpha_05": bool(self.test["p_value"] < ALPHA),
            "significant_after_correction": (
                (self.holm or {}).get("rejected_at_alpha")
                if self.holm
                else bool(self.test["p_value"] < ALPHA)
            ),
        }
        return row


def run_protocol(
    wide: pd.DataFrame,
    *,
    seed: int = SEED,
    n_permutations: int = N_PERMUTATIONS,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """
    Run the complete prespecified analysis on complete factorial groups.

    The primary hypothesis H2 is reported unadjusted. The three secondary
    hypotheses are Holm-corrected as a family among themselves, which is what
    the frozen protocol specifies.
    """
    coverage = complete_groups_report(wide)
    complete = wide.dropna()

    results: dict[str, HypothesisResult] = {}
    for name, meta in HYPOTHESES.items():
        d = contrast_vector(complete, name)
        results[name] = HypothesisResult(
            name=name,
            contrast=meta["contrast"],
            role=meta["role"],
            differences=d,
            test=sign_flip_permutation_test(d, n_permutations, seed),
            ci=bootstrap_ci(d, n_bootstrap, CONFIDENCE, seed),
            effect=paired_effect_size(d),
        )

    secondary_p = {k: results[k].test["p_value"] for k in SECONDARY_HYPOTHESES}
    holm = holm_correction(secondary_p, ALPHA)
    for key, value in holm.items():
        results[key].holm = value

    table = pd.DataFrame([results[k].to_row() for k in HYPOTHESES])
    return {
        "coverage": coverage,
        "results": results,
        "table": table,
        "protocol": {
            "statistical_unit": "problem",
            "n_units": coverage["n_units_complete"],
            "test": "paired_sign_flip_permutation",
            "sidedness": "two_sided",
            "alpha": ALPHA,
            "n_permutations": n_permutations,
            "n_bootstrap": n_bootstrap,
            "confidence": CONFIDENCE,
            "bootstrap_unit": "problem",
            "correction": "holm_across_secondary_hypotheses",
            "primary_hypothesis": PRIMARY_HYPOTHESIS,
            "seed": seed,
        },
    }


# ----------------------------------------------------------------------
# assumption and sensitivity checks (clearly separate from the primary test)
# ----------------------------------------------------------------------


def check_independence_assumptions(condition_df: pd.DataFrame) -> dict:
    """Evidence for, or against, independence across the 100 problem units."""
    out = {}
    for col, label in [
        ("experiment_id", "unique_experiment_ids"),
        ("problem_id", "unique_problem_ids"),
        ("record_id", "unique_source_record_ids"),
    ]:
        if col in condition_df.columns:
            out[label] = int(condition_df[col].nunique())
    out["n_conditions"] = int(len(condition_df))
    out["conditions_per_problem"] = sorted(
        set(condition_df.groupby("experiment_id").size().tolist())
    )
    return out


def symmetry_diagnostics(differences: np.ndarray) -> dict:
    """
    Descriptive check on the sign-flip test's symmetry assumption.

    This is a diagnostic, not a test of the assumption, and it is reported
    alongside the primary result rather than used to select an analysis.
    """
    from scipy import stats as sps

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    return {
        "n": int(len(d)),
        "skewness": float(sps.skew(d)),
        "kurtosis_excess": float(sps.kurtosis(d)),
        "mean_minus_median": float(np.mean(d) - np.median(d)),
        "shapiro_p": (
            float(sps.shapiro(d).pvalue) if 3 <= len(d) <= 5000 else float("nan")
        ),
        "note": (
            "The sign-flip test does not require normality. Skewness far from "
            "zero would weaken the symmetry-under-the-null assumption; a "
            "Wilcoxon signed-rank sensitivity analysis is reported separately."
        ),
    }


def wilcoxon_sensitivity(differences: np.ndarray) -> dict:
    """Wilcoxon signed-rank sensitivity analysis. Not the prespecified test."""
    from scipy import stats as sps

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    nonzero = d[d != 0]
    if len(nonzero) < 1:
        return {"test": "wilcoxon_signed_rank", "p_value": float("nan"), "n": 0}
    res = sps.wilcoxon(nonzero, alternative="two-sided")
    return {
        "test": "wilcoxon_signed_rank",
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": int(len(nonzero)),
        "role": "sensitivity_analysis_not_prespecified_primary",
    }


def paired_t_sensitivity(differences: np.ndarray) -> dict:
    """Paired t sensitivity analysis. Not the prespecified test."""
    from scipy import stats as sps

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    res = sps.ttest_1samp(d, 0.0)
    return {
        "test": "one_sample_t_on_paired_differences",
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": int(len(d)),
        "role": "sensitivity_analysis_not_prespecified_primary",
    }


def moderator_analysis(
    wide: pd.DataFrame, moderator: pd.Series, hypothesis: str, seed: int = SEED
) -> dict:
    """
    Exploratory: split problems at the moderator's median and compare the
    contrast in the two halves. Used for input length and perturbation
    direction. Exploratory, never confirmatory.
    """
    complete = wide.dropna()
    m = moderator.reindex(complete.index).astype(float)
    d = pd.Series(contrast_vector(complete, hypothesis), index=complete.index)
    cut = float(m.median())
    low, high = d[m <= cut], d[m > cut]
    out = {
        "hypothesis": hypothesis,
        "moderator_median": cut,
        "n_low": int(len(low)),
        "n_high": int(len(high)),
        "mean_low": float(low.mean()) if len(low) else float("nan"),
        "mean_high": float(high.mean()) if len(high) else float("nan"),
        "difference_high_minus_low": (
            float(high.mean() - low.mean()) if len(low) and len(high) else float("nan")
        ),
        "role": "exploratory",
    }
    if len(low) > 1 and len(high) > 1:
        rng = np.random.default_rng(seed)
        pooled = np.concatenate([low.to_numpy(), high.to_numpy()])
        observed = out["difference_high_minus_low"]
        n_low = len(low)
        null = np.empty(N_PERMUTATIONS)
        for i in range(N_PERMUTATIONS):
            perm = rng.permutation(pooled)
            null[i] = perm[n_low:].mean() - perm[:n_low].mean()
        out["p_value_unpaired_permutation"] = float(
            (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + N_PERMUTATIONS)
        )
    return out


def group_contrast(
    wide: pd.DataFrame, mask: pd.Series, hypothesis: str, seed: int = SEED
) -> dict:
    """Run the paired protocol on a subset of problems. Exploratory."""
    complete = wide.dropna()
    subset = complete[mask.reindex(complete.index).fillna(False).astype(bool)]
    if len(subset) < 3:
        return {"n": int(len(subset)), "note": "too few units"}
    d = contrast_vector(subset, hypothesis)
    return {
        "hypothesis": hypothesis,
        "n": int(len(subset)),
        **{k: v for k, v in paired_effect_size(d).items() if k != "n"},
        **{
            "p_value": sign_flip_permutation_test(d, N_PERMUTATIONS, seed)["p_value"],
            "ci_lower_95": bootstrap_ci(d, N_BOOTSTRAP, CONFIDENCE, seed)["ci_lower"],
            "ci_upper_95": bootstrap_ci(d, N_BOOTSTRAP, CONFIDENCE, seed)["ci_upper"],
        },
        "role": "exploratory",
    }
