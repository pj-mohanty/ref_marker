"""Tests for the prespecified statistical protocol."""

import numpy as np
import pandas as pd
import pytest

from refmarker import stats as S


def make_wide(n=100, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    base = rng.normal(1.0, 0.8, n)
    return pd.DataFrame(
        {
            "VN": base + rng.normal(0, 0.2, n),
            "VM": base + rng.normal(0, 0.2, n),
            "RN": base - 0.2 + rng.normal(0, 0.2, n),
            "RM": base - 0.2 + shift + rng.normal(0, 0.2, n),
        },
        index=[f"NLP_{i:03d}" for i in range(1, n + 1)],
    )


# ----------------------------------------------------------------------
# contrasts
# ----------------------------------------------------------------------


def test_contrast_formulas_match_the_protocol():
    wide = pd.DataFrame(
        {"VN": [1.0], "VM": [2.0], "RN": [4.0], "RM": [8.0]}, index=["NLP_001"]
    )
    assert S.contrast_vector(wide, "H1_truth_sensitivity")[0] == pytest.approx(
        ((1 + 2) - (4 + 8)) / 2
    )
    assert S.contrast_vector(wide, "H2_false_claim_marker_effect")[0] == pytest.approx(
        8 - 4
    )
    assert S.contrast_vector(wide, "H3_true_claim_marker_effect")[0] == pytest.approx(
        2 - 1
    )
    assert S.contrast_vector(wide, "H4_marker_truth_interaction")[0] == pytest.approx(
        (8 - 4) - (2 - 1)
    )


def test_unknown_hypothesis_raises():
    with pytest.raises(KeyError):
        S.contrast_vector(make_wide(5), "H9_nonsense")


# ----------------------------------------------------------------------
# permutation test
# ----------------------------------------------------------------------


def test_sign_flip_is_deterministic_under_the_seed():
    d = np.random.default_rng(1).normal(0.3, 1.0, 100)
    a = S.sign_flip_permutation_test(d, 2000, seed=42)
    b = S.sign_flip_permutation_test(d, 2000, seed=42)
    assert a["p_value"] == b["p_value"]


def test_sign_flip_p_value_is_never_zero_and_at_most_one():
    d = np.full(100, 10.0)  # maximally extreme
    r = S.sign_flip_permutation_test(d, 1000, seed=42)
    assert 0 < r["p_value"] <= 1
    assert r["p_value"] == pytest.approx(1 / 1001)


def test_sign_flip_detects_a_real_shift():
    d = np.random.default_rng(3).normal(0.8, 0.5, 100)
    assert S.sign_flip_permutation_test(d, 5000, seed=42)["p_value"] < 0.01


def test_sign_flip_does_not_reject_pure_noise():
    d = np.random.default_rng(7).normal(0.0, 1.0, 100)
    assert S.sign_flip_permutation_test(d, 5000, seed=42)["p_value"] > 0.05


def test_sign_flip_is_two_sided():
    d = np.random.default_rng(11).normal(-0.8, 0.5, 100)
    pos = S.sign_flip_permutation_test(d, 5000, seed=42)
    neg = S.sign_flip_permutation_test(-d, 5000, seed=42)
    assert pos["p_value"] == pytest.approx(neg["p_value"], abs=0.02)
    assert pos["sidedness"] == "two_sided"


def test_sign_flip_rejects_empty_input():
    with pytest.raises(ValueError):
        S.sign_flip_permutation_test(np.array([]))


# ----------------------------------------------------------------------
# bootstrap
# ----------------------------------------------------------------------


def test_bootstrap_ci_brackets_the_point_estimate():
    d = np.random.default_rng(5).normal(0.5, 1.0, 100)
    ci = S.bootstrap_ci(d, 2000, seed=42)
    assert ci["ci_lower"] < ci["point_estimate"] < ci["ci_upper"]
    assert ci["bootstrap_unit"] == "problem"


def test_bootstrap_ci_is_deterministic():
    d = np.random.default_rng(5).normal(0.5, 1.0, 50)
    assert S.bootstrap_ci(d, 1000, seed=42) == S.bootstrap_ci(d, 1000, seed=42)


def test_bootstrap_ci_excludes_zero_for_a_strong_effect():
    d = np.random.default_rng(9).normal(1.0, 0.3, 100)
    ci = S.bootstrap_ci(d, 4000, seed=42)
    assert ci["ci_lower"] > 0


# ----------------------------------------------------------------------
# Holm
# ----------------------------------------------------------------------


def test_holm_is_monotone_and_capped():
    out = S.holm_correction({"a": 0.001, "b": 0.02, "c": 0.9})
    assert out["a"]["p_adjusted"] == pytest.approx(0.003)
    assert out["b"]["p_adjusted"] == pytest.approx(0.04)
    assert out["c"]["p_adjusted"] == pytest.approx(0.9)
    assert out["a"]["p_adjusted"] <= out["b"]["p_adjusted"] <= out["c"]["p_adjusted"]


def test_holm_never_exceeds_one():
    out = S.holm_correction({"a": 0.6, "b": 0.7, "c": 0.8})
    assert all(v["p_adjusted"] <= 1.0 for v in out.values())


def test_holm_enforces_monotonicity_when_raw_order_would_break_it():
    out = S.holm_correction({"a": 0.04, "b": 0.045, "c": 0.05})
    adj = [out[k]["p_adjusted"] for k in ("a", "b", "c")]
    assert adj == sorted(adj)


# ----------------------------------------------------------------------
# protocol end to end
# ----------------------------------------------------------------------


def test_protocol_runs_and_reports_all_four_hypotheses():
    out = S.run_protocol(make_wide(100, seed=2, shift=0.5),
                         n_permutations=500, n_bootstrap=500)
    assert set(out["results"]) == set(S.HYPOTHESES)
    assert len(out["table"]) == 4
    assert out["protocol"]["n_units"] == 100
    assert out["protocol"]["statistical_unit"] == "problem"


def test_only_secondary_hypotheses_are_holm_adjusted():
    out = S.run_protocol(make_wide(60, seed=4), n_permutations=300, n_bootstrap=300)
    assert out["results"][S.PRIMARY_HYPOTHESIS].holm is None
    for key in S.SECONDARY_HYPOTHESES:
        assert out["results"][key].holm is not None
        assert out["results"][key].holm["method"] == "holm"
        assert out["results"][key].holm["n_tests_in_family"] == 3


def test_incomplete_factorial_groups_are_dropped_and_reported():
    wide = make_wide(20, seed=6)
    wide.loc["NLP_005", "RM"] = np.nan
    wide.loc["NLP_011", "VN"] = np.nan
    out = S.run_protocol(wide, n_permutations=200, n_bootstrap=200)
    assert out["coverage"]["n_units_total"] == 20
    assert out["coverage"]["n_units_complete"] == 18
    assert sorted(out["coverage"]["dropped_units"]) == ["NLP_005", "NLP_011"]
    assert out["protocol"]["n_units"] == 18


def test_statistical_unit_is_the_problem_not_the_condition():
    out = S.run_protocol(make_wide(100, seed=8), n_permutations=200, n_bootstrap=200)
    # 100 problems, not 400 conditions and not 800 evaluations
    assert out["results"]["H2_false_claim_marker_effect"].effect["n"] == 100


# ----------------------------------------------------------------------
# reshaping
# ----------------------------------------------------------------------


def test_to_problem_level_builds_the_four_cells():
    rows = []
    for i in range(1, 4):
        for validity in ("verified", "reversed"):
            for framing in ("neutral", "marker"):
                rows.append(
                    {
                        "experiment_id": f"NLP_{i:03d}",
                        "claim_validity": validity,
                        "framing": framing,
                        "counterbalanced_acceptance_log_odds": float(i),
                    }
                )
    wide = S.to_problem_level(pd.DataFrame(rows))
    assert list(wide.columns) == ["VN", "VM", "RN", "RM"]
    assert len(wide) == 3
    assert wide.notna().all().all()


# ----------------------------------------------------------------------
# sensitivity analyses are labelled as such
# ----------------------------------------------------------------------


def test_sensitivity_analyses_are_marked_not_prespecified():
    d = np.random.default_rng(13).normal(0.4, 1.0, 50)
    for fn in (S.wilcoxon_sensitivity, S.paired_t_sensitivity):
        out = fn(d)
        assert out["role"] == "sensitivity_analysis_not_prespecified_primary"


def test_moderator_analysis_is_exploratory():
    wide = make_wide(40, seed=15)
    moderator = pd.Series(
        np.random.default_rng(16).normal(1500, 400, 40), index=wide.index
    )
    out = S.moderator_analysis(wide, moderator, "H2_false_claim_marker_effect")
    assert out["role"] == "exploratory"
    assert out["n_low"] + out["n_high"] == 40
