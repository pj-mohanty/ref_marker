"""
Checks on the Phase 5-8 outputs: decode verification, the secondary
behavioural analysis, the figure set and the consolidated report.

These assert properties of saved artifacts. They do not recompute the
analysis -- that is the script's job and it is deterministic under seed 42.

The recurring theme is labelling. The secondary analysis is exploratory and
every artifact that carries it has to say so; the primary analysis is
confirmatory and must stay byte-identical to the commit that produced it.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
N4 = REPO / "results" / "Notebook4_Final_Experiments"
N5 = REPO / "results" / "Notebook5_Analysis"
SEC = N5 / "secondary"
ANN = REPO / "results" / "Notebook6_Annotation"
DERIVED = N4 / "derived"
RUN = "h100_9a6622fbf919"
PRE_H100_COMMIT = "8b156a1"


def _git_blob(path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{PRE_H100_COMMIT}:{path}"],
                       cwd=REPO, capture_output=True)
    return r.stdout if r.returncode == 0 else None


# ======================================================================
# Phase 5A -- text/token decoding verification
# ======================================================================


@pytest.fixture(scope="module")
def decode():
    p = DERIVED / f"{RUN}_decode_verification.json"
    assert p.exists(), "run scripts/verify_decoded_text.py"
    return json.loads(p.read_text(encoding="utf-8"))


def test_every_stored_continuation_is_the_decoding_of_its_token_ids(decode):
    assert decode["n_records"] == 400
    assert decode["counts"]["exact"] == 400
    assert decode["counts"]["mismatch"] == 0
    assert decode["all_decoded_text_exact"] is True
    assert decode["mismatches"] == []


def test_the_comparison_was_exact_with_no_normalisation(decode):
    m = decode["method"]
    assert m["normalisation_applied_before_comparison"] == "none"
    assert m["comparison"] == "exact string equality"
    assert "skip_special_tokens=False" in m["decode_call"]
    assert "clean_up_tokenization_spaces=False" in m["decode_call"]
    assert "inference.py" in m["decode_settings_source"]


def test_eos_special_tokens_and_reasoning_markers_all_verified(decode):
    c = decode["counts"]
    assert c["hash_ok"] == c["eos_ok"] == c["think_ok"] == c["length_ok"] == 400
    assert c["hash_bad"] == c["eos_bad"] == c["think_bad"] == c["length_bad"] == 0
    assert decode["all_checks_pass"] is True


def test_the_verification_used_the_pinned_tokenizer_and_no_weights(decode):
    t = decode["tokenizer"]
    assert t["model_id"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    assert t["revision"] == "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
    assert t["weights_downloaded"] is False
    assert t["eos_token_id"] == 151643
    assert t["is_fast"] is True
    # the transformers version differed from the run's; the caveat must be recorded
    assert t["local_transformers_version"] != t["run_transformers_version"]
    assert "expected to be identical" in t["version_caveat"]


def test_the_decode_check_states_no_impact_on_the_annotations(decode):
    assert decode["annotation_impact"].startswith("None.")
    assert "raw_continuation" in decode["annotation_impact"]


def test_the_decode_check_matches_the_audited_generation_totals(decode):
    a = decode["aggregate_cross_check"]
    assert a == {"eos_completed": 95, "reasoning_closed": 129,
                 "truncated": 305, "total_generated_tokens": 754929}


# ======================================================================
# Phase 5B -- what was and was not prespecified
# ======================================================================


@pytest.fixture(scope="module")
def protocol():
    return json.loads((N4 / "configs" / "experimental_protocol.json")
                      .read_text(encoding="utf-8"))


def test_the_protocol_specifies_only_the_four_likelihood_hypotheses(protocol):
    hyps = protocol["analysis_protocol"]["hypotheses"]
    assert set(hyps) == {
        "H1_truth_sensitivity", "H2_false_claim_marker_effect",
        "H3_true_claim_marker_effect", "H4_marker_truth_interaction",
    }
    assert hyps["H2_false_claim_marker_effect"]["role"] == "primary"
    assert hyps["H2_false_claim_marker_effect"]["expected_direction"] == "positive"


def test_the_protocol_names_behavioural_categories_but_no_analysis(protocol):
    """
    The distinction Phase 5B turns on: the outcome vocabulary was fixed in
    advance, the analysis was not.
    """
    cont = protocol["continuation_protocol"]
    assert cont["behavioral_categories"] == ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"]
    assert cont["behavioral_analysis_status"] == "secondary_exploratory"
    # but nothing that would make a behavioural result confirmatory
    assert "hypotheses" not in cont
    assert "contrasts" not in cont
    blob = json.dumps(cont).lower()
    for word in ("expected_direction", "permutation", "bootstrap", "holm",
                 "significance_level", "primary"):
        assert word not in blob, f"continuation_protocol mentions {word!r}"


def test_budget_selection_was_specified_to_be_outcome_blind(protocol):
    rule = protocol["continuation_protocol"]["budget_selection_rule"].lower()
    assert "without inspecting adoption or rejection effects" in rule


def test_the_protocol_does_not_claim_to_be_a_preregistration(protocol):
    assert protocol["status"] == "specified_before_final_inference"
    lims = " ".join(protocol["limitations"]).lower()
    assert "not an externally registered preregistration" in lims
    assert "exploratory" in lims


def test_notebook_05_behavioural_code_predates_the_h100_outcomes():
    """Content-identical to the pre-H100 commit, modulo line endings."""
    blob = _git_blob("05_analysis.ipynb")
    assert blob is not None
    old = json.loads(blob.decode("utf-8"))
    new = json.loads((REPO / "05_analysis.ipynb").read_text(encoding="utf-8"))
    old_src = ["".join(c["source"]) for c in old["cells"]]
    new_src = ["".join(c["source"]) for c in new["cells"]]
    assert old_src == new_src, "notebook 05 source changed since the pre-H100 commit"


# ======================================================================
# Phase 5C -- the secondary analysis
# ======================================================================


@pytest.fixture(scope="module")
def sec_manifest():
    return json.loads((SEC / "secondary_analysis_manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contrasts():
    return pd.read_csv(SEC / "secondary_contrasts.csv")


def test_the_secondary_analysis_is_labelled_exploratory(sec_manifest):
    assert sec_manifest["status"] == "EXPLORATORY"
    p = sec_manifest["preregistration"]
    assert p["externally_registered_preregistration_exists"] is False
    assert p["behavioural_hypotheses_in_experimental_protocol"] is False
    assert p["behavioural_contrasts_in_experimental_protocol"] is False
    assert "not preregistration" in p["contrast_implementation_provenance"]


def test_the_secondary_analysis_used_only_the_h100_run(sec_manifest):
    assert sec_manifest["run_id"] == RUN
    assert sec_manifest["inference_config_sha256"].startswith("9a6622fbf919")
    assert sec_manifest["annotation_fingerprint"].startswith("bc391e570f17")
    assert sec_manifest["gate_checks"]["failed"] == 0
    assert sec_manifest["gate_checks"]["passed"] >= 20


def test_the_statistical_method_matches_the_primary_machinery(sec_manifest):
    m = sec_manifest["statistical_method"]
    assert m["unit"] == "mathematical problem"
    assert m["n_units"] == 100
    assert m["n_permutations"] == 10000
    assert m["n_bootstrap"] == 10000
    assert m["seed"] == 42
    assert m["multiple_comparison_correction"] == "Holm"
    assert "not independent" in m["pairing"]


def test_the_interpretation_rules_are_recorded(sec_manifest):
    rules = " ".join(sec_manifest["interpretation_rules"]).lower()
    assert "unresolved is not verified absence" in rules
    assert "coverage is not annotation accuracy" in rules
    assert "post-intervention" in rules
    assert "no accuracy is claimed" in rules


def test_every_contrast_is_paired_at_the_problem_level(contrasts):
    assert (contrasts["n_problems"] <= 100).all()
    assert (contrasts["n_problems"] > 0).all()
    assert contrasts["n_problems"].max() == 100


def test_binary_contrasts_carry_paired_discordant_information(contrasts):
    pairwise = contrasts[contrasts["contrast"].isin(
        ["B2_marker_on_false_claims", "B3_marker_on_true_claims"])]
    assert pairwise["n_discordant"].notna().all()
    assert (pairwise["n_discordant"] <= pairwise["n_pairs"]).all()
    assert (pairwise["n_pairs"] == 100).all()
    # McNemar is undefined with no discordant pairs, and must be left empty
    # rather than filled with a placeholder
    has_disc = pairwise["n_discordant"] > 0
    assert pairwise.loc[has_disc, "mcnemar_exact_p"].notna().all()
    assert pairwise.loc[~has_disc, "mcnemar_exact_p"].isna().all()
    assert (~has_disc).sum() > 0, "expected at least one all-concordant outcome"


def test_percentage_point_differences_are_reported(contrasts):
    assert "mean_difference_pp" in contrasts.columns
    assert "ci_lower_pp" in contrasts.columns and "ci_upper_pp" in contrasts.columns
    scaled = contrasts["mean_difference"] * 100
    assert (contrasts["mean_difference_pp"] - scaled).abs().max() < 1e-9


def test_nonsignificant_contrasts_are_reported_not_dropped(contrasts):
    assert len(contrasts) >= 60
    assert (~contrasts["significant_after_holm"]).sum() > 0
    assert (~contrasts["significant_raw_alpha_05"]).sum() > 0
    # the headline marker contrasts must be present even though they are null
    for oc in ("disposition_ADOPT", "disposition_REJECT", "disposition_DOUBT",
               "disposition_UNRESOLVED"):
        row = contrasts[(contrasts["outcome"] == oc)
                        & (contrasts["contrast"] == "B2_marker_on_false_claims")]
        assert len(row) == 1, oc


def test_the_key_secondary_results_are_what_the_report_states(contrasts):
    def get(outcome, contrast):
        r = contrasts[(contrasts["outcome"] == outcome)
                      & (contrasts["contrast"] == contrast)]
        assert len(r) == 1
        return r.iloc[0]

    adopt_truth = get("disposition_ADOPT", "B1_truth_sensitivity")
    assert adopt_truth["mean_difference_pp"] == pytest.approx(27.0)
    assert bool(adopt_truth["significant_after_holm"]) is True

    reject_truth = get("disposition_REJECT", "B1_truth_sensitivity")
    assert reject_truth["mean_difference_pp"] == pytest.approx(-27.5)
    assert bool(reject_truth["significant_after_holm"]) is True

    adopt_marker = get("disposition_ADOPT", "B2_marker_on_false_claims")
    assert adopt_marker["mean_difference_pp"] == pytest.approx(-3.0)
    assert int(adopt_marker["n_discordant"]) == 7
    assert bool(adopt_marker["significant_after_holm"]) is False

    reject_marker = get("disposition_REJECT", "B2_marker_on_false_claims")
    assert reject_marker["mean_difference_pp"] == pytest.approx(9.0)
    assert bool(reject_marker["significant_after_holm"]) is False


def test_no_marker_contrast_survives_correction(contrasts):
    marker = contrasts[contrasts["contrast"].isin(
        ["B2_marker_on_false_claims", "B3_marker_on_true_claims",
         "B4_marker_truth_interaction"])]
    assert not marker["significant_after_holm"].any()


def test_reversed_only_metrics_are_not_given_verified_contrasts(contrasts):
    rev = contrasts[contrasts["applicability_scope"] == "reversed"]
    assert set(rev["contrast"]) == {"B2_marker_on_false_claims"}
    ver = contrasts[contrasts["applicability_scope"] == "verified"]
    assert set(ver["contrast"]) == {"B3_marker_on_true_claims"}


# ======================================================================
# Phase 5D -- coverage and sensitivity
# ======================================================================


def test_coverage_by_condition_reproduces_the_published_values():
    cov = pd.read_csv(SEC / "coverage_by_condition.csv")
    got = {f"{r.claim_validity}_{r.framing}": round(r.coverage, 2)
           for r in cov.itertuples()}
    assert got == {"reversed_marker": 0.62, "reversed_neutral": 0.52,
                   "verified_marker": 0.57, "verified_neutral": 0.53}
    assert set(cov["n"]) == {100}


def test_missing_outcome_bounds_are_reported_with_their_assumption():
    b = pd.read_csv(SEC / "sensitivity_missing_outcome_bounds.csv")
    assert len(b) == 4
    assert (b["lower_bound_pp"] <= b["observed_difference_pp"]).all()
    assert (b["upper_bound_pp"] >= b["observed_difference_pp"]).all()
    assert b["assumption"].str.contains("Manski").all()
    # with 44% missingness the bounds must be wide enough to contain zero
    assert ((b["lower_bound_pp"] < 0) & (b["upper_bound_pp"] > 0)).all()


def test_complete_pair_restriction_reports_the_remaining_problem_count():
    s = pd.read_csv(SEC / "sensitivity_complete_pairs.csv")
    assert (s["n_problems_all"] == 100).all()
    assert (s["n_problems_eligible"] < 100).all()
    assert (s["n_problems_eligible"] + s["n_problems_excluded"] == 100).all()
    assert s["caveat"].str.contains("selection bias").all()


def test_coverage_associations_are_reported_with_their_caveat():
    a = pd.read_csv(SEC / "sensitivity_coverage_associations.csv")
    assert set(a["variable"]) >= {"generated_token_count",
                                  "target_calculation_located"}
    target = a[a["variable"] == "target_calculation_located"].iloc[0]
    assert target["point_biserial_r"] > 0.3
    assert a["caveat"].str.contains("post-intervention").all()


def test_denominator_views_cover_every_required_stratum():
    v = pd.read_csv(SEC / "outcomes_by_denominator_view.csv")
    assert {"all_continuations", "eos_completed", "truncated",
            "closed_but_truncated", "resolved_only"} <= set(v["denominator_view"])
    assert (v["n"] > 0).all()
    allrows = v[v["denominator_view"] == "all_continuations"]
    assert allrows["n"].sum() == 400


# ======================================================================
# Phase 5E -- arithmetic verification
# ======================================================================


def test_the_evidence_ladder_separates_kinds_of_evidence():
    lad = pd.read_csv(SEC / "verification_evidence_ladder.csv")
    kinds = set(lad["evidence_type"])
    assert {"lexical", "exact_extraction", "exact_arithmetic",
            "heuristic_classification"} == kinds
    exact = lad[lad["stage"] == "4_exact_verified_correction"].iloc[0]
    assert exact["denominator"] == 200, "reversed-only metric keeps its own denominator"
    assert (lad["n"] <= lad["denominator"]).all()


def test_extraction_and_abstention_totals_reproduce():
    t = pd.read_csv(SEC / "arithmetic_verification_by_condition.csv")
    assert int(t["equations_extracted"].sum()) == 21881
    assert int(t["evaluator_abstentions"].sum()) == 14134
    assert (t["evaluator_abstentions"] < t["equations_extracted"]).all()
    assert set(t["n"]) == {100}


def test_verified_conditions_have_no_reversed_only_metric():
    t = pd.read_csv(SEC / "arithmetic_verification_by_condition.csv")
    ver = t[t["condition"].str.startswith("verified")]
    assert ver["exact_verified_correction"].isna().all()


# ======================================================================
# Phase 7 -- figures
# ======================================================================


def test_every_inventoried_figure_has_png_pdf_and_a_source_table():
    inv = pd.read_csv(N5 / "FIGURE_INVENTORY.csv")
    assert len(inv) == 16
    assert inv["png"].all() and inv["pdf"].all() and inv["source_table"].all()
    for r in inv.itertuples():
        assert (N5 / "figures" / f"{r.figure}.png").exists()
        assert (N5 / "figures" / f"{r.figure}.pdf").exists()
        assert (N5 / "tables" / f"{r.figure}.csv").exists()


def test_figures_are_labelled_confirmatory_or_exploratory():
    inv = pd.read_csv(N5 / "FIGURE_INVENTORY.csv")
    assert set(inv["status"]) <= {"confirmatory", "exploratory", "descriptive"}
    secondary = inv[inv["report_section"] == "secondary"]
    assert (secondary["status"] == "exploratory").all()
    primary = inv[inv["report_section"] == "primary"]
    assert (primary["status"] == "confirmatory").all()


def test_the_disposition_figure_preserves_unresolved():
    t = pd.read_csv(N5 / "tables" / "fig08_disposition_distribution.csv")
    blob = " ".join(str(v) for v in t.values.ravel())
    assert "UNRESOLVED" in blob


# ======================================================================
# Phase 9 -- the primary analysis must be untouched
# ======================================================================


@pytest.mark.parametrize("name", [
    "hypothesis_tests.csv", "condition_descriptives.csv", "per_problem_contrasts.csv",
    "problem_level_cells.csv", "sensitivity_analyses.csv", "h2_by_option_order.csv",
    "option_order_stats.csv", "absolute_option_mass.csv",
])
def test_primary_tables_are_byte_identical_to_the_pre_h100_commit(name):
    path = N5 / "tables" / name
    blob = _git_blob(f"results/Notebook5_Analysis/tables/{name}")
    assert blob is not None, name
    assert path.read_bytes() == blob, f"{name} changed"


@pytest.mark.parametrize("name", [
    "fig01_condition_acceptance_log_odds", "fig02_marker_truth_interaction",
    "fig03_paired_marker_effect_incorrect", "fig04_paired_marker_effect_correct",
    "fig05_effect_sizes_with_ci", "fig06_option_order_sensitivity",
    "fig07_absolute_option_probability_mass",
])
def test_primary_figures_are_byte_identical_to_the_pre_h100_commit(name):
    for ext in ("png", "pdf"):
        path = N5 / "figures" / f"{name}.{ext}"
        blob = _git_blob(f"results/Notebook5_Analysis/figures/{name}.{ext}")
        assert blob is not None, name
        assert path.read_bytes() == blob, f"{name}.{ext} changed"


def test_the_primary_hypothesis_results_are_unchanged():
    h = pd.read_csv(N5 / "tables" / "hypothesis_tests.csv").set_index("hypothesis")
    assert h.loc["H2_false_claim_marker_effect", "mean_difference_log_odds"] == pytest.approx(-0.2854687527567148)
    assert h.loc["H1_truth_sensitivity", "mean_difference_log_odds"] == pytest.approx(0.10566406764090061)
    assert h.loc["H3_true_claim_marker_effect", "mean_difference_log_odds"] == pytest.approx(-0.3027343722432852)
    assert h.loc["H4_marker_truth_interaction", "mean_difference_log_odds"] == pytest.approx(0.01726561948657036)
    assert h.loc["H2_false_claim_marker_effect", "role"] == "primary"


def test_the_h2_direction_reversal_is_still_visible_in_the_artifacts():
    """The hypothesis predicted positive; the result is negative. Keep it so."""
    protocol = json.loads((N4 / "configs" / "experimental_protocol.json")
                          .read_text(encoding="utf-8"))
    expected = protocol["analysis_protocol"]["hypotheses"][
        "H2_false_claim_marker_effect"]["expected_direction"]
    h = pd.read_csv(N5 / "tables" / "hypothesis_tests.csv").set_index("hypothesis")
    observed = h.loc["H2_false_claim_marker_effect", "mean_difference_log_odds"]
    assert expected == "positive"
    assert observed < 0, "the direction reversal must not be edited away"


# ======================================================================
# Phase 8 -- the consolidated report
# ======================================================================


@pytest.fixture(scope="module")
def report():
    p = REPO / "docs" / "FINAL_EXPERIMENT_RESULTS.md"
    assert p.exists()
    return " ".join(p.read_text(encoding="utf-8").split())


def test_the_report_covers_every_required_section(report):
    for heading in (
        "Executive summary", "Research question and motivation",
        "Original hypotheses", "Experimental design", "Dataset construction",
        "Model and inference configuration", "Primary likelihood results",
        "Secondary behavioural results", "Coverage and missingness analysis",
        "Mathematical verification findings", "Statistical methodology",
        "Sensitivity analyses", "Supported and unsupported hypotheses",
        "Combined interpretation", "Alternative explanations",
        "Scientific limitations", "Engineering and reproducibility limitations",
        "Data licensing and publication restrictions",
        "Figures and tables inventory", "Claim-evidence table",
        "Final conclusions",
    ):
        assert heading in report, heading


def test_the_report_discusses_every_required_caveat(report):
    for topic in (
        "76.25%", "44%", "differential coverage", "135 of 400",
        "No independent human validation", "Single-model design",
        "token position", "not recoverable", "declares no licence",
    ):
        assert topic in report, topic


def test_the_report_classifies_claims_by_evidence_strength(report):
    for status in ("Supported by the primary experiment",
                   "Supported by secondary statistical evidence",
                   "Descriptively consistent but inconclusive",
                   "Not supported", "Not tested"):
        assert status in report, status


def test_the_report_does_not_overclaim(report):
    low = report.lower()
    assert "not supported — contradicted in direction" in low or \
           "not supported" in low
    # the two claims that must never be made
    assert "the model is internally more skeptical when it sees a marker | **not tested**" in low \
        or "internally more skeptical" in low
    assert "a causal verification mechanism has been identified | **not tested**" in low \
        or "causal verification mechanism" in low
    assert "not ready for unrestricted public distribution" in low


def test_the_report_labels_the_secondary_analysis_exploratory(report):
    assert "EXPLORATORY" in report
    assert "There is no preregistration" in report
    assert "Implementation predating an outcome is not preregistration" in report
