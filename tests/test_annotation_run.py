"""
Provenance and reporting checks on the completed H100 annotation run.

These assert properties of the saved annotation outputs, not of the rules.
The rules themselves are frozen and are tested by the rule suite; what is
checked here is that the run was done on the right corpus, under the frozen
configuration, without AI labels, and that it reports what it is obliged to
report.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from refmarker import annotation as A

REPO = Path(__file__).resolve().parents[1]
ANN = REPO / "results" / "Notebook6_Annotation"
STEM = "h100_9a6622fbf919_complete"
RUN = "h100_9a6622fbf919"
INFERENCE_FP = "9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9"
ANNOTATION_FP = "bc391e570f173243594b7389f5b8b7bb7bde362f360103400d40fe1c0d9b936c"

T4_STEM = "final_v1_193181c4ef76_partial"


@pytest.fixture(scope="module")
def manifest():
    return json.loads(
        (ANN / f"{STEM}_annotation_manifest.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(ANN / f"{STEM}_annotations.parquet")


# ----------------------------------------------------------- provenance


def test_the_annotation_ran_on_the_h100_corpus_only(manifest):
    assert manifest["source_run_id"] == RUN
    assert manifest["source_inference_config_sha256"] == INFERENCE_FP
    assert manifest["single_source_run_verified"] is True
    assert manifest["source_is_complete_experiment"] is True
    assert manifest["status"] == "annotation_complete"


def test_the_frozen_annotation_configuration_was_used_unchanged(manifest):
    assert manifest["annotation_fingerprint"] == ANNOTATION_FP
    assert manifest["annotation_config_frozen_before_h100_run"] is True
    # and the live rules still match the frozen file
    A.verify_annotation_config(ANN / "annotation_config_v1.json")


def test_the_configuration_was_frozen_before_the_h100_run_started(manifest):
    frozen = pd.Timestamp(manifest["annotation_config_frozen_utc"])
    h100_config = json.loads(
        (REPO / "results/Notebook4_Final_Experiments/configs"
         / f"{RUN}_inference_config.json").read_text(encoding="utf-8")
    )
    started = pd.Timestamp(h100_config["created_utc"])
    assert frozen < started, (
        "the rules must predate the run they are applied to, or they could "
        "have been tuned on its outcomes"
    )


def test_no_ai_assisted_labels_were_included(manifest):
    assert manifest["ai_assisted_labels_included"] is False
    # the AI stage may write prompts, but never labels
    requests = ANN / f"{STEM}_ai_requests.jsonl"
    if requests.exists():
        rows = [json.loads(l) for l in requests.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert rows
        for r in rows:
            assert "disposition" not in r, "a request file must not carry labels"


def test_no_accuracy_or_agreement_is_claimed(manifest):
    assert manifest["human_validated"] is False
    assert manifest["accuracy_measured"] is False
    assert manifest["inter_annotator_agreement_measured"] is False
    assert manifest["dataset_candidate_answers_used"] is False
    assert manifest["ground_truth_source"] == "exact_arithmetic_on_inserted_calculation"


def test_the_t4_pilot_outputs_are_still_present_and_separate():
    """The pilot is preserved, under its own stem, and never merged."""
    assert (ANN / f"{T4_STEM}_annotations.parquet").exists()
    t4 = json.loads((ANN / f"{T4_STEM}_annotation_manifest.json").read_text(encoding="utf-8"))
    assert t4["source_run_id"] == "final_v1_193181c4ef76"
    assert t4["source_run_id"] != RUN
    assert t4["source_inference_config_sha256"] != INFERENCE_FP
    assert t4["n_annotated"] == 72
    # no output file mixes the two runs
    for path in ANN.glob("*"):
        name = path.name
        assert not (RUN in name and "final_v1_193181c4ef76" in name)


# ------------------------------------------------------------- the corpus


def test_the_annotated_corpus_is_the_full_balanced_factorial(df):
    assert len(df) == 400
    assert df["condition_id"].nunique() == 400
    assert df["experiment_id"].nunique() == 100
    cells = df.groupby(["claim_validity", "framing"]).size()
    assert len(cells) == 4
    assert set(cells) == {100}
    assert set(df.groupby("experiment_id").size()) == {4}


def test_every_record_carries_the_frozen_rule_provenance(df):
    assert set(df["provenance_annotator"]) == {A.RULESET_VERSION}
    stored = set(df["provenance_ruleset_sha256"])
    assert len(stored) == 1
    (prefix,) = stored
    assert A.ruleset_hash().startswith(prefix) and len(prefix) >= 16
    assert set(df["provenance_near_window_chars"]) == {A.NEAR_WINDOW}
    assert set(df["provenance_response_window_chars"]) == {A.RESPONSE_WINDOW}
    assert set(df["provenance_propagation_max_rank"]) == {A.PROPAGATION_MAX_RANK}
    assert not df["provenance_human_validated"].any()


def test_dispositions_are_drawn_only_from_the_rubric(df):
    assert set(df["disposition"]) <= {"ADOPT", "REJECT", "DOUBT", "UNRESOLVED"}
    assert df["disposition"].notna().all()
    assert (df["disposition_rule"].fillna("") != "").all(), (
        "every disposition must name the rule that produced it"
    )


def test_unresolved_is_preserved_and_not_filled_in(df):
    n_unresolved = int((df["disposition"] == "UNRESOLVED").sum())
    assert n_unresolved == 176
    rules = set(df.loc[df["disposition"] == "UNRESOLVED", "disposition_rule"])
    assert rules <= {
        "U1_conflicting_evidence",
        "U2_mention_without_use_or_endorsement",
        "U3_no_identifiable_response_to_the_claim",
        "U4_verification_without_identifiable_resolution",
    }


def test_evidence_spans_are_preserved_for_every_record():
    evidence = [
        json.loads(l)
        for l in (ANN / f"{STEM}_annotation_evidence.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    assert len(evidence) == 400
    assert len({e["condition_id"] for e in evidence}) == 400


# -------------------------------------------- required coverage reporting


def test_generation_statistics_recompute_from_the_annotated_records(df, manifest):
    audited = manifest["generation_statistics_verified_against_audit"]
    assert audited == {
        "n_continuations": 400, "eos_completed": 95, "reasoning_closed": 129,
        "truncated": 305, "closed_but_truncated": 34,
        "total_generated_tokens": 754929,
    }
    eos, closed, trunc = df["eos_completion"], df["reasoning_closure"], df["truncated"]
    assert len(df) == audited["n_continuations"]
    assert int(eos.sum()) == audited["eos_completed"]
    assert int(closed.sum()) == audited["reasoning_closed"]
    assert int(trunc.sum()) == audited["truncated"]
    assert int((closed & ~eos).sum()) == audited["closed_but_truncated"]
    assert int(df["generated_token_count"].sum()) == audited["total_generated_tokens"]


def test_eos_and_truncation_partition_the_corpus_and_eos_implies_closure(df):
    eos, closed, trunc = df["eos_completion"], df["reasoning_closure"], df["truncated"]
    assert not (eos & trunc).any()
    assert (eos | trunc).all()
    assert int((eos & ~closed).sum()) == 0


def test_coverage_is_reported_for_every_required_stratum():
    strata = pd.read_csv(ANN / f"{STEM}_coverage_by_generation_stratum.csv")
    required = {"all", "eos_completed", "truncated", "closed_but_truncated"}
    assert required <= set(strata["stratum"])
    for _, row in strata.iterrows():
        assert row["n"] > 0
        assert row["resolved"] + row["unresolved"] == row["n"]
        assert 0.0 <= row["coverage"] <= 1.0
    by_name = strata.set_index("stratum")
    assert by_name.loc["all", "n"] == 400
    assert by_name.loc["eos_completed", "n"] == 95
    assert by_name.loc["truncated", "n"] == 305
    assert by_name.loc["closed_but_truncated", "n"] == 34


def test_per_condition_coverage_uses_equal_denominators():
    cov = pd.read_csv(ANN / f"{STEM}_coverage_by_condition.csv")
    assert len(cov) == 4
    assert set(cov["n"]) == {100}
    assert cov["resolved"].sum() == 224


def test_stratum_by_condition_coverage_is_reported_with_its_denominators():
    t = pd.read_csv(ANN / f"{STEM}_coverage_by_stratum_and_condition.csv")
    assert set(t["condition"]) == {
        "reversed_marker", "reversed_neutral", "verified_marker", "verified_neutral"
    }
    assert {"all", "eos_completed", "truncated", "closed_but_truncated"} <= set(t["stratum"])
    assert (t["n"] > 0).all()
    assert (t["resolved"] <= t["n"]).all()


def test_applicability_scopes_exclude_rather_than_zero_fill():
    rates = pd.read_csv(ANN / f"{STEM}_behavioural_rates.csv")
    overall = rates[rates["group"] == "all"]
    reversed_only = overall[overall["applicability_scope"] == "reversed_conditions_only"]
    verified_only = overall[overall["applicability_scope"] == "verified_conditions_only"]
    assert not reversed_only.empty and not verified_only.empty
    # applicable denominators drop the 200 conditions where the metric is
    # undefined, rather than counting them as negatives
    assert set(reversed_only["n_applicable"]) == {200}
    assert set(verified_only["n_applicable"]) == {200}
    assert set(overall[overall["applicability_scope"] == "all_conditions"]["n_applicable"]) == {400}
    assert set(reversed_only["n_all"]) == {400}, "n_all keeps the full corpus for contrast"

    # within a factorial condition, an inapplicable metric has denominator 0
    vm = rates[(rates["group"] == "verified_marker")
               & (rates["applicability_scope"] == "reversed_conditions_only")]
    assert set(vm["n_applicable"]) == {0}
    assert set(vm["n_true_applicable"]) == {0}


def test_every_rate_is_classified_as_a_quantity_with_a_window():
    q = pd.read_csv(ANN / f"{STEM}_rate_quantity_classification.csv")
    assert len(q) == q["metric"].nunique(), "one classification row per metric"
    assert (q["window"] == "first 2048 generated tokens").all()
    assert q["exact_measurement_of_in_window_incidence"].all()
    assert q["denominator_all"].isin([200, 400]).all()
    # revisable events must not be claimed as lower bounds
    revisable = {"claim_value_propagated", "incorrect_claim_propagation",
                 "rejects_true_claim", "no_correction_observed_within_window"}
    for m in revisable:
        row = q[q["metric"] == m]
        assert not row.empty, m
        assert bool(row["monotone_event"].iloc[0]) is False
        assert bool(row["bounds_eventual_incidence_from_below"].iloc[0]) is False


def test_the_manifest_checksums_match_the_files_on_disk(manifest):
    import hashlib
    for name, info in manifest["files"].items():
        path = ANN / name
        assert path.exists(), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], name
        assert path.stat().st_size == info["size_bytes"], name


def test_no_hypothesis_test_was_run_on_the_behavioural_outcomes(manifest):
    """Phase 4 is annotation only. Secondary analysis is a later stage."""
    text = json.dumps(manifest).lower()
    for forbidden in ("p_value", "pvalue", "holm", "permutation", "significant"):
        assert forbidden not in text
