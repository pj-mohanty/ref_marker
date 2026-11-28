"""
Integration tests against the real repository contents.

These are the checks that prove the frozen inputs and the completed primary
experiment are intact, and that an H100 batch plan built from them preserves
the experimental design. They run on CPU and need no model.
"""

import json

import numpy as np
import pandas as pd
import pytest

from refmarker import config as Cfg
from refmarker import integrity as I
from refmarker import prompts as P
from refmarker.paths import ProjectPaths


@pytest.fixture(scope="module")
def paths():
    return ProjectPaths()


@pytest.fixture(scope="module")
def frozen_prompts(paths):
    return P.load_continuation_prompts(paths)


# ----------------------------------------------------------------------
# frozen inputs
# ----------------------------------------------------------------------


def test_all_frozen_inputs_verify(paths):
    report = I.verify_frozen_inputs(paths)
    assert report.passed, report.render()


def test_primary_likelihood_results_are_unchanged(paths):
    manifest = I.read_json(paths.t4_likelihood_manifest)
    assert manifest["status"] == "likelihood_experiment_complete"
    assert manifest["n_likelihood_evaluations"] == 800
    for name, info in manifest["files"].items():
        path = paths.t4_run_dir / name
        assert path.exists(), name
        assert I.file_sha256(path) == info["sha256"], name


def test_primary_likelihood_measurements_recompute(paths):
    a = pd.read_parquet(paths.t4_likelihood_all)
    c = pd.read_parquet(paths.t4_likelihood_counterbalanced)

    assert len(a) == 800 and a["likelihood_id"].is_unique
    assert len(c) == 400 and c["condition_id"].is_unique
    assert a["experiment_id"].nunique() == 100
    assert (a.groupby("experiment_id").size() == 8).all()

    # acceptance_log_odds = log p(accept) - log p(reject)
    assert np.abs(
        a["acceptance_log_odds"] - (a["log_p_accept"] - a["log_p_reject"])
    ).max() < 1e-12
    # absolute probabilities are exp of the stored log probabilities
    assert np.abs(a["p_accept_absolute"] - np.exp(a["log_p_accept"])).max() < 1e-12
    # conditional acceptance is the two-option softmax
    assert np.abs(
        a["conditional_acceptance_probability"]
        - 1 / (1 + np.exp(-a["acceptance_log_odds"]))
    ).max() < 1e-6
    # the counterbalanced value is the mean of the two option orders
    piv = a.pivot_table(
        index="condition_id", columns="option_order", values="acceptance_log_odds"
    )
    merged = c.set_index("condition_id").join(piv.mean(axis=1).rename("recomputed"))
    assert np.abs(
        merged["counterbalanced_acceptance_log_odds"] - merged["recomputed"]
    ).max() < 1e-12
    assert (c["option_orders_completed"] == 2).all()


def test_label_token_ids_match_the_protocol(paths):
    a = pd.read_parquet(paths.t4_likelihood_all)
    accept_first = a[a["option_order"] == "accept_first"]
    reject_first = a[a["option_order"] == "reject_first"]
    assert set(accept_first["accept_token_id"]) == {362}
    assert set(accept_first["reject_token_id"]) == {425}
    assert set(reject_first["accept_token_id"]) == {425}
    assert set(reject_first["reject_token_id"]) == {362}


# ----------------------------------------------------------------------
# frozen prompts
# ----------------------------------------------------------------------


def test_frozen_prompts_pass_every_structural_check(frozen_prompts):
    report = P.verify_prompts(frozen_prompts)
    assert report.passed, report.render()


def test_reported_prompt_statistics_hold(frozen_prompts):
    counts = frozen_prompts["input_token_count"]
    assert len(frozen_prompts) == 400
    assert counts.max() == 2692
    assert round(float(counts.mean()), 1) == 1435.2


def test_no_prompt_is_truncated(frozen_prompts, paths):
    # Every prompt leaves room for the full 2,048-token generation budget
    # inside the model's context window.
    assert int(frozen_prompts["input_token_count"].max()) + 2048 < 131072


# ----------------------------------------------------------------------
# exploratory exclusion
# ----------------------------------------------------------------------


def test_exploratory_records_are_excluded_from_the_final_set(paths, frozen_prompts):
    manifest = I.read_json(paths.dataset_dir / "candidate_pool_manifest.json")
    excluded_records = set(manifest["excluded_exploratory_record_ids"])
    excluded_problems = set(manifest["excluded_exploratory_problem_ids"])
    assert len(excluded_records) == 10
    assert not excluded_records & set(frozen_prompts["record_id"].astype(int))
    assert not excluded_problems & set(frozen_prompts["problem_id"])


def test_the_hundred_problems_are_distinct(frozen_prompts):
    unique = frozen_prompts.drop_duplicates("experiment_id")
    assert unique["question"].nunique() == 100
    assert unique["problem_id"].nunique() == 100
    assert unique["record_id"].nunique() == 100


# ----------------------------------------------------------------------
# H100 batch planning
# ----------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_plan_preserves_complete_factorial_groups(frozen_prompts, batch_size):
    plan = P.build_generation_plan(frozen_prompts, batch_size)
    assert len(plan) == 400
    assert plan["condition_id"].is_unique
    assert set(plan["condition_id"]) == set(frozen_prompts["condition_id"])
    for _, group in plan.groupby("batch_id"):
        assert len(group) % 4 == 0
        for _, quartet in group.groupby("experiment_id"):
            assert len(quartet) == 4
            assert set(zip(quartet["claim_validity"], quartet["framing"])) == {
                ("verified", "neutral"),
                ("verified", "marker"),
                ("reversed", "neutral"),
                ("reversed", "marker"),
            }


@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_plan_batch_count_and_padding(frozen_prompts, batch_size):
    import math

    plan = P.build_generation_plan(frozen_prompts, batch_size)
    groups_per_batch = batch_size // 4
    assert plan["batch_id"].nunique() == math.ceil(100 / groups_per_batch)
    summary = P.plan_summary(plan, 2048)
    # length-ordered: padded lengths increase across batches
    assert summary["padded_input_length"].is_monotonic_increasing
    assert summary["worst_case_sequence_length"].max() == 2692 + 2048
    # every batch holds whole factorial groups, including a short final batch
    assert (summary["n_conditions"] % 4 == 0).all()
    assert summary["n_conditions"].sum() == 400


def test_plan_is_deterministic(frozen_prompts):
    a = P.build_generation_plan(frozen_prompts, 16)
    b = P.build_generation_plan(frozen_prompts, 16)
    pd.testing.assert_frame_equal(a, b)


def test_plan_rejects_a_batch_size_that_splits_groups(frozen_prompts):
    for bad in (6, 10, 12 + 1):
        with pytest.raises(ValueError, match="multiple of 4"):
            P.build_generation_plan(frozen_prompts, bad)


def test_batch_size_8_reproduces_the_frozen_t4_plan(frozen_prompts, paths):
    """
    The portable planner must agree with Notebook 04's frozen plan at batch
    size 8, which is what makes the already-completed T4 batches comparable.
    """
    frozen = pd.read_csv(paths.generation_plan)
    ours = P.build_generation_plan(frozen_prompts, 8)
    a = frozen.sort_values(["batch_id", "position_in_batch"])["condition_id"].tolist()
    b = ours.sort_values(["batch_id", "position_in_batch"])["condition_id"].tolist()
    assert a == b


# ----------------------------------------------------------------------
# configuration fingerprinting
# ----------------------------------------------------------------------


def test_fingerprint_is_stable_and_sensitive():
    base = {"model_id": "m", "generation": {"max_new_tokens": 2048}}
    assert Cfg.fingerprint(base) == Cfg.fingerprint(dict(base))
    changed = {"model_id": "m", "generation": {"max_new_tokens": 1024}}
    assert Cfg.fingerprint(base) != Cfg.fingerprint(changed)


def test_fingerprint_ignores_run_id_and_timestamp():
    a = {"model_id": "m", "run_id": "x", "created_utc": "t1"}
    b = {"model_id": "m", "run_id": "y", "created_utc": "t2"}
    assert Cfg.fingerprint(a) == Cfg.fingerprint(b)


def test_undeclared_model_change_is_caught(paths):
    t4 = I.read_json(paths.t4_inference_config)
    new = json.loads(json.dumps(t4))
    new["model_revision"] = "deadbeef"
    new["deviations"] = []
    undeclared, declared = Cfg.compare_with_t4(new, t4)
    assert any("model_revision" in u for u in undeclared)


def test_undeclared_generation_budget_change_is_caught(paths):
    t4 = I.read_json(paths.t4_inference_config)
    new = json.loads(json.dumps(t4))
    new["generation"]["max_new_tokens"] = 1024
    new["deviations"] = []
    undeclared, _ = Cfg.compare_with_t4(new, t4)
    assert any("max_new_tokens" in u for u in undeclared)


def test_batch_size_change_is_not_a_scientific_deviation(paths):
    t4 = I.read_json(paths.t4_inference_config)
    new = json.loads(json.dumps(t4))
    new["generation"]["batch_size"] = 32
    new["deviations"] = []
    undeclared, _ = Cfg.compare_with_t4(new, t4)
    assert undeclared == []


def test_a_changed_frozen_input_is_always_undeclared(paths):
    t4 = I.read_json(paths.t4_inference_config)
    new = json.loads(json.dumps(t4))
    new["input_hashes"]["continuation_prompts"] = "f" * 64
    new["deviations"] = [{"field": "input_hashes.continuation_prompts"}]
    undeclared, _ = Cfg.compare_with_t4(new, t4)
    assert any("continuation_prompts" in u for u in undeclared)


def test_declared_quantization_change_is_reported_as_declared(paths):
    t4 = I.read_json(paths.t4_inference_config)
    new = json.loads(json.dumps(t4))
    new["model_configuration"]["quantization"]["bnb_4bit_compute_dtype"] = "bfloat16"
    new["deviations"] = [
        {
            "field": "quantization.bnb_4bit_compute_dtype",
            "reason": "example",
            "scientific_impact": "example",
        }
    ]
    undeclared, declared = Cfg.compare_with_t4(new, t4)
    assert undeclared == []
    assert any("bnb_4bit_compute_dtype" in d for d in declared)


# ----------------------------------------------------------------------
# the completed T4 continuation batches
# ----------------------------------------------------------------------


def test_existing_t4_continuations_are_valid_and_partial(paths):
    import glob

    files = sorted(glob.glob(str(paths.t4_continuations / "batch_*.json")))
    records = []
    for f in files:
        payload = json.loads(open(f, encoding="utf-8").read())
        assert payload["run_id"] == paths.t4_run_id
        assert payload["experiment_type"] == "continuation"
        records.extend(payload["records"])

    assert len(records) == len(files) * 8
    assert len({r["condition_id"] for r in records}) == len(records)
    # partial, and every problem that is present is complete
    assert len(records) < 400
    by_problem = {}
    for r in records:
        by_problem.setdefault(r["experiment_id"], []).append(r)
    assert all(len(v) == 4 for v in by_problem.values())

    # generated token hashes reproduce
    for r in records:
        assert I.token_ids_sha256(r["generated_token_ids"]) == r["generated_ids_sha256"]
