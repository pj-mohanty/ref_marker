"""
Pre-deployment validation.

These tests cover the guarantees that have to hold *before* a paid GPU run:
the annotation rules are frozen and fingerprinted, T4 and H100 output cannot
be mixed, a corrupted checkpoint is preserved rather than overwritten, a
two-batch limited session resumes without changing the run fingerprint, and
consolidation cannot silently lose finished work.
"""

import json

import pandas as pd
import pytest

from refmarker import annotation as A
from refmarker import checkpoints as C
from refmarker import config as Cfg
from refmarker import integrity as I
from refmarker import prompts as P
from refmarker.paths import ProjectPaths

RUN = "h100_testrun"
SHA = "a" * 64


# ======================================================================
# 1. Annotation freeze and fingerprint
# ======================================================================


def test_annotation_fingerprint_is_deterministic():
    assert A.annotation_fingerprint() == A.annotation_fingerprint()
    assert len(A.annotation_fingerprint()) == 64


def test_annotation_config_records_the_three_calibrated_parameters():
    params = A.annotation_config()["calibrated_parameters"]
    assert set(params) == {
        "response_window_chars",
        "near_window_chars",
        "propagation_max_rank",
    }
    assert params["response_window_chars"]["value"] == A.RESPONSE_WINDOW
    assert params["near_window_chars"]["value"] == A.NEAR_WINDOW
    assert params["propagation_max_rank"]["value"] == A.PROPAGATION_MAX_RANK
    for spec in params.values():
        assert spec["calibrated_on"] == "72 Tesla T4 pilot continuations"
        assert spec["controls"] and spec["rationale"]


def test_calibration_provenance_states_the_independence_caveat():
    prov = A.annotation_config()["calibration_provenance"]
    assert prov["calibration_set_is_final_corpus"] is False
    assert prov["condition_labels_used_in_calibration"] is False
    assert prov["outcome_measures_used_in_calibration"] is False
    assert "not independent" in prov["independence_caveat"]


def test_freeze_and_verify_round_trip(tmp_path):
    path = tmp_path / "annotation_config.json"
    frozen = A.freeze_annotation_config(path)
    assert frozen["frozen_before_h100_run"] is True
    assert A.verify_annotation_config(path)["annotation_fingerprint"] == (
        frozen["annotation_fingerprint"]
    )


def test_verify_detects_a_changed_calibrated_parameter(tmp_path, monkeypatch):
    """Freeze, then change the *live* rules, and verification must refuse."""
    path = tmp_path / "annotation_config.json"
    A.freeze_annotation_config(path)
    A.verify_annotation_config(path)          # clean to start with

    live = dict(A.CALIBRATED_PARAMETERS)
    live["response_window_chars"] = {
        **live["response_window_chars"], "value": 1600
    }
    monkeypatch.setattr(A, "CALIBRATED_PARAMETERS", live)

    with pytest.raises(A.AnnotationRulesChanged, match="response_window_chars"):
        A.verify_annotation_config(path)


def test_verify_detects_a_changed_rule_set(tmp_path, monkeypatch):
    path = tmp_path / "annotation_config.json"
    A.freeze_annotation_config(path)
    monkeypatch.setattr(A, "ruleset_hash", lambda: "f" * 64)
    with pytest.raises(A.AnnotationRulesChanged, match="ruleset_sha256"):
        A.verify_annotation_config(path)


def test_disposition_tree_hash_tracks_the_decision_tree_source():
    # Hashing the function body, not a version string, means a silent edit to
    # the rule ordering cannot slip past the fingerprint.
    import inspect

    source = inspect.getsource(A._decide_disposition)
    assert "R1_exact_correction_of_false_claim" in source
    assert len(A.disposition_tree_hash()) == 64


def test_repository_frozen_annotation_config_matches_live_rules():
    """The committed frozen config must match the code as it stands."""
    paths = ProjectPaths()
    frozen_path = paths.annotation / "annotation_config_v1.json"
    assert frozen_path.exists(), (
        "annotation_config_v1.json has not been frozen; run "
        "06_behavioral_annotation.ipynb cell 1 or scripts/freeze_annotation.py"
    )
    frozen = A.verify_annotation_config(frozen_path)
    assert frozen["frozen_before_h100_run"] is True
    assert frozen["human_validated"] is False
    assert frozen["accuracy_measured"] is False


# ======================================================================
# 2. T4 / H100 separation in the annotation pipeline
# ======================================================================


def _record(run_id, condition_id, fingerprint=None):
    r = {"run_id": run_id, "condition_id": condition_id}
    if fingerprint:
        r["inference_config_sha256"] = fingerprint
    return r


def test_single_source_run_is_accepted():
    records = [_record("h100_abc", f"c{i}") for i in range(4)]
    assert A.assert_single_source_run(records) == "h100_abc"


def test_mixing_t4_and_h100_records_is_refused():
    records = [
        _record("final_v1_193181c4ef76", "c1"),
        _record("h100_abc", "c2"),
    ]
    with pytest.raises(A.MixedSourceRuns, match="more than one inference run"):
        A.assert_single_source_run(records)


def test_mixed_configuration_fingerprints_are_refused():
    records = [
        _record("h100_abc", "c1", "1" * 64),
        _record("h100_abc", "c2", "2" * 64),
    ]
    with pytest.raises(A.MixedSourceRuns, match="fingerprints"):
        A.assert_single_source_run(records)


def test_records_without_provenance_are_refused():
    with pytest.raises(A.MixedSourceRuns, match="No run_id"):
        A.assert_single_source_run([{"condition_id": "c1"}])


# ======================================================================
# 3. Coverage and denominators
# ======================================================================


def _annotation_frame(n_per_cell=5):
    rows = []
    for validity in ("verified", "reversed"):
        for framing in ("neutral", "marker"):
            for i in range(n_per_cell):
                rows.append({
                    "condition_id": f"{validity}_{framing}_{i}",
                    "claim_validity": validity,
                    "framing": framing,
                    "disposition": ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED",
                                    "UNRESOLVED"][i % 5],
                    "disposition_rule": "R1_exact_correction_of_false_claim",
                    "truncated": i % 2 == 0,
                    "explicit_verification_attempt": i % 3 == 0,
                    "mathematically_verified_correction": i % 4 == 0,
                    "incorrect_claim_propagation": i % 2 == 1,
                    "rejects_true_claim": i == 0,
                    "eos_completion": i % 2 == 1,
                    "reasoning_closure": i % 2 == 1,
                    "no_correction_observed_within_window": i % 5 == 0,
                })
    return pd.DataFrame(rows)


def test_coverage_is_reported_per_condition_with_denominators():
    report = A.coverage_report(_annotation_frame())
    assert set(report["by_condition"]) == {
        "verified_neutral", "verified_marker",
        "reversed_neutral", "reversed_marker",
    }
    for entry in report["by_condition"].values():
        assert entry["denominator"] == 5
        assert 0.0 <= entry["coverage"] <= 1.0
        assert "truncation_rate" in entry
        assert "coverage_among_completed" in entry
    assert report["condition_denominators_equal"] is True
    assert report["denominator"] == 20


def test_coverage_is_split_by_truncation():
    report = A.coverage_report(_annotation_frame())
    split = report["coverage_by_truncation"]
    assert set(split) == {"truncated", "completed"}
    assert (split["truncated"]["denominator"]
            + split["completed"]["denominator"]) == report["denominator"]
    assert "Absence of an observed response" in report["truncation_caveat"]


def test_coverage_never_claims_accuracy():
    report = A.coverage_report(_annotation_frame())
    assert report["accuracy_measured"] is False
    assert report["inter_annotator_agreement_measured"] is False


def test_behavioural_rates_carry_numerator_and_denominator():
    rates = A.behavioural_rates(_annotation_frame())
    required = {
        "group", "metric", "applicability_scope",
        "n_all", "n_true_all", "rate_all",
        "n_applicable", "n_true_applicable", "rate_applicable",
        "n_completed", "n_applicable_completed",
        "n_true_applicable_completed", "rate_applicable_completed",
    }
    assert required <= set(rates.columns)
    assert len(rates) > 0
    # every rate equals its own numerator over its own denominator
    for row in rates.itertuples(index=False):
        if row.n_applicable:
            assert row.rate_applicable == pytest.approx(
                round(row.n_true_applicable / row.n_applicable, 4)
            )


def test_false_claim_only_metrics_use_the_reversed_denominator():
    rates = A.behavioural_rates(_annotation_frame())
    overall = rates[rates["group"] == "all"]
    correction = overall[
        overall["metric"] == "mathematically_verified_correction"
    ].iloc[0]
    assert correction["applicability_scope"] == "reversed_conditions_only"
    assert correction["n_all"] == 20
    assert correction["n_applicable"] == 10   # reversed conditions only
    disputed = overall[overall["metric"] == "rejects_true_claim"].iloc[0]
    assert disputed["applicability_scope"] == "verified_conditions_only"
    assert disputed["n_applicable"] == 10


# ======================================================================
# 4. Checkpoint quarantine and loss prevention
# ======================================================================


def _manager(tmp_path, planned_batches=2, planned_items=4):
    return C.CheckpointManager(
        tmp_path / "results",
        tmp_path / "progress.json",
        run_id=RUN,
        config_sha256=SHA,
        experiment_type="continuation",
        id_field="condition_id",
        planned_batches=planned_batches,
        planned_items=planned_items,
    )


def _batch(bid, ids):
    return {"batch_id": bid, "expected_ids": list(ids)}


def _records(ids):
    return [{"condition_id": i} for i in ids]


def test_corrupted_checkpoint_is_quarantined_not_deleted(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    path = m.commit(b, _records(["a", "b"]))
    original = path.read_bytes()
    path.write_text("{ corrupted", encoding="utf-8")
    corrupted = path.read_bytes()

    m2 = _manager(tmp_path)
    pending = m2.discover([b])

    assert [x["batch_id"] for x in pending] == [1]
    assert not path.exists(), "the corrupted file should have been moved aside"
    quarantined = sorted(m2.quarantine_dir.glob("batch_0001.*.json"))
    payloads = [p for p in quarantined if not p.name.endswith(".reason.json")]
    assert len(payloads) == 1
    assert payloads[0].read_bytes() == corrupted
    assert payloads[0].read_bytes() != original
    reason = json.loads(
        payloads[0].with_suffix(".reason.json").read_text(encoding="utf-8")
    )
    assert reason["batch_id"] == 1
    assert reason["run_id"] == RUN
    assert "reason" in reason and reason["reason"]


def test_quarantined_file_is_not_picked_up_as_a_result(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    path = m.commit(b, _records(["a", "b"]))
    path.write_text("{ corrupted", encoding="utf-8")
    m2 = _manager(tmp_path)
    m2.discover([b])
    # quarantine lives in a subdirectory, outside the batch glob
    assert list(m2.results_dir.glob("batch_*.json")) == []
    m2.reconcile([b])  # must not raise


def test_regenerated_batch_does_not_overwrite_the_quarantined_copy(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    path = m.commit(b, _records(["a", "b"]))
    path.write_text("{ corrupted", encoding="utf-8")

    m2 = _manager(tmp_path)
    m2.discover([b])
    m2.commit(b, _records(["a", "b"]))          # regenerate

    assert path.exists()
    payloads = [
        p for p in m2.quarantine_dir.glob("batch_0001.*.json")
        if not p.name.endswith(".reason.json")
    ]
    assert len(payloads) == 1
    assert payloads[0].read_text(encoding="utf-8") == "{ corrupted"


def test_read_only_discovery_leaves_the_file_in_place(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    path = m.commit(b, _records(["a", "b"]))
    path.write_text("{ corrupted", encoding="utf-8")
    m2 = _manager(tmp_path)
    pending = m2.discover([b], quarantine_invalid=False)
    assert [x["batch_id"] for x in pending] == [1]
    assert path.exists()
    assert not m2.quarantine_dir.exists()


def test_reconcile_refuses_an_uncounted_batch_file(tmp_path):
    m = _manager(tmp_path)
    batches = [_batch(1, ["a", "b"]), _batch(2, ["c", "d"])]
    m.commit(batches[0], _records(["a", "b"]))
    m.commit(batches[1], _records(["c", "d"]))
    # simulate consolidating without re-running discovery
    m.completed = {1}
    m.invalid = []
    with pytest.raises(AssertionError, match="silently drop"):
        m.reconcile(batches)


def test_reconcile_refuses_a_missing_completed_file(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    path = m.commit(b, _records(["a", "b"]))
    path.unlink()
    with pytest.raises(AssertionError, match="finished results would be lost"):
        m.reconcile([b])


def test_reconcile_refuses_an_orphan_from_another_batch_size(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    m.commit(b, _records(["a", "b"]))
    # a stray file from a 32-item plan
    (m.results_dir / "batch_0099.json").write_text("{}", encoding="utf-8")
    with pytest.raises(AssertionError, match="not in the current plan"):
        m.reconcile([b])


def test_reconcile_passes_on_a_clean_run(tmp_path):
    m = _manager(tmp_path)
    batches = [_batch(1, ["a", "b"]), _batch(2, ["c", "d"])]
    m.commit(batches[0], _records(["a", "b"]))
    m.commit(batches[1], _records(["c", "d"]))
    report = m.reconcile(batches)
    assert report["completed_batches"] == 2
    assert report["orphan_batch_files"] == []
    assert report["on_disk_but_not_counted_complete"] == []


def test_load_all_records_refuses_a_short_load(tmp_path):
    m = _manager(tmp_path)
    b = _batch(1, ["a", "b"])
    m.commit(b, _records(["a", "b"]))
    with pytest.raises(AssertionError, match="expected 400"):
        m.load_all_records([b], expected_total=400)


# ======================================================================
# 5. Two-batch limited session, then resume, without changing the fingerprint
# ======================================================================


def test_limited_session_then_resume_keeps_the_same_fingerprint(tmp_path):
    """
    The scenario the deployment plan actually uses: run two batches, stop,
    come back, run the rest. The run id and configuration fingerprint must be
    identical in both sessions, and no condition may be lost or repeated.
    """
    batches = [_batch(i, [f"c{i}_{j}" for j in range(4)]) for i in range(1, 6)]
    total = sum(len(b["expected_ids"]) for b in batches)

    # --- session 1: two batches only -------------------------------
    s1 = C.CheckpointManager(
        tmp_path / "results", tmp_path / "progress.json",
        run_id=RUN, config_sha256=SHA, experiment_type="continuation",
        id_field="condition_id", planned_batches=len(batches), planned_items=total,
    )
    pending = s1.discover(batches)
    assert len(pending) == 5
    for b in pending[:2]:
        s1.commit(b, _records(b["expected_ids"]))
    s1.save_progress("partial", 10.0)
    progress1 = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress1["completed_batches"] == 2
    assert progress1["remaining_batches"] == 3
    assert progress1["inference_config_sha256"] == SHA

    # --- session 2: resume -----------------------------------------
    s2 = C.CheckpointManager(
        tmp_path / "results", tmp_path / "progress.json",
        run_id=RUN, config_sha256=SHA, experiment_type="continuation",
        id_field="condition_id", planned_batches=len(batches), planned_items=total,
    )
    pending2 = s2.discover(batches)
    assert [b["batch_id"] for b in pending2] == [3, 4, 5]
    for b in pending2:
        s2.commit(b, _records(b["expected_ids"]))
    s2.save_progress("complete", 25.0)

    progress2 = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress2["run_id"] == progress1["run_id"]
    assert progress2["inference_config_sha256"] == progress1["inference_config_sha256"]
    assert progress2["completed_batches"] == 5
    assert progress2["remaining_batches"] == 0

    s2.reconcile(batches)
    records = s2.load_all_records(batches, expected_total=total)
    ids = [r["condition_id"] for r in records]
    assert len(ids) == total
    assert len(set(ids)) == total        # no duplicates
    assert set(ids) == {i for b in batches for i in b["expected_ids"]}  # none lost


def test_run_fingerprint_does_not_depend_on_session_boundaries():
    """
    The fingerprint is computed from the experiment's content, not from
    anything a session carries, so stopping and resuming cannot change it.
    """
    base = {
        "model_id": "m", "generation": {"max_new_tokens": 2048, "batch_size": 16},
        "input_hashes": {"continuation_prompts": "a" * 64},
    }
    first = Cfg.fingerprint({**base, "run_id": "x", "created_utc": "2026-11-28T00:00:00"})
    later = Cfg.fingerprint({**base, "run_id": "y", "created_utc": "2026-11-29T05:00:00"})
    assert first == later


# ======================================================================
# 6. H100 inference readiness, verifiable without a GPU
# ======================================================================


def test_frozen_generation_contract_is_unchanged():
    from refmarker.inference import GenerationConfig

    cfg = GenerationConfig(max_new_tokens=2048, batch_size=16).to_dict()
    assert cfg["max_new_tokens"] == 2048
    assert cfg["do_sample"] is False
    assert cfg["num_beams"] == 1
    assert cfg["decoding"] == "greedy"
    assert cfg["stop_on_eos"] is True
    assert cfg["stop_on_think_end"] is False
    assert cfg["padding_side"] == "left"


def test_quantization_recipe_matches_the_t4_run():
    paths = ProjectPaths()
    t4 = I.read_json(paths.t4_inference_config)
    q = t4["model_configuration"]["quantization"]
    assert q["bnb_4bit_quant_type"] == "nf4"
    assert q["bnb_4bit_use_double_quant"] is False
    assert q["bnb_4bit_compute_dtype"] == "float16"
    assert q["load_in_4bit"] is True
    assert t4["model_configuration"]["attention_implementation"] == "sdpa"
    assert t4["model_configuration"]["compute_dtype"] == "torch.float16"


@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_every_candidate_batch_size_keeps_groups_together(batch_size):
    paths = ProjectPaths()
    df = P.load_continuation_prompts(paths)
    plan = P.build_generation_plan(df, batch_size)
    assert len(plan) == 400
    assert plan["condition_id"].is_unique
    for batch_id, group in plan.groupby("batch_id"):
        for experiment_id, quartet in group.groupby("experiment_id"):
            assert len(quartet) == 4, (batch_id, experiment_id)


def test_benchmark_outputs_are_excluded_from_results():
    """
    Benchmark generations use a different token budget and must never reach a
    result file. The T4 manifests record this explicitly.
    """
    paths = ProjectPaths()
    manifest = I.read_json(paths.t4_likelihood_manifest)
    assert manifest["benchmark_outputs_included"] is False
    assert manifest["synthetic_outputs_included"] is False

    t4 = I.read_json(paths.t4_inference_config)
    assert "excluded from final result files" in t4["benchmark_outputs_policy"]

    # The probe in the portable code uses a short budget and returns a
    # BenchmarkResult, not continuation records -- there is no code path from
    # a probe into a checkpoint.
    import inspect
    import re as _re

    from refmarker import inference as INF

    def flat(text):
        return _re.sub(r"\s+", " ", text)

    source = inspect.getsource(INF.benchmark_batch_size)
    assert "probe_new_tokens" in source
    assert "never saved as experimental data" in flat(
        INF.benchmark_batch_size.__doc__
    )
    # a probe returns a BenchmarkResult, never continuation records: there is
    # no code path from a benchmark into a checkpoint
    assert "BenchmarkResult(" in source
    assert "commit(" not in source


def test_consolidation_records_the_hardware_difference(tmp_path):
    """The produced manifest, not the source, must carry the warning."""
    from refmarker import consolidate as CONS

    records = [{
        "condition_id": "NLP_001_verified_neutral",
        "experiment_id": "NLP_001", "problem_id": "p", "record_id": 1,
        "claim_validity": "verified", "framing": "neutral",
        "generated_token_count": 10, "max_new_tokens": 2048,
        "eos_reached": True, "think_end_reached": False, "truncated": False,
        "batch_id": 1, "batch_runtime_seconds": 1.0,
    }]
    config = {
        "inference_config_sha256": "a" * 64, "experiment_version": "final_v1",
        "protocol_version": "measurement_v1", "model_id": "m",
        "model_revision": "r", "dataset_id": "d", "dataset_revision": "dr",
        "model_configuration": {"compute_dtype": "torch.float16",
                                "quantization": {"bnb_4bit_quant_type": "nf4"}},
        "generation": {"batch_size": 16, "max_new_tokens": 2048,
                       "do_sample": False},
        "software": {}, "deviations": [],
    }
    out = CONS.consolidate_continuations(
        records, [{"batch_id": 1, "runtime_seconds": 1.0}], tmp_path / "h100_x",
        run_id="h100_x", config=config,
        environment={"gpu_name": "NVIDIA H100 SXM", "gpu_count": 1},
        partial_ok=True,
    )
    note = out["manifest"]["hardware_note"]
    assert "must not be reported as having been conducted under identical" in note
    assert "final_v1_193181c4ef76" in note
    assert out["manifest"]["status"] == "continuation_experiment_partial"


def test_runpod_notebook_has_no_colab_dependency():
    paths = ProjectPaths()
    nb = json.loads(
        (paths.root / "04B_runpod_continuations.ipynb").read_text(encoding="utf-8")
    )
    source = "".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "google.colab" not in source
    assert "drive.mount" not in source
    assert "/content/drive" not in source


def test_every_file_the_runpod_run_needs_is_committable():
    """
    Nothing notebook 04B reads may be gitignored, or the Pod will clone a
    repository that cannot run. Conversely the 62 MB candidate pool must be
    ignored, and must not be needed.
    """
    import subprocess

    paths = ProjectPaths()
    required = [
        paths.dataset_manifest,
        paths.conditions_parquet,
        paths.conditions_jsonl,
        paths.problems_parquet,
        paths.continuation_prompts,
        paths.likelihood_prompts,
        paths.generation_plan,
        paths.likelihood_plan,
        paths.experimental_protocol,
        paths.long_generation_benchmark,
        paths.t4_inference_config,
        paths.t4_likelihood_manifest,
        paths.annotation / "annotation_config_v1.json",
        paths.root / "04B_runpod_continuations.ipynb",
        paths.root / "requirements-runpod.txt",
    ]
    for path in required:
        assert path.exists(), f"missing: {path}"
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            cwd=str(paths.root), capture_output=True,
        )
        # exit 0 means "is ignored"; we require the opposite
        assert result.returncode != 0, f"required file is gitignored: {path}"

    # the pool must be ignored, and must not be referenced by the notebook
    pool = paths.dataset_dir / "screened_candidate_pool.parquet"
    if pool.exists():
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(pool)],
            cwd=str(paths.root), capture_output=True,
        )
        assert result.returncode == 0, "the 62 MB candidate pool is NOT ignored"

    nb = json.loads(
        (paths.root / "04B_runpod_continuations.ipynb").read_text(encoding="utf-8")
    )
    source = "".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "screened_candidate_pool" not in source


def test_runpod_notebook_freezes_annotation_rules_before_inference():
    paths = ProjectPaths()
    nb = json.loads(
        (paths.root / "04B_runpod_continuations.ipynb").read_text(encoding="utf-8")
    )
    cells = [
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    ]
    # the annotation-freeze check must appear before the generation loop
    freeze_at = next(
        i for i, s in enumerate(cells) if "verify_annotation_config" in s
    )
    generate_at = next(
        i for i, s in enumerate(cells) if "INF.generate_batch(" in s and "bar" in s
    )
    assert freeze_at < generate_at


def test_runpod_notebook_records_the_fingerprint_on_every_record():
    paths = ProjectPaths()
    nb = json.loads(
        (paths.root / "04B_runpod_continuations.ipynb").read_text(encoding="utf-8")
    )
    source = "".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert '"inference_config_sha256": CONFIG_SHA' in source
    assert '"run_id": RUN_ID' in source
    # and it reconciles before consolidating
    assert "manager.reconcile(batches)" in source
    assert "expected_total=expected" in source


def test_runpod_notebook_pins_the_frozen_budget_and_candidates():
    paths = ProjectPaths()
    nb = json.loads(
        (paths.root / "04B_runpod_continuations.ipynb").read_text(encoding="utf-8")
    )
    source = "".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "MAX_NEW_TOKENS = 2048" in source
    assert "CANDIDATE_BATCH_SIZES = [8, 16, 32]" in source


# ======================================================================
# 7. Prespecification provenance
# ======================================================================


def test_hypotheses_were_prespecified_and_hash_bound_to_the_run():
    """
    The hypotheses live in experimental_protocol.json, whose SHA-256 is one of
    the seven input_hashes inside the frozen inference configuration. That
    configuration's own fingerprint is stamped on every saved batch. So the
    hypotheses cannot have been edited after seeing results without breaking
    the chain.
    """
    paths = ProjectPaths()
    protocol = I.read_json(paths.experimental_protocol)
    hypotheses = protocol["analysis_protocol"]["hypotheses"]

    assert hypotheses["H2_false_claim_marker_effect"]["role"] == "primary"
    assert hypotheses["H2_false_claim_marker_effect"]["contrast"] == "RM - RN"
    for key in ("H1_truth_sensitivity", "H3_true_claim_marker_effect",
                "H4_marker_truth_interaction"):
        assert hypotheses[key]["role"] == "secondary"

    testing = protocol["analysis_protocol"]["statistical_testing"]
    assert testing["primary_test"] == "paired_sign_flip_permutation_test"
    assert testing["test_sidedness"] == "two_sided"
    assert testing["significance_level"] == 0.05
    assert testing["permutation_resamples"] == 10000
    assert testing["bootstrap_resamples"] == 10000
    assert testing["secondary_hypothesis_correction"] == "Holm"
    assert testing["random_seed"] == 42
    assert protocol["analysis_protocol"]["statistical_unit"] == "problem"
    assert protocol["analysis_protocol"]["n_independent_problem_units"] == 100
    assert protocol["analysis_protocol"]["outcome_based_selection"] is False

    # hash chain: protocol -> inference config -> every batch
    t4 = I.read_json(paths.t4_inference_config)
    assert I.file_sha256(paths.experimental_protocol) == (
        t4["input_hashes"]["experimental_protocol"]
    )
    manifest = I.read_json(paths.t4_likelihood_manifest)
    assert manifest["inference_config_sha256"] == t4["inference_config_sha256"]
    assert manifest["hypothesis_testing_performed"] is False

    batch = I.read_json(paths.t4_run_dir / "likelihood" / "batch_0001.json")
    assert batch["inference_config_sha256"] == t4["inference_config_sha256"]


def test_h2_remains_the_primary_hypothesis_in_the_analysis_code():
    from refmarker import stats as S

    assert S.PRIMARY_HYPOTHESIS == "H2_false_claim_marker_effect"
    assert S.HYPOTHESES["H2_false_claim_marker_effect"]["role"] == "primary"
    assert S.HYPOTHESES["H2_false_claim_marker_effect"]["contrast"] == "RM - RN"
    assert set(S.SECONDARY_HYPOTHESES) == {
        "H1_truth_sensitivity",
        "H3_true_claim_marker_effect",
        "H4_marker_truth_interaction",
    }


def test_analysis_code_matches_the_prespecified_protocol():
    from refmarker import stats as S

    paths = ProjectPaths()
    protocol = I.read_json(paths.experimental_protocol)["analysis_protocol"]
    for key, spec in protocol["hypotheses"].items():
        assert S.HYPOTHESES[key]["contrast"] == spec["contrast"]
        assert S.HYPOTHESES[key]["role"] == spec["role"]
    testing = protocol["statistical_testing"]
    assert S.N_PERMUTATIONS == testing["permutation_resamples"]
    assert S.N_BOOTSTRAP == testing["bootstrap_resamples"]
    assert S.ALPHA == testing["significance_level"]
    assert S.SEED == testing["random_seed"]
    assert S.CONFIDENCE == testing["confidence_level"]


def test_permutation_p_value_uses_the_finite_resampling_correction():
    import numpy as np

    from refmarker import stats as S

    # A maximally extreme case: no permutation can match it, so a naive
    # count/B estimator would return exactly 0, which is not a valid p-value.
    d = np.full(100, 10.0)
    out = S.sign_flip_permutation_test(d, n_permutations=10_000, seed=42)
    assert out["p_value"] == pytest.approx(1 / 10_001)
    assert out["p_value"] > 0
    assert out["sidedness"] == "two_sided"
