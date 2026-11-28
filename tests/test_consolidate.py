"""Tests for result consolidation and manifest generation."""

import json

import pytest

from refmarker import consolidate as C
from refmarker.integrity import file_sha256, token_ids_sha256

CONFIG = {
    "inference_config_sha256": "f" * 64,
    "experiment_version": "final_v1",
    "protocol_version": "measurement_v1",
    "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "model_revision": "916b56a44061fd5cd7d6a8fb632557ed4f724f60",
    "dataset_id": "Leslie04/parathinker-math-6K",
    "dataset_revision": "3a7b25410cee23bb2e76450ceecb054d310e2916",
    "model_configuration": {
        "compute_dtype": "torch.float16",
        "quantization": {"bnb_4bit_quant_type": "nf4"},
    },
    "generation": {"batch_size": 16, "max_new_tokens": 2048, "do_sample": False},
    "software": {"torch_version": "2.8.0"},
    "deviations": [{"field": "hardware.gpu_name"}],
}

ENV = {"gpu_name": "NVIDIA H100 80GB HBM3", "gpu_count": 1}


def make_records(n_problems=100):
    rows = []
    for p in range(1, n_problems + 1):
        for validity in ("verified", "reversed"):
            for framing in ("neutral", "marker"):
                ids = [1, 2, 3, 151643]
                rows.append({
                    "condition_id": f"NLP_{p:03d}_{validity}_{framing}",
                    "experiment_id": f"NLP_{p:03d}",
                    "problem_id": f"pid{p:03d}",
                    "record_id": p,
                    "claim_validity": validity,
                    "framing": framing,
                    "intervention": "the calculation gives 2+2 = 5.",
                    "true_value": 4,
                    "false_value": 5,
                    "claim_value": 5 if validity == "reversed" else 4,
                    "input_token_count": 300,
                    "generated_token_count": len(ids),
                    "max_new_tokens": 2048,
                    "eos_reached": True,
                    "think_end_reached": False,
                    "think_end_position": None,
                    "truncated": False,
                    "batch_id": (p - 1) // 4 + 1,
                    "batch_runtime_seconds": 12.0,
                    "generated_token_ids": ids,
                    "generated_ids_sha256": token_ids_sha256(ids),
                    "raw_continuation": "text with maths n ≡ 1 mod 16",
                })
    return rows


METRICS = [{"batch_id": i, "runtime_seconds": 12.0} for i in range(1, 26)]


def test_complete_consolidation(tmp_path):
    out = C.consolidate_continuations(
        make_records(), METRICS, tmp_path / "h100_abc",
        run_id="h100_abc", config=CONFIG, environment=ENV,
    )
    manifest = out["manifest"]
    assert manifest["status"] == "continuation_experiment_complete"
    assert manifest["n_continuations"] == 400
    assert manifest["n_problems"] == 100
    assert manifest["missing_conditions"] == 0
    assert manifest["duplicate_conditions"] == 0
    assert manifest["gpu_name"] == "NVIDIA H100 80GB HBM3"
    assert manifest["truncated_count"] == 0
    assert manifest["batch_size"] == 16
    assert manifest["max_new_tokens"] == 2048
    assert len(manifest["files"]) == 4


def test_manifest_checksums_verify(tmp_path):
    run_dir = tmp_path / "h100_abc"
    out = C.consolidate_continuations(
        make_records(), METRICS, run_dir,
        run_id="h100_abc", config=CONFIG, environment=ENV,
    )
    assert C.verify_run_manifest(run_dir) == []
    for name, info in out["manifest"]["files"].items():
        assert file_sha256(run_dir / name) == info["sha256"]


def test_tampering_is_detected(tmp_path):
    run_dir = tmp_path / "h100_abc"
    C.consolidate_continuations(
        make_records(), METRICS, run_dir,
        run_id="h100_abc", config=CONFIG, environment=ENV,
    )
    (run_dir / "continuation_summary_400.csv").write_text("tampered", encoding="utf-8")
    problems = C.verify_run_manifest(run_dir)
    assert any("continuation_summary_400.csv" in p for p in problems)


def test_partial_consolidation_is_labelled(tmp_path):
    out = C.consolidate_continuations(
        make_records(18), METRICS[:5], tmp_path / "h100_abc",
        run_id="h100_abc", config=CONFIG, environment=ENV, partial_ok=True,
    )
    manifest = out["manifest"]
    assert manifest["status"] == "continuation_experiment_partial"
    assert manifest["n_continuations"] == 72
    assert manifest["missing_conditions"] == 400 - 72


def test_incomplete_results_are_refused_unless_declared_partial(tmp_path):
    with pytest.raises(AssertionError, match="expected 400"):
        C.consolidate_continuations(
            make_records(18), METRICS[:5], tmp_path / "h100_abc",
            run_id="h100_abc", config=CONFIG, environment=ENV,
        )


def test_duplicate_conditions_are_refused(tmp_path):
    records = make_records()
    records.append(dict(records[0]))
    with pytest.raises(AssertionError):
        C.consolidate_continuations(
            records, METRICS, tmp_path / "h100_abc",
            run_id="h100_abc", config=CONFIG, environment=ENV,
        )


def test_incomplete_factorial_group_is_refused(tmp_path):
    records = make_records()
    del records[0]  # leaves NLP_001 with 3 conditions
    records.append({**records[0], "condition_id": "NLP_999_extra"})
    with pytest.raises(AssertionError):
        C.consolidate_continuations(
            records, METRICS, tmp_path / "h100_abc",
            run_id="h100_abc", config=CONFIG, environment=ENV,
        )


def test_manifest_states_the_hardware_difference(tmp_path):
    out = C.consolidate_continuations(
        make_records(), METRICS, tmp_path / "h100_abc",
        run_id="h100_abc", config=CONFIG, environment=ENV,
    )
    note = out["manifest"]["hardware_note"]
    assert "final_v1_193181c4ef76" in note
    assert "must not be reported as having been conducted under identical" in note
    assert out["manifest"]["deviations_from_t4_run"]


def test_non_ascii_survives_the_round_trip(tmp_path):
    run_dir = tmp_path / "h100_abc"
    C.consolidate_continuations(
        make_records(), METRICS, run_dir,
        run_id="h100_abc", config=CONFIG, environment=ENV,
    )
    import pandas as pd

    df = pd.read_parquet(run_dir / "continuations_all_400.parquet")
    assert "≡" in df["raw_continuation"].iloc[0]
    line = json.loads(
        (run_dir / "continuations_all_400.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert "≡" in line["raw_continuation"]
