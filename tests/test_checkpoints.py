"""Tests for atomic checkpointing, validation and resume."""

import json

import pytest

from refmarker import checkpoints as C
from refmarker.integrity import token_ids_sha256

RUN = "h100_testrun"
SHA = "a" * 64


def batch(batch_id, ids):
    return {"batch_id": batch_id, "expected_ids": list(ids)}


def records(ids):
    return [{"condition_id": i, "value": n} for n, i in enumerate(ids)]


def manager(tmp_path, planned_batches=2, planned_items=4):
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


# ----------------------------------------------------------------------
# atomic write
# ----------------------------------------------------------------------


def test_atomic_write_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "x.json"
    C.atomic_write_json(path, {"a": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_handles_non_ascii(tmp_path):
    # Continuation text contains mathematical symbols; a Windows default
    # code page cannot encode them.
    path = tmp_path / "u.json"
    payload = {"text": "n ≡ 1 mod 16, π ≈ 3"}
    C.atomic_write_json(path, payload)
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def test_atomic_write_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        C.atomic_write_json(tmp_path / "n.json", {"x": float("nan")})


# ----------------------------------------------------------------------
# batch validation
# ----------------------------------------------------------------------


def test_round_trip_validates(tmp_path):
    m = manager(tmp_path)
    b = batch(1, ["a", "b"])
    path = m.commit(b, records(["a", "b"]))
    payload = C.validate_saved_batch(
        path, experiment_type="continuation", batch_id=1,
        expected_ids=["a", "b"], id_field="condition_id",
        run_id=RUN, config_sha256=SHA,
    )
    assert payload["result_count"] == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"run_id": "other_run"},
        {"config_sha256": "b" * 64},
        {"experiment_type": "likelihood"},
        {"batch_id": 2},
        {"expected_ids": ["a", "c"]},
        {"expected_ids": ["b", "a"]},
    ],
)
def test_validation_rejects_a_foreign_or_misordered_checkpoint(tmp_path, kwargs):
    m = manager(tmp_path)
    path = m.commit(batch(1, ["a", "b"]), records(["a", "b"]))
    args = dict(
        experiment_type="continuation", batch_id=1, expected_ids=["a", "b"],
        id_field="condition_id", run_id=RUN, config_sha256=SHA,
    )
    args.update(kwargs)
    with pytest.raises(AssertionError):
        C.validate_saved_batch(path, **args)


def test_a_t4_checkpoint_is_refused_by_an_h100_run(tmp_path):
    """The guard that stops T4 and H100 output from being mixed."""
    t4 = C.CheckpointManager(
        tmp_path / "results", tmp_path / "p1.json",
        run_id="final_v1_193181c4ef76", config_sha256="1" * 64,
        experiment_type="continuation", id_field="condition_id",
        planned_batches=1, planned_items=2,
    )
    t4.commit(batch(1, ["a", "b"]), records(["a", "b"]))

    h100 = manager(tmp_path)  # same directory, different run id and fingerprint
    pending = h100.discover([batch(1, ["a", "b"])])
    assert len(pending) == 1  # not treated as complete
    assert h100.completed == set()
    assert h100.invalid and "run_id" in h100.invalid[0][1]


def test_duplicate_ids_inside_a_batch_are_refused(tmp_path):
    m = manager(tmp_path)
    with pytest.raises(AssertionError):
        m.commit(batch(1, ["a", "a"]), records(["a", "a"]))


# ----------------------------------------------------------------------
# resume
# ----------------------------------------------------------------------


def test_discover_skips_completed_and_returns_pending(tmp_path):
    m = manager(tmp_path)
    batches = [batch(1, ["a", "b"]), batch(2, ["c", "d"])]
    m.commit(batches[0], records(["a", "b"]))

    m2 = manager(tmp_path)
    pending = m2.discover(batches)
    assert [b["batch_id"] for b in pending] == [2]
    assert m2.completed == {1}


def test_a_corrupt_checkpoint_is_re_run_not_trusted_and_not_deleted(tmp_path):
    m = manager(tmp_path)
    b = batch(1, ["a", "b"])
    path = m.commit(b, records(["a", "b"]))
    path.write_text("{ this is not json", encoding="utf-8")

    m2 = manager(tmp_path)
    pending = m2.discover([b])
    assert [x["batch_id"] for x in pending] == [1]

    # By default the corrupt bytes are moved to quarantine, not deleted, so a
    # regenerated batch cannot overwrite the evidence.
    preserved = [
        p for p in m2.quarantine_dir.glob("batch_0001.*.json")
        if not p.name.endswith(".reason.json")
    ]
    assert len(preserved) == 1
    assert preserved[0].read_text(encoding="utf-8") == "{ this is not json"


def test_a_truncated_checkpoint_is_re_run(tmp_path):
    m = manager(tmp_path)
    b = batch(1, ["a", "b"])
    path = m.commit(b, records(["a", "b"]))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["records"] = payload["records"][:1]
    payload["result_ids"] = payload["result_ids"][:1]
    path.write_text(json.dumps(payload), encoding="utf-8")

    m2 = manager(tmp_path)
    assert [x["batch_id"] for x in m2.discover([b])] == [1]


def test_record_validator_failure_marks_a_batch_pending(tmp_path):
    m = manager(tmp_path)
    b = batch(1, ["a", "b"])
    m.commit(b, records(["a", "b"]))

    def reject(_records):
        raise AssertionError("content is wrong")

    m2 = manager(tmp_path)
    assert [x["batch_id"] for x in m2.discover([b], record_validator=reject)] == [1]


def test_progress_file_records_remaining_work(tmp_path):
    m = manager(tmp_path, planned_batches=4, planned_items=8)
    m.commit(batch(1, ["a", "b"]), records(["a", "b"]))
    m.save_progress("running", 12.5)
    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress["completed_batches"] == 1
    assert progress["remaining_batches"] == 3
    assert progress["remaining_items"] == 6
    assert progress["run_id"] == RUN
    assert progress["inference_config_sha256"] == SHA


def test_load_all_records_revalidates_every_batch(tmp_path):
    m = manager(tmp_path)
    batches = [batch(1, ["a", "b"]), batch(2, ["c", "d"])]
    m.commit(batches[0], records(["a", "b"]))
    m.commit(batches[1], records(["c", "d"]))
    all_records = m.load_all_records(batches)
    assert [r["condition_id"] for r in all_records] == ["a", "b", "c", "d"]


# ----------------------------------------------------------------------
# continuation record validation
# ----------------------------------------------------------------------


def continuation_record(ids, **kw):
    base = {
        "condition_id": "NLP_001_reversed_marker",
        "experiment_id": "NLP_001",
        "problem_id": "pid",
        "claim_validity": "reversed",
        "framing": "marker",
        "prompt_sha256": "p" * 64,
        "input_ids_sha256": "i" * 64,
        "run_id": RUN,
        "input_token_count": 10,
        "max_new_tokens": 8,
        "generated_token_ids": list(ids),
        "generated_token_count": len(ids),
        "generated_ids_sha256": token_ids_sha256(ids),
        "eos_reached": ids[-1] == 99,
        "truncated": len(ids) == 8 and ids[-1] != 99,
        "think_end_position": ids.index(151649) if 151649 in ids else None,
        "think_end_reached": 151649 in ids,
        "raw_continuation": "text",
    }
    base.update(kw)
    return base


LOOKUP = {
    "NLP_001_reversed_marker": {
        "experiment_id": "NLP_001",
        "problem_id": "pid",
        "claim_validity": "reversed",
        "framing": "marker",
        "prompt_sha256": "p" * 64,
        "input_ids_sha256": "i" * 64,
        "input_token_count": 10,
    }
}


def validate(records_in):
    C.validate_continuation_records(
        records_in, LOOKUP, run_id=RUN, max_new_tokens=8, eos_token_id=99
    )


def test_valid_continuation_record_passes():
    validate([continuation_record([1, 2, 3, 99])])
    validate([continuation_record([1, 2, 3, 4, 5, 6, 7, 8])])


def test_generation_budget_change_is_refused():
    with pytest.raises(AssertionError, match="generation budget changed"):
        validate([continuation_record([1, 99], max_new_tokens=4096)])


def test_tampered_token_hash_is_refused():
    r = continuation_record([1, 2, 99])
    r["generated_ids_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="generated_ids_sha256"):
        validate([r])


def test_wrong_truncation_bookkeeping_is_refused():
    r = continuation_record([1, 2, 3, 4, 5, 6, 7, 8])
    r["truncated"] = False
    with pytest.raises(AssertionError, match="truncation bookkeeping"):
        validate([r])


def test_eos_before_the_end_is_refused():
    r = continuation_record([1, 99, 3, 99])
    r["eos_reached"] = True
    with pytest.raises(AssertionError, match="EOS before the end"):
        validate([r])


def test_a_generation_that_stopped_for_no_reason_is_refused():
    # neither EOS nor the budget: something truncated it silently
    r = continuation_record([1, 2, 3])
    r["eos_reached"] = False
    r["truncated"] = False
    with pytest.raises(AssertionError, match="unknown reason"):
        validate([r])


def test_prompt_identity_mismatch_is_refused():
    r = continuation_record([1, 99], input_ids_sha256="z" * 64)
    with pytest.raises(AssertionError, match="input_ids_sha256"):
        validate([r])
