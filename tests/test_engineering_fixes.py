"""
Regression tests for the five engineering defects found in run
``h100_9a6622fbf919`` and documented in ``docs/H100_POST_EXPERIMENT_AUDIT.md``.

Every test here is CPU-only and uses synthetic checkpoint fixtures. None of
them reads the real H100 artifacts except to assert that those artifacts are
preserved exactly as the run produced them -- including the wrong numbers.

The defects, and the section of the audit that establishes each cause:

  A (section 8.1)  "416 of 400 conditions": completed batches x nominal size
  B (section 8.2)  completed_items 390: floor-divided average batch size
  C (section 8.3)  batches 1-2 regenerated from a stale pending list;
                   two opposite dedupe policies on one metrics log
  D (section 8.4)  peak_reserved reported as if it were a per-batch figure
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from refmarker import checkpoints as C
from refmarker import inference as I

REPO = Path(__file__).resolve().parents[1]
RUN = "test_run_0001"
SHA = "a" * 64

EXECUTED_NOTEBOOK = (
    REPO / "results/Notebook4_Final_Experiments/executed"
    / "04B_runpod_continuations.executed.ipynb"
)
EXECUTED_NOTEBOOK_SHA256 = (
    "61351633453ed804cbe7a2047c9dfd5e31a37b546adadb7091766ea0e9b3a6d0"
)
MAINTAINED_NOTEBOOK = REPO / "04B_runpod_continuations.ipynb"
H100_RUN = REPO / "results/Notebook4_Final_Experiments/results/h100_9a6622fbf919"
H100_CKPT = REPO / "results/Notebook4_Final_Experiments/checkpoints/h100_9a6622fbf919"


# ----------------------------------------------------------------- fixtures


def _batch(bid, ids):
    return {"batch_id": bid, "expected_ids": list(ids)}


def _records(ids):
    return [{"condition_id": i} for i in ids]


def _manager(tmp_path, planned_batches, planned_items, **kw):
    return C.CheckpointManager(
        tmp_path / "results",
        tmp_path / "progress.json",
        run_id=RUN,
        config_sha256=SHA,
        experiment_type="continuation",
        id_field="condition_id",
        planned_batches=planned_batches,
        planned_items=planned_items,
        **kw,
    )


def _uneven_plan(total=400, size=32):
    """The real shape: 12 full batches of 32 and a short final batch of 16."""
    batches, made, bid = [], 0, 1
    while made < total:
        n = min(size, total - made)
        batches.append(_batch(bid, [f"c{bid:04d}_{j}" for j in range(n)]))
        made += n
        bid += 1
    return batches


def _progress(tmp_path):
    return json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))


# ======================================================================
# Fix 1 and 2 -- count real records, never a nominal or averaged size
# ======================================================================


def test_the_uneven_plan_fixture_reproduces_the_real_shape():
    batches = _uneven_plan()
    assert len(batches) == 13
    assert [len(b["expected_ids"]) for b in batches] == [32] * 12 + [16]
    assert sum(len(b["expected_ids"]) for b in batches) == 400
    # the two numbers the H100 run actually printed
    assert len(batches) * 32 == 416
    assert len(batches) * (400 // len(batches)) == 390


def test_completed_items_counts_real_records_not_batches_times_nominal_size(tmp_path):
    batches = _uneven_plan()
    m = _manager(tmp_path, len(batches), 400)
    m.discover(batches)
    for b in batches:
        m.commit(b, _records(b["expected_ids"]))
    m.save_progress("complete", 1.0)

    p = _progress(tmp_path)
    assert p["completed_items"] == 400, "must not be 416 (13 x nominal 32)"
    assert p["completed_items"] != 390, "must not be 390 (13 x floor(400/13))"
    assert p["remaining_items"] == 0
    assert p["completed_batches"] == 13
    assert p["remaining_batches"] == 0
    assert p["completed_items_estimated"] is False


def test_completed_items_is_exact_part_way_through(tmp_path):
    batches = _uneven_plan()
    m = _manager(tmp_path, len(batches), 400)
    m.discover(batches)
    for b in batches[:2]:
        m.commit(b, _records(b["expected_ids"]))
    m.save_progress("partial", 1.0)

    p = _progress(tmp_path)
    assert p["completed_items"] == 64        # 2 x 32, which here is also real
    assert p["remaining_items"] == 336
    assert p["completed_items_estimated"] is False


def test_completed_items_is_exact_when_only_the_short_batch_is_done(tmp_path):
    """The case the old formula got most wrong: the short batch alone."""
    batches = _uneven_plan()
    m = _manager(tmp_path, len(batches), 400)
    m.discover(batches)
    m.commit(batches[-1], _records(batches[-1]["expected_ids"]))
    m.save_progress("partial", 1.0)

    p = _progress(tmp_path)
    assert p["completed_items"] == 16
    assert p["remaining_items"] == 384
    # the old formula would have said 30
    assert p["completed_items"] != 400 // 13


@pytest.mark.parametrize("size", [8, 16, 32])
def test_completed_items_equals_records_on_disk_for_every_batch_size(tmp_path, size):
    batches = _uneven_plan(400, size)
    m = _manager(tmp_path, len(batches), 400)
    m.discover(batches)
    for b in batches:
        m.commit(b, _records(b["expected_ids"]))
    m.save_progress("complete", 1.0)

    on_disk = 0
    for path in sorted((tmp_path / "results").glob("batch_*.json")):
        on_disk += len(json.loads(path.read_text(encoding="utf-8"))["records"])
    assert _progress(tmp_path)["completed_items"] == on_disk == 400


def test_an_empty_run_reports_zero_and_is_not_estimated(tmp_path):
    batches = _uneven_plan()
    m = _manager(tmp_path, len(batches), 400)
    m.discover(batches)
    m.save_progress("running", 0.0)
    p = _progress(tmp_path)
    assert p["completed_items"] == 0
    assert p["remaining_items"] == 400
    assert p["completed_items_estimated"] is False


def test_without_a_plan_the_estimate_is_produced_but_declared_as_one(tmp_path):
    """
    A manager that has never seen the plan cannot count records. It may fall
    back to the old arithmetic, but it must not present the guess as a count.
    """
    m = _manager(tmp_path, 13, 400)
    m.completed = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}   # no batch sizes known
    m.save_progress("complete", 1.0)
    p = _progress(tmp_path)
    assert p["completed_items"] == 390          # the historical formula
    assert p["completed_items_estimated"] is True


def test_batch_sizes_may_also_be_supplied_at_construction(tmp_path):
    batches = _uneven_plan()
    sizes = {b["batch_id"]: len(b["expected_ids"]) for b in batches}
    m = _manager(tmp_path, 13, 400, batch_sizes=sizes)
    m.completed = set(sizes)
    count, estimated = m.completed_item_count()
    assert (count, estimated) == (400, False)


# ======================================================================
# Fix 3 -- resume must reconcile with disk, and must not overwrite
# ======================================================================


def test_committing_an_already_completed_batch_is_refused(tmp_path):
    batches = _uneven_plan(64, 32)
    m = _manager(tmp_path, len(batches), 64)
    m.discover(batches)
    m.commit(batches[0], _records(batches[0]["expected_ids"]))
    with pytest.raises(C.BatchAlreadyCompleted):
        m.commit(batches[0], _records(batches[0]["expected_ids"]))


def test_an_explicit_overwrite_is_still_possible(tmp_path):
    batches = _uneven_plan(64, 32)
    m = _manager(tmp_path, len(batches), 64)
    m.discover(batches)
    m.commit(batches[0], _records(batches[0]["expected_ids"]))
    path = m.commit(batches[0], _records(batches[0]["expected_ids"]), overwrite=True)
    assert path.exists()


def test_refusing_to_overwrite_leaves_the_saved_batch_untouched(tmp_path):
    batches = _uneven_plan(64, 32)
    m = _manager(tmp_path, len(batches), 64)
    m.discover(batches)
    path = m.commit(batches[0], _records(batches[0]["expected_ids"]))
    before = path.read_bytes()
    with pytest.raises(C.BatchAlreadyCompleted):
        m.commit(batches[0], _records(batches[0]["expected_ids"]))
    assert path.read_bytes() == before


def test_a_stale_pending_list_can_no_longer_regenerate_finished_batches(tmp_path):
    """
    The exact H100 failure, in miniature.

    Cell 11 captured ``pending`` when the results directory was empty. The
    generation cell was then re-run in the same kernel to resume, still holding
    that stale list, and regenerated batches 1-2. Re-discovering from disk is
    what makes that impossible.
    """
    batches = _uneven_plan(160, 32)              # 5 batches
    m = _manager(tmp_path, len(batches), 160)

    stale_pending = m.discover(batches)          # captured while disk is empty
    assert len(stale_pending) == 5

    for b in stale_pending[:2]:                  # "session 1"
        m.commit(b, _records(b["expected_ids"]))
    m.save_progress("partial", 10.0)
    first_bytes = {
        b["batch_id"]: m.batch_path(b["batch_id"]).read_bytes()
        for b in stale_pending[:2]
    }

    # "session 2", same kernel, same manager, the stale list still in hand.
    fresh_pending = m.discover(batches)
    assert [b["batch_id"] for b in fresh_pending] == [3, 4, 5]
    assert [b["batch_id"] for b in stale_pending] == [1, 2, 3, 4, 5]

    for b in fresh_pending:
        m.commit(b, _records(b["expected_ids"]))
    m.save_progress("complete", 30.0)

    for bid, data in first_bytes.items():
        assert m.batch_path(bid).read_bytes() == data, (
            f"batch {bid} was regenerated; its original bytes are gone"
        )
    p = _progress(tmp_path)
    assert p["completed_items"] == 160
    assert p["completed_batches"] == 5


def test_replaying_the_stale_list_without_rediscovery_now_raises(tmp_path):
    """Belt and braces: even if someone reuses the stale list, commit refuses."""
    batches = _uneven_plan(160, 32)
    m = _manager(tmp_path, len(batches), 160)
    stale_pending = m.discover(batches)
    for b in stale_pending[:2]:
        m.commit(b, _records(b["expected_ids"]))

    with pytest.raises(C.BatchAlreadyCompleted):
        for b in stale_pending:                  # replays 1 and 2
            m.commit(b, _records(b["expected_ids"]))


def test_an_interrupted_session_resumes_without_losing_or_repeating_work(tmp_path):
    batches = _uneven_plan(400, 32)
    s1 = _manager(tmp_path, len(batches), 400)
    s1.discover(batches)
    for b in batches[:5]:
        s1.commit(b, _records(b["expected_ids"]))
    s1.save_progress("interrupted", 10.0)
    assert _progress(tmp_path)["completed_items"] == 160

    s2 = _manager(tmp_path, len(batches), 400)
    pending = s2.discover(batches)
    assert [b["batch_id"] for b in pending] == list(range(6, 14))
    for b in pending:
        s2.commit(b, _records(b["expected_ids"]))
    s2.save_progress("complete", 40.0)

    p = _progress(tmp_path)
    assert p["completed_items"] == 400
    assert p["remaining_items"] == 0
    assert p["completed_items_estimated"] is False

    records = s2.load_all_records(batches, expected_total=400)
    ids = [r["condition_id"] for r in records]
    assert len(ids) == 400 and len(set(ids)) == 400


def test_a_missing_checkpoint_file_is_caught_rather_than_silently_skipped(tmp_path):
    batches = _uneven_plan(96, 32)
    m = _manager(tmp_path, len(batches), 96)
    m.discover(batches)
    for b in batches:
        m.commit(b, _records(b["expected_ids"]))
    m.batch_path(2).unlink()
    with pytest.raises(AssertionError, match="marked complete but their files"):
        m.reconcile(batches)


def test_a_corrupted_checkpoint_is_quarantined_and_then_regenerable(tmp_path):
    batches = _uneven_plan(96, 32)
    m = _manager(tmp_path, len(batches), 96)
    m.discover(batches)
    for b in batches:
        m.commit(b, _records(b["expected_ids"]))
    m.batch_path(2).write_text("{ truncated", encoding="utf-8")

    m2 = _manager(tmp_path, len(batches), 96)
    pending = m2.discover(batches)
    assert [b["batch_id"] for b in pending] == [2]
    preserved = [
        p for p in m2.quarantine_dir.glob("batch_0002.*.json")
        if not p.name.endswith(".reason.json")
    ]
    assert len(preserved) == 1
    assert preserved[0].read_text(encoding="utf-8") == "{ truncated"

    m2.commit(batches[1], _records(batches[1]["expected_ids"]))   # no raise
    m2.save_progress("complete", 1.0)
    assert _progress(tmp_path)["completed_items"] == 96


# ======================================================================
# Fix 4 -- one dedupe policy for the append-only metrics log
# ======================================================================


def _write_metrics(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_duplicate_metric_rows_resolve_to_the_last_occurrence(tmp_path):
    p = tmp_path / "batch_metrics.jsonl"
    _write_metrics(p, [
        {"batch_id": 1, "runtime_seconds": 104.89},    # session 1
        {"batch_id": 2, "runtime_seconds": 113.47},
        {"batch_id": 1, "runtime_seconds": 104.78},    # session 2, regenerated
        {"batch_id": 2, "runtime_seconds": 113.41},
        {"batch_id": 3, "runtime_seconds": 130.24},
    ])
    rows = C.load_batch_metrics(p)
    assert [r["batch_id"] for r in rows] == [1, 2, 3]
    assert rows[0]["runtime_seconds"] == 104.78
    assert rows[1]["runtime_seconds"] == 113.41


def test_the_dedupe_total_matches_the_runtimes_recorded_in_the_batch_files(tmp_path):
    """
    The invariant the H100 manifest violated: the consolidated inference time
    must equal the sum of the runtimes stored in the batch files it describes.
    """
    batches = _uneven_plan(96, 32)
    m = _manager(tmp_path, len(batches), 96)
    m.discover(batches)
    metrics_path = tmp_path / "batch_metrics.jsonl"

    # batch 1 generated twice, as happened on the H100
    for attempt, runtime in ((1, 104.89), (2, 104.78)):
        m.commit(batches[0], _records(batches[0]["expected_ids"]),
                 extra={"batch_metrics": {"runtime_seconds": runtime}},
                 overwrite=(attempt == 2))
        _write_metrics(metrics_path, [{"batch_id": 1, "runtime_seconds": runtime}])
    for b, runtime in zip(batches[1:], (113.41, 130.24)):
        m.commit(b, _records(b["expected_ids"]),
                 extra={"batch_metrics": {"runtime_seconds": runtime}})
        _write_metrics(metrics_path, [{"batch_id": b["batch_id"], "runtime_seconds": runtime}])

    from_log = sum(r["runtime_seconds"] for r in C.load_batch_metrics(metrics_path, m.completed))
    from_files = sum(
        json.loads(m.batch_path(b["batch_id"]).read_text(encoding="utf-8"))
        ["batch_metrics"]["runtime_seconds"]
        for b in batches
    )
    assert from_log == pytest.approx(from_files)
    # the first-occurrence policy would have disagreed
    assert from_log != pytest.approx(104.89 + 113.41 + 130.24)


def test_metrics_for_batches_that_are_not_complete_are_dropped(tmp_path):
    p = tmp_path / "batch_metrics.jsonl"
    _write_metrics(p, [
        {"batch_id": 1, "runtime_seconds": 1.0},
        {"batch_id": 2, "runtime_seconds": 2.0},
        {"batch_id": 9, "runtime_seconds": 9.0},
    ])
    rows = C.load_batch_metrics(p, {1, 2})
    assert [r["batch_id"] for r in rows] == [1, 2]


def test_a_missing_or_empty_metrics_log_yields_no_rows(tmp_path):
    assert C.load_batch_metrics(tmp_path / "nope.jsonl") == []
    p = tmp_path / "empty.jsonl"
    p.write_text("\n\n", encoding="utf-8")
    assert C.load_batch_metrics(p) == []


# ======================================================================
# Fix 5 -- memory reporting says what it means
# ======================================================================


def _bench(batch_size=32, padded=2692, new_tokens=128, reserved=25.057, allocated=21.768):
    return I.BenchmarkResult(
        batch_size=batch_size,
        padded_input_length=padded,
        max_new_tokens=new_tokens,
        runtime_seconds=13.141,
        tokens_per_second=311.71,
        peak_reserved_gib=reserved,
        peak_allocated_gib=allocated,
    )


def test_memory_metrics_labels_reserved_as_cumulative_when_the_cache_is_not_emptied():
    m = I.memory_metrics(20 * 1024**3, 69 * 1024**3, cache_emptied_before_batch=False)
    assert m["peak_allocated_gib"] == pytest.approx(20.0)
    assert m["peak_reserved_gib"] == pytest.approx(69.0)
    assert m["peak_reserved_is_cumulative"] is True
    assert m["memory_decision_metric"] == "peak_allocated_gib"


def test_memory_metrics_marks_reserved_as_per_batch_when_the_cache_is_emptied():
    m = I.memory_metrics(1024**3, 2 * 1024**3, cache_emptied_before_batch=True)
    assert m["peak_reserved_is_cumulative"] is False


def test_the_legacy_projection_is_unchanged_without_a_baseline():
    """Reproduces the 42.12 GiB the H100 run recorded, so it stays comparable."""
    got = I.project_full_budget_memory(_bench(), 2048, 2692)
    assert got == pytest.approx(25.057 * (2692 + 2048) / (2692 + 128))
    assert round(got, 2) == 42.12


def test_the_baseline_projection_scales_only_what_grows():
    baseline = 6.0
    got = I.project_full_budget_memory(_bench(), 2048, 2692, baseline_gib=baseline)
    ratio = (2692 + 2048) / (2692 + 128)
    assert got == pytest.approx(baseline + (21.768 - baseline) * ratio)
    assert got > baseline


def test_the_projection_never_falls_below_the_baseline():
    got = I.project_full_budget_memory(
        _bench(allocated=3.0), 2048, 2692, baseline_gib=6.0
    )
    assert got == pytest.approx(6.0)


def test_the_projection_is_monotonic_in_batch_size_and_in_length():
    small = I.project_full_budget_memory(_bench(allocated=13.6), 2048, 2692, baseline_gib=6.0)
    large = I.project_full_budget_memory(_bench(allocated=21.8), 2048, 2692, baseline_gib=6.0)
    assert large > small
    short = I.project_full_budget_memory(_bench(), 512, 2692, baseline_gib=6.0)
    long_ = I.project_full_budget_memory(_bench(), 2048, 2692, baseline_gib=6.0)
    assert long_ > short


def test_a_degenerate_probe_does_not_divide_by_zero():
    got = I.project_full_budget_memory(
        _bench(padded=0, new_tokens=0), 2048, 2692, baseline_gib=6.0
    )
    assert math.isnan(got)


def test_the_recorded_h100_memory_artefact_is_documented_by_a_failing_assumption():
    """
    Pins the artefact in the saved data so that if a future change makes
    reserved memory a genuine per-batch measurement, this test breaks and
    forces the documentation to be updated rather than silently going stale.
    """
    rows = C.load_batch_metrics(H100_CKPT / "batch_metrics.jsonl")
    reserved = [r["peak_reserved_gib"] for r in rows]
    allocated = [r["peak_allocated_gib"] for r in rows]
    assert reserved == sorted(reserved), "reserved should be a cumulative high-water mark"
    by_id = {r["batch_id"]: r for r in rows}
    assert by_id[13]["peak_reserved_gib"] == by_id[12]["peak_reserved_gib"]
    assert by_id[13]["batch_size"] == 16 and by_id[12]["batch_size"] == 32
    assert by_id[13]["peak_allocated_gib"] < by_id[12]["peak_allocated_gib"]
    assert max(allocated) < 0.30 * 79.18, "allocated never approached the card's limit"


# ======================================================================
# The historical record must stay exactly as the run produced it
# ======================================================================


def test_the_archived_executed_notebook_is_byte_identical_to_the_download():
    assert EXECUTED_NOTEBOOK.exists(), "the executed record must be archived"
    digest = hashlib.sha256(EXECUTED_NOTEBOOK.read_bytes()).hexdigest()
    assert digest == EXECUTED_NOTEBOOK_SHA256


def test_the_archived_notebook_still_contains_the_wrong_counts_it_printed():
    """
    The archive is evidence, not documentation. Repairing the numbers in it
    would make the run look like it was produced by corrected code.
    """
    nb = json.loads(EXECUTED_NOTEBOOK.read_text(encoding="utf-8"))
    outputs = "".join(
        "".join(o.get("text", ""))
        for cell in nb["cells"] for o in cell.get("outputs", [])
    )
    assert "416 of 400 conditions" in outputs
    assert "conditions     : 390/400" in outputs


def test_the_maintained_notebook_no_longer_contains_either_defect():
    src = "".join(
        "".join(cell["source"])
        for cell in json.loads(MAINTAINED_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == "code"
    )
    assert "done * GENERATION_BATCH_SIZE" not in src
    assert "completed_item_count()" in src
    assert "drop_duplicates(\"batch_id\", keep=\"last\")" not in src
    assert "CP.load_batch_metrics" in src
    assert "baseline_gib=BASELINE_GIB" in src
    # the generation cell must refresh pending from disk before using it
    cells = [
        "".join(c["source"])
        for c in json.loads(MAINTAINED_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        if c["cell_type"] == "code"
    ]
    gen = [c for c in cells if "MAX_BATCHES_THIS_SESSION" in c and "session =" in c]
    assert len(gen) == 1
    assert gen[0].index("manager.discover(") < gen[0].index("session =")


def test_the_maintained_notebook_carries_no_stale_outputs():
    nb = json.loads(MAINTAINED_NOTEBOOK.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "notebook should still have code cells"
    assert all(not c.get("outputs") for c in code)
    assert all(c.get("execution_count") is None for c in code)


def test_the_historical_h100_progress_file_is_not_retroactively_corrected():
    p = json.loads((H100_CKPT / "continuation_progress.json").read_text(encoding="utf-8"))
    assert p["completed_items"] == 390
    assert p["remaining_items"] == 10
    assert p["completed_batches"] == 13
    assert "completed_items_estimated" not in p, (
        "the historical file predates the fix and must not gain new fields"
    )


def test_the_historical_h100_metrics_log_keeps_its_duplicate_rows():
    lines = [
        l for l in (H100_CKPT / "batch_metrics.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    assert len(lines) == 15, "the append-only log records both generations"
    ids = [json.loads(l)["batch_id"] for l in lines]
    assert ids.count(1) == 2 and ids.count(2) == 2


def test_the_historical_h100_manifest_is_unchanged():
    man = json.loads(
        (H100_RUN / "continuation_experiment_manifest.json").read_text(encoding="utf-8")
    )
    assert man["total_inference_seconds"] == pytest.approx(1948.0847268304788)
    assert man["n_continuations"] == 400
    assert man["total_generated_tokens"] == 754929
    assert man["truncated_count"] == 305


def test_a_corrected_summary_if_any_must_be_a_separate_derived_artifact():
    """
    Nothing may write a corrected figure back into the run directory. A
    derived restatement belongs in its own file, outside the raw run.
    """
    raw = {p.name for p in H100_RUN.iterdir()} | {p.name for p in H100_CKPT.iterdir()}
    for name in raw:
        assert "corrected" not in name.lower()
        assert "fixed" not in name.lower()


DERIVED = (
    REPO / "results/Notebook4_Final_Experiments/derived"
    / "h100_9a6622fbf919_corrected_summary.json"
)


def test_the_derived_summary_exists_and_lives_outside_the_raw_run():
    assert DERIVED.exists()
    assert H100_RUN not in DERIVED.parents
    assert H100_CKPT not in DERIVED.parents


def test_the_derived_summary_names_every_source_file_and_its_digest():
    d = json.loads(DERIVED.read_text(encoding="utf-8"))
    sources = d["provenance"]["source_files"]
    assert len(sources) == 16          # 13 batches + manifest + progress + metrics
    for rel, digest in sources.items():
        path = REPO / rel
        assert path.exists(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel


def test_the_derived_summary_records_what_it_supersedes_and_why():
    d = json.loads(DERIVED.read_text(encoding="utf-8"))
    counts = d["corrected_counts"]
    assert counts["completed_items"] == 400
    sup = counts["supersedes"]["continuation_progress.json:completed_items"]
    assert sup["historical_value"] == 390
    assert sup["corrected_value"] == 400
    assert "400 // 13" in sup["reason"]

    stdout = counts["supersedes"]["notebook_cell_12_stdout"]
    assert stdout["historical_value"] == "416 of 400 conditions"
    assert stdout["corrected_value"] == "400 of 400 conditions"

    runtime = d["runtime_reconciliation"]["supersedes"][
        "continuation_experiment_manifest.json:total_inference_seconds"
    ]
    assert runtime["historical_value"] == pytest.approx(1948.0847268304788)
    assert runtime["corrected_value"] == pytest.approx(1947.9074, abs=1e-3)


def test_the_derived_summary_does_not_restate_the_science():
    """It corrects accounting only; the generation statistics are unchanged."""
    d = json.loads(DERIVED.read_text(encoding="utf-8"))
    g = d["generation_statistics"]
    man = json.loads(
        (H100_RUN / "continuation_experiment_manifest.json").read_text(encoding="utf-8")
    )
    assert g["n_continuations"] == man["n_continuations"] == 400
    assert g["eos_completed"] == man["eos_completed_count"] == 95
    assert g["reasoning_closed"] == man["reasoning_closed_count"] == 129
    assert g["truncated"] == man["truncated_count"] == 305
    assert g["closed_but_truncated"] == 34
    assert g["total_generated_tokens"] == man["total_generated_tokens"] == 754929
    assert g["unchanged_from_manifest"] is True
    assert "None." in d["scientific_impact"]


def test_the_derived_summary_marks_reconstructed_figures_as_such():
    d = json.loads(DERIVED.read_text(encoding="utf-8"))
    status = d["runtime_reconciliation"]["status"]
    assert status["total_generation_wall_clock_seconds"] == "reconstructed"
    assert status["session2_wall_clock_seconds"] == "verified"
    assert "billed total is higher" in d["cost"]["excluded"]


def test_the_derived_summary_is_reproducible_from_the_saved_files(tmp_path):
    """
    Re-running the generator must reproduce it, bar the timestamp. Written to
    a temporary path so the check does not modify the committed artifact.
    """
    import subprocess, sys

    out = tmp_path / "regenerated.json"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/derive_h100_corrected_summary.py"),
         "--out", str(out)],
        cwd=REPO, check=True, capture_output=True,
    )
    before = json.loads(DERIVED.read_text(encoding="utf-8"))
    after = json.loads(out.read_text(encoding="utf-8"))
    before.pop("derived_utc"), after.pop("derived_utc")
    assert before == after


# ======================================================================
# Phase 3 -- the documented qualifications must stay documented
# ======================================================================

DATA_LICENSE = REPO / "DATA_LICENSE.md"
AUDIT = REPO / "docs/H100_POST_EXPERIMENT_AUDIT.md"


def _flat(path: Path) -> str:
    """Markdown is hard-wrapped; match on prose, not on line breaks."""
    return " ".join(path.read_text(encoding="utf-8").split())


def test_data_license_exists_and_does_not_assert_permission():
    text = _flat(DATA_LICENSE)
    assert "does not grant permission" in text
    assert "Absence of a licence is not permission." in text
    # the four independent checks that established the absence
    assert "cardData" in text
    assert '"license": ""' in text
    assert "no dataset card" in text.lower()
    assert "MobileLLM/ParaThinker" in text
    # the model's status, which is different and must not be blurred with it
    assert "MIT" in text
    assert "No model weights are redistributed" in text


def test_data_license_separates_the_four_categories_of_content():
    text = _flat(DATA_LICENSE)
    for heading in ("### 1. Code", "### 2. Dataset-derived text",
                    "### 3. Model outputs", "### 4. Aggregate results"):
        assert heading in text
    assert "would need to stay private" in text
    assert "final_400_prompts.jsonl" in text


def test_the_audit_addendum_withdraws_the_overstated_claims():
    text = _flat(AUDIT)
    assert "## 16. Addendum" in text
    assert "this section governs" in text
    # 16.1 aggregates do not identify sequences
    assert "16.1 Identical token counts do not prove identical token sequences" in text
    # 16.2 the lost files
    assert "not recoverable" in text
    # 16.3 the hash covers ids only
    assert "token integrity, not text consistency" in text
    assert "assumed, not verified" in text
    # 16.4 the four distinct quantities
    assert "16.4 Behavioural rates are not all lower bounds" in text
    for quantity in ("Observed-event incidence", "Eventual behavioural outcome",
                     "Conditional rates", "Censored observations"):
        assert quantity in text
    assert "monotone" in text


def test_the_claim_that_hashes_prove_text_consistency_is_not_restated():
    """
    The withdrawn claim must not survive anywhere as an unqualified assertion.
    """
    text = _flat(AUDIT)
    idx = text.index("## 16. Addendum")
    body, addendum = text[:idx], text[idx:]
    # it appears in the original body (left as written) and is withdrawn below
    assert "the same object" in body
    assert "that claim is withdrawn" in addendum.lower()


def test_readme_no_longer_claims_the_repository_is_private():
    text = _flat(REPO / "README.md")
    assert "Keep this repository private" not in text
    assert "This repository is public" in text
    assert "DATA_LICENSE.md" in text
