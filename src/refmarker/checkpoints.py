"""
Checkpoint writing, validation and resume.

The rules this module enforces, all carried over from Notebook 04:

* every completed batch is written immediately, atomically;
* a batch is only marked complete after it has been read back off disk and
  re-validated;
* resuming never trusts a file's existence -- it re-validates the contents
  against the plan, so a half-written or foreign checkpoint is rejected rather
  than silently accepted;
* a checkpoint written under a different run id or configuration fingerprint
  is refused, which is what stops T4 and H100 output from being mixed.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .integrity import token_ids_sha256


class BatchAlreadyCompleted(RuntimeError):
    """
    A batch already validated as complete was submitted for commit again.

    Raised by :meth:`CheckpointManager.commit`. In the H100 run this condition
    occurred and was *not* caught: the generation cell was re-run from a stale
    pending list and regenerated two finished batches, overwriting them and
    paying for the GPU time twice. See ``docs/H100_POST_EXPERIMENT_AUDIT.md``
    section 8.3.
    """


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_batch_metrics(
    path: Path | str, completed: Iterable[int] | None = None
) -> list[dict]:
    """
    Read an append-only batch-metrics log, keeping the *last* line per batch.

    The log is append-only by design, so a batch that was generated twice
    appears twice. Last-occurrence wins because that is the run whose output
    is the file now on disk: an earlier line describes a batch file that has
    since been overwritten.

    This is the single policy. Before the fix the consolidation kept the first
    occurrence while the monitor kept the last, so the manifest's
    ``total_inference_seconds`` did not equal the sum of the runtimes recorded
    in the batch files it described.

    ``completed`` optionally restricts the result to batches currently counted
    complete. Rows are returned ordered by ``batch_id``.
    """
    path = Path(path)
    if not path.exists():
        return []
    keep = None if completed is None else {int(b) for b in completed}
    latest: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        batch_id = int(row["batch_id"])
        if keep is not None and batch_id not in keep:
            continue
        latest[batch_id] = row
    return [latest[b] for b in sorted(latest)]


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Write JSON to a temporary file, fsync it, then rename into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_batch_payload(
    *,
    experiment_type: str,
    batch_id: int,
    records: Sequence[dict],
    id_field: str,
    run_id: str,
    config_sha256: str,
    extra: dict | None = None,
) -> dict:
    result_ids = [r[id_field] for r in records]
    if len(result_ids) != len(set(result_ids)):
        raise AssertionError("Duplicate result ids inside a single batch")
    payload = {
        "status": "completed",
        "run_id": run_id,
        "inference_config_sha256": config_sha256,
        "experiment_type": experiment_type,
        "batch_id": int(batch_id),
        "result_count": len(records),
        "result_ids": result_ids,
        "records": list(records),
        "saved_utc": utc_now(),
    }
    if extra:
        payload.update(extra)
    return payload


def validate_saved_batch(
    path: Path | str,
    *,
    experiment_type: str,
    batch_id: int,
    expected_ids: Sequence[str],
    id_field: str,
    run_id: str,
    config_sha256: str,
) -> dict:
    """Read a checkpoint back and prove it is the batch we planned."""
    payload = read_json(path)

    if payload.get("status") != "completed":
        raise AssertionError(f"{path}: status is {payload.get('status')!r}")
    if payload.get("run_id") != run_id:
        raise AssertionError(
            f"{path}: run_id {payload.get('run_id')!r} != {run_id!r}"
        )
    if payload.get("inference_config_sha256") != config_sha256:
        raise AssertionError(f"{path}: configuration fingerprint differs")
    if payload.get("experiment_type") != experiment_type:
        raise AssertionError(f"{path}: experiment_type differs")
    if int(payload.get("batch_id", -1)) != int(batch_id):
        raise AssertionError(f"{path}: batch_id differs")

    actual_ids = [r[id_field] for r in payload["records"]]
    if actual_ids != list(payload["result_ids"]):
        raise AssertionError(f"{path}: result_ids disagree with records")
    if actual_ids != list(expected_ids):
        raise AssertionError(f"{path}: batch contents differ from the plan")
    if len(actual_ids) != len(set(actual_ids)):
        raise AssertionError(f"{path}: duplicate ids")
    if payload.get("result_count") != len(expected_ids):
        raise AssertionError(f"{path}: result_count differs")
    return payload


def validate_continuation_records(
    records: Iterable[dict],
    lookup: dict,
    *,
    run_id: str,
    max_new_tokens: int,
    eos_token_id: int,
    think_end_token_id: int = 151649,
    vocab_size: int | None = None,
    decode=None,
) -> None:
    """
    Validate the scientific content of continuation records.

    ``decode`` is optional. When a tokenizer is available the decoded token ids
    are compared against the stored text; on a CPU-only machine without the
    tokenizer that one check is skipped and everything else still runs.
    """
    for row in records:
        source = lookup[row["condition_id"]]
        for key in (
            "experiment_id",
            "problem_id",
            "claim_validity",
            "framing",
            "prompt_sha256",
            "input_ids_sha256",
        ):
            if row[key] != source[key]:
                raise AssertionError(f"{row['condition_id']}: {key} mismatch")
        if row["run_id"] != run_id:
            raise AssertionError(f"{row['condition_id']}: run_id mismatch")
        if int(row["input_token_count"]) != int(source["input_token_count"]):
            raise AssertionError(f"{row['condition_id']}: input_token_count mismatch")
        if int(row["max_new_tokens"]) != int(max_new_tokens):
            raise AssertionError(f"{row['condition_id']}: generation budget changed")

        ids = [int(x) for x in row["generated_token_ids"]]
        if len(ids) != int(row["generated_token_count"]):
            raise AssertionError(f"{row['condition_id']}: token count mismatch")
        if not 0 < len(ids) <= max_new_tokens:
            raise AssertionError(f"{row['condition_id']}: implausible token count")
        if vocab_size is not None and not all(0 <= t < vocab_size for t in ids):
            raise AssertionError(f"{row['condition_id']}: token id out of range")
        if token_ids_sha256(ids) != row["generated_ids_sha256"]:
            raise AssertionError(f"{row['condition_id']}: generated_ids_sha256 mismatch")

        eos_reached = ids[-1] == eos_token_id
        if bool(row["eos_reached"]) != eos_reached:
            raise AssertionError(f"{row['condition_id']}: eos bookkeeping mismatch")
        if eos_reached and eos_token_id in ids[:-1]:
            raise AssertionError(f"{row['condition_id']}: EOS before the end")

        expected_truncated = len(ids) == max_new_tokens and not eos_reached
        if bool(row["truncated"]) != expected_truncated:
            raise AssertionError(
                f"{row['condition_id']}: truncation bookkeeping mismatch"
            )
        if not (eos_reached or expected_truncated):
            raise AssertionError(
                f"{row['condition_id']}: generation stopped for an unknown reason"
            )

        position = ids.index(think_end_token_id) if think_end_token_id in ids else None
        if row["think_end_position"] != position:
            raise AssertionError(f"{row['condition_id']}: think_end_position mismatch")
        if bool(row["think_end_reached"]) != (position is not None):
            raise AssertionError(f"{row['condition_id']}: think_end_reached mismatch")

        if decode is not None:
            if decode(ids) != row["raw_continuation"]:
                raise AssertionError(f"{row['condition_id']}: decoded text mismatch")


class CheckpointManager:
    """Discovery, validation and resume for one experiment's batch files."""

    def __init__(
        self,
        results_dir: Path,
        progress_path: Path,
        *,
        run_id: str,
        config_sha256: str,
        experiment_type: str,
        id_field: str,
        planned_batches: int,
        planned_items: int,
        batch_sizes: dict[int, int] | None = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.progress_path = Path(progress_path)
        self.run_id = run_id
        self.config_sha256 = config_sha256
        self.experiment_type = experiment_type
        self.id_field = id_field
        self.planned_batches = planned_batches
        self.planned_items = planned_items
        # How many conditions each batch actually holds. Learned from the plan
        # on discover() and on commit(), so the progress file can report real
        # record counts instead of batches x a nominal or averaged size.
        self.batch_sizes: dict[int, int] = {
            int(k): int(v) for k, v in (batch_sizes or {}).items()
        }
        self.completed: set[int] = set()
        self.failed: list[dict] = []
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)

    def batch_path(self, batch_id: int) -> Path:
        return self.results_dir / f"batch_{int(batch_id):04d}.json"

    def note_batch_sizes(self, batches: Sequence[dict]) -> None:
        """Record how many conditions each planned batch holds."""
        for batch in batches:
            ids = batch.get("expected_ids")
            if ids is not None:
                self.batch_sizes[int(batch["batch_id"])] = len(ids)

    def completed_item_count(self) -> tuple[int, bool]:
        """
        Return ``(conditions_completed, is_estimated)``.

        Exact whenever the real size of every completed batch is known, which
        it is as soon as ``discover`` or ``commit`` has seen the plan. The
        estimated fallback exists only so a manager constructed without a plan
        still reports something -- and it says so, rather than presenting a
        guess as a count.

        The old formula was ``len(completed) * (planned_items //
        planned_batches)``. With 400 conditions in 13 batches that is
        ``13 * (400 // 13) = 13 * 30 = 390``, which is how the H100 run's
        progress file came to claim 390 of 400 conditions with 0 batches
        remaining.
        """
        if not self.completed:
            return 0, False
        if all(b in self.batch_sizes for b in self.completed):
            return sum(self.batch_sizes[b] for b in self.completed), False
        per_batch = (
            self.planned_items // self.planned_batches if self.planned_batches else 0
        )
        return len(self.completed) * per_batch, True

    @property
    def quarantine_dir(self) -> Path:
        return self.results_dir / "_quarantine"

    def quarantine(self, batch_id: int, reason: str) -> Path | None:
        """
        Move a checkpoint that failed validation into ``_quarantine/``.

        The file is *moved*, never deleted, and a sidecar records why. This
        happens before the batch is re-run, so the replacement cannot overwrite
        the evidence: if a checkpoint was corrupted by a crash mid-write, by a
        disk problem, or by a bug, the original bytes survive for inspection.

        The quarantine directory is outside the ``batch_*.json`` glob, so a
        quarantined file is never picked up as a result.
        """
        path = self.batch_path(batch_id)
        if not path.exists():
            return None
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now().replace(":", "").replace("-", "").replace(".", "")[:15]
        target = self.quarantine_dir / f"batch_{int(batch_id):04d}.{stamp}.json"
        n = 1
        while target.exists():
            target = self.quarantine_dir / f"batch_{int(batch_id):04d}.{stamp}.{n}.json"
            n += 1
        os.replace(path, target)
        atomic_write_json(
            target.with_suffix(".reason.json"),
            {
                "batch_id": int(batch_id),
                "run_id": self.run_id,
                "inference_config_sha256": self.config_sha256,
                "experiment_type": self.experiment_type,
                "original_path": str(path),
                "quarantined_to": str(target),
                "reason": reason,
                "quarantined_utc": utc_now(),
                "action": "batch will be regenerated; original bytes preserved here",
            },
        )
        return target

    def discover(
        self,
        batches: Sequence[dict],
        record_validator=None,
        quarantine_invalid: bool = True,
    ) -> list[dict]:
        """
        Re-validate every checkpoint on disk and return the pending batches.

        A checkpoint that fails validation is never trusted and never deleted.
        With ``quarantine_invalid=True`` (the default) it is moved into
        ``_quarantine/`` with a reason sidecar before its batch is re-run, so
        the replacement cannot overwrite it. With ``quarantine_invalid=False``
        it is left exactly where it is and the batch is still treated as
        pending -- useful for a read-only inspection pass.
        """
        self.completed = set()
        self.invalid: list[tuple[int, str]] = []
        self.quarantined: list[tuple[int, str]] = []
        self.note_batch_sizes(batches)
        for batch in batches:
            path = self.batch_path(batch["batch_id"])
            if not path.exists():
                continue
            try:
                payload = validate_saved_batch(
                    path,
                    experiment_type=self.experiment_type,
                    batch_id=batch["batch_id"],
                    expected_ids=batch["expected_ids"],
                    id_field=self.id_field,
                    run_id=self.run_id,
                    config_sha256=self.config_sha256,
                )
                if record_validator is not None:
                    record_validator(payload["records"])
            except (AssertionError, KeyError, ValueError, json.JSONDecodeError) as e:
                self.invalid.append((batch["batch_id"], str(e)))
                if quarantine_invalid:
                    moved = self.quarantine(batch["batch_id"], str(e))
                    if moved is not None:
                        self.quarantined.append((batch["batch_id"], str(moved)))
                continue
            self.completed.add(batch["batch_id"])
        return [b for b in batches if b["batch_id"] not in self.completed]

    def commit(
        self,
        batch: dict,
        records: Sequence[dict],
        extra: dict | None = None,
        *,
        overwrite: bool = False,
    ) -> Path:
        """
        Write a batch, read it back, validate it, then mark it complete.

        Refuses to overwrite a batch already counted complete unless
        ``overwrite=True`` is passed deliberately. Regenerating a finished
        batch destroys the original output and, on rented hardware, pays for
        the same work twice -- both of which happened in the H100 run.
        """
        batch_id = int(batch["batch_id"])
        if batch_id in self.completed and not overwrite:
            raise BatchAlreadyCompleted(
                f"batch {batch_id} is already complete and validated. "
                "Committing it again would overwrite finished results and, on "
                "rented hardware, pay for the same work twice. Re-run "
                "discover() to refresh the pending list, or pass "
                "overwrite=True if you genuinely intend to discard the saved "
                "batch."
            )
        self.note_batch_sizes([batch])
        path = self.batch_path(batch["batch_id"])
        payload = build_batch_payload(
            experiment_type=self.experiment_type,
            batch_id=batch["batch_id"],
            records=records,
            id_field=self.id_field,
            run_id=self.run_id,
            config_sha256=self.config_sha256,
            extra=extra,
        )
        atomic_write_json(path, payload)
        validate_saved_batch(
            path,
            experiment_type=self.experiment_type,
            batch_id=batch["batch_id"],
            expected_ids=batch["expected_ids"],
            id_field=self.id_field,
            run_id=self.run_id,
            config_sha256=self.config_sha256,
        )
        self.completed.add(batch["batch_id"])
        return path

    def save_progress(self, status: str, elapsed_seconds: float = 0.0, **extra) -> None:
        n = len(self.completed)
        completed_items, estimated = self.completed_item_count()
        progress = {
            "status": status,
            "run_id": self.run_id,
            "inference_config_sha256": self.config_sha256,
            "experiment_type": self.experiment_type,
            "planned_batches": self.planned_batches,
            "completed_batches": n,
            "completed_batch_ids": sorted(self.completed),
            "completed_items": completed_items,
            "completed_items_estimated": estimated,
            "remaining_batches": self.planned_batches - n,
            "remaining_items": self.planned_items - completed_items,
            "failed_batches": self.failed,
            "session_elapsed_seconds": float(elapsed_seconds),
            "updated_utc": utc_now(),
        }
        progress.update(extra)
        atomic_write_json(self.progress_path, progress)

    def reconcile(self, batches: Sequence[dict]) -> dict:
        """
        Reconcile what is on disk against the plan and against ``completed``.

        This is the guard against *silently losing* finished work. It catches:

        * a valid batch file on disk that is not in ``completed`` -- which
          would mean consolidation is about to skip finished results;
        * a batch file whose id is not in the plan at all -- an orphan from a
          different batch size or a different plan;
        * a batch counted as complete whose file has since gone missing.

        Returns a dict; raises ``AssertionError`` on anything that would lose
        results.
        """
        planned_ids = {int(b["batch_id"]) for b in batches}
        on_disk = {}
        for path in sorted(self.results_dir.glob("batch_*.json")):
            try:
                on_disk[int(path.stem.split("_")[1])] = path
            except (IndexError, ValueError):
                continue

        orphan_files = sorted(set(on_disk) - planned_ids)
        missing_files = sorted(self.completed - set(on_disk))
        unaccounted = sorted(
            set(on_disk)
            - self.completed
            - {bid for bid, _ in getattr(self, "invalid", [])}
            - set(orphan_files)
        )

        report = {
            "planned_batches": len(planned_ids),
            "batch_files_on_disk": len(on_disk),
            "completed_batches": len(self.completed),
            "invalid_batches": len(getattr(self, "invalid", [])),
            "quarantined_batches": len(getattr(self, "quarantined", [])),
            "orphan_batch_files": orphan_files,
            "completed_but_file_missing": missing_files,
            "on_disk_but_not_counted_complete": unaccounted,
        }

        if missing_files:
            raise AssertionError(
                f"Batches {missing_files} are marked complete but their files "
                "are gone. Refusing to continue: finished results would be lost."
            )
        if orphan_files:
            raise AssertionError(
                f"Batch files {orphan_files} are not in the current plan. They "
                "were probably written under a different batch size. Move them "
                "aside deliberately rather than consolidating around them."
            )
        if unaccounted:
            raise AssertionError(
                f"Batch files {unaccounted} are on disk but are counted neither "
                "complete nor invalid. Re-run discovery before consolidating; "
                "consolidating now would silently drop them."
            )
        return report

    def load_all_records(
        self, batches: Sequence[dict], expected_total: int | None = None
    ) -> list[dict]:
        """
        Re-read and re-validate every batch, then return all records.

        Every batch is validated again on load: consolidation is built from
        verified checkpoints, not from whatever happens to be in memory.
        """
        out: list[dict] = []
        for batch in batches:
            payload = validate_saved_batch(
                self.batch_path(batch["batch_id"]),
                experiment_type=self.experiment_type,
                batch_id=batch["batch_id"],
                expected_ids=batch["expected_ids"],
                id_field=self.id_field,
                run_id=self.run_id,
                config_sha256=self.config_sha256,
            )
            out.extend(payload["records"])

        ids = [r[self.id_field] for r in out]
        if len(ids) != len(set(ids)):
            raise AssertionError("duplicate ids across loaded batches")
        planned = sum(len(b["expected_ids"]) for b in batches)
        if len(out) != planned:
            raise AssertionError(
                f"loaded {len(out)} records from batches planning {planned}"
            )
        if expected_total is not None and len(out) != expected_total:
            raise AssertionError(
                f"loaded {len(out)} records, expected {expected_total}"
            )
        return out
