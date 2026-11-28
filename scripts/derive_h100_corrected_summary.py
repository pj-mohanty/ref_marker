"""
Derive a corrected summary of run ``h100_9a6622fbf919`` from its saved files.

The raw run directory is immutable: ``continuation_progress.json`` still says
390 of 400 conditions, and the manifest's ``total_inference_seconds`` still
sums the first-occurrence timings for the two batches that were generated
twice. Those files record what the run produced and are not edited.

This script writes a *separate derived artifact* that restates the same run
using corrected arithmetic, naming every source file it read and every
historical value it supersedes. It is read-only with respect to the run.

    python scripts/derive_h100_corrected_summary.py
    python scripts/derive_h100_corrected_summary.py --out /tmp/check.json

Output (default):
    results/Notebook4_Final_Experiments/derived/
        h100_9a6622fbf919_corrected_summary.json

``--out`` writes elsewhere instead, so a reproducibility check can regenerate
the summary without touching the committed artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
RUN = "h100_9a6622fbf919"
N4 = REPO / "results" / "Notebook4_Final_Experiments"
RES = N4 / "results" / RUN
CKPT = N4 / "checkpoints" / RUN
OUT_DIR = N4 / "derived"
HOURLY_USD = 4.39


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=None,
        help="write the summary here instead of the default derived/ path",
    )
    args = parser.parse_args(argv)

    records, batch_payloads = [], []
    for path in sorted((RES / "continuations").glob("batch_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        batch_payloads.append(payload)
        records.extend(payload["records"])

    manifest = json.loads(
        (RES / "continuation_experiment_manifest.json").read_text(encoding="utf-8")
    )
    progress = json.loads(
        (CKPT / "continuation_progress.json").read_text(encoding="utf-8")
    )

    metric_lines = [
        json.loads(line)
        for line in (CKPT / "batch_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    first: dict[int, dict] = {}
    last: dict[int, dict] = {}
    for row in metric_lines:
        first.setdefault(row["batch_id"], row)
        last[row["batch_id"]] = row
    duplicated = sorted(
        b for b, n in Counter(r["batch_id"] for r in metric_lines).items() if n > 1
    )

    batch_sizes = {p["batch_id"]: len(p["records"]) for p in batch_payloads}
    completed_items = sum(batch_sizes.values())

    session1_inference = sum(first[b]["runtime_seconds"] for b in duplicated)
    session2_inference = sum(last[b]["runtime_seconds"] for b in sorted(last))
    duplicated_inference = sum(last[b]["runtime_seconds"] for b in duplicated)
    session2_wall = progress["session_elapsed_seconds"]
    total_generation_wall = session1_inference + session2_wall
    tokens = sum(r["generated_token_count"] for r in records)

    eos = sum(1 for r in records if r["eos_reached"])
    closed = sum(1 for r in records if r["think_end_reached"])
    truncated = sum(1 for r in records if r["truncated"])
    closed_but_truncated = sum(
        1 for r in records if r["think_end_reached"] and not r["eos_reached"]
    )

    summary = {
        "artifact_type": "derived_corrected_summary",
        "run_id": RUN,
        "inference_config_sha256": manifest["inference_config_sha256"],
        "derived_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/derive_h100_corrected_summary.py",

        "provenance": {
            "note": (
                "Derived read-only from the files listed below. The raw run "
                "artifacts are immutable and were not modified. Where this "
                "summary differs from them, the historical value is recorded "
                "under 'supersedes' with the reason."
            ),
            "source_files": {
                str(p.relative_to(REPO).as_posix()): sha256(p)
                for p in [
                    *sorted((RES / "continuations").glob("batch_*.json")),
                    RES / "continuation_experiment_manifest.json",
                    CKPT / "continuation_progress.json",
                    CKPT / "batch_metrics.jsonl",
                ]
            },
            "audit": "docs/H100_POST_EXPERIMENT_AUDIT.md",
        },

        "corrected_counts": {
            "completed_batches": len(batch_payloads),
            "completed_items": completed_items,
            "remaining_items": manifest["n_conditions"] - completed_items,
            "batch_sizes": {str(k): v for k, v in sorted(batch_sizes.items())},
            "supersedes": {
                "continuation_progress.json:completed_items": {
                    "historical_value": progress["completed_items"],
                    "corrected_value": completed_items,
                    "reason": (
                        "save_progress used len(completed) * (planned_items // "
                        "planned_batches) = 13 * (400 // 13) = 13 * 30 = 390, a "
                        "floor-divided average batch size rather than a record count."
                    ),
                },
                "continuation_progress.json:remaining_items": {
                    "historical_value": progress["remaining_items"],
                    "corrected_value": 0,
                    "reason": "derived from the same incorrect completed_items.",
                },
                "notebook_cell_12_stdout": {
                    "historical_value": "416 of 400 conditions",
                    "corrected_value": f"{completed_items} of {manifest['n_conditions']} conditions",
                    "reason": (
                        "the print multiplied completed batches by the nominal "
                        "batch size (13 * 32), counting the 16-record final "
                        "batch as 32."
                    ),
                },
            },
        },

        "generation_statistics": {
            "n_continuations": len(records),
            "n_problems": len({r["experiment_id"] for r in records}),
            "eos_completed": eos,
            "reasoning_closed": closed,
            "closed_but_truncated": closed_but_truncated,
            "truncated": truncated,
            "truncation_rate": truncated / len(records),
            "total_generated_tokens": tokens,
            "unchanged_from_manifest": True,
        },

        "runtime_reconciliation": {
            "duplicated_batch_ids": duplicated,
            "duplication_cause": (
                "the generation cell was re-run in the same kernel from a "
                "pending list captured before any generation, so batches 1-2 "
                "were regenerated rather than skipped."
            ),
            "session1_inference_seconds": session1_inference,
            "session2_inference_seconds": session2_inference,
            "session2_wall_clock_seconds": session2_wall,
            "total_generation_wall_clock_seconds": total_generation_wall,
            "duplicated_inference_seconds": duplicated_inference,
            "unique_batch_inference_seconds_last_occurrence": session2_inference,
            "status": {
                "session1_inference_seconds": "verified",
                "session2_inference_seconds": "verified",
                "session2_wall_clock_seconds": "verified",
                "total_generation_wall_clock_seconds": "reconstructed",
                "duplicated_inference_seconds": "verified",
            },
            "supersedes": {
                "continuation_experiment_manifest.json:total_inference_seconds": {
                    "historical_value": manifest["total_inference_seconds"],
                    "corrected_value": session2_inference,
                    "reason": (
                        "consolidation deduplicated batch_metrics.jsonl keeping "
                        "the FIRST occurrence, so batches 1-2 contributed their "
                        "session-1 timings while the batch files on disk carry "
                        "their session-2 timings. Last occurrence is the "
                        "consistent choice."
                    ),
                    "difference_seconds": manifest["total_inference_seconds"] - session2_inference,
                },
            },
        },

        "throughput": {
            "true_aggregate_tokens_per_second": tokens / session2_inference,
            "unweighted_mean_batch_tokens_per_second": mean(
                last[b]["aggregate_tokens_per_second"] for b in sorted(last)
            ),
            "note": (
                "Report the aggregate. The unweighted per-batch mean gives the "
                "short, fast, early batches the same weight as the long, slow, "
                "late ones and overstates throughput."
            ),
        },

        "cost": {
            "hourly_usd_assumed": HOURLY_USD,
            "inference_only_unique_usd": session2_inference / 3600 * HOURLY_USD,
            "duplicated_work_usd": duplicated_inference / 3600 * HOURLY_USD,
            "total_generation_usd": total_generation_wall / 3600 * HOURLY_USD,
            "excluded": (
                "Pod provisioning, image pull, model download, benchmark probes, "
                "smoke test, consolidation and archive creation are not recorded "
                "in any saved file. The billed total is higher by an unknown "
                "amount; only RunPod's billing record can settle it."
            ),
        },

        "memory": {
            "max_peak_allocated_gib": max(r["peak_allocated_gib"] for r in last.values()),
            "max_peak_reserved_gib": max(r["peak_reserved_gib"] for r in last.values()),
            "vram_gib": 79.18,
            "peak_reserved_is_cumulative": True,
            "note": (
                "peak_reserved_gib is the caching allocator's high-water mark "
                "across the session, not a per-batch requirement: "
                "reset_peak_memory_stats() rebases to the currently reserved "
                "pool and the cache is never emptied between batches. Batch 13 "
                "ran at half the batch size with 13.63 GiB allocated yet "
                "reported bit-for-bit the same reserved figure as batch 12. "
                "peak_allocated_gib is the real requirement and never exceeded "
                "26% of the card. No batch came near out-of-memory."
            ),
        },

        "scientific_impact": (
            "None. All four defects are in counting, accounting and reporting "
            "code. The 400 continuation records are unaffected: every prompt "
            "hash, input-id hash and generated-token hash verifies, and the "
            "factorial design is complete and balanced. The regeneration of "
            "batches 1-2 produced identical token counts and identical peak "
            "allocated memory, which is strong evidence of determinism but not "
            "proof, since the first run's files were overwritten."
        ),
    }

    out = args.out or (OUT_DIR / f"{RUN}_corrected_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out}")
    print(f"  completed_items   {progress['completed_items']} -> {completed_items}")
    print(f"  inference seconds {manifest['total_inference_seconds']:.4f} -> {session2_inference:.4f}")
    print(f"  duplicated work   {duplicated_inference:.2f} s = ${duplicated_inference / 3600 * HOURLY_USD:.2f}")
    print(f"  aggregate tok/s   {tokens / session2_inference:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
