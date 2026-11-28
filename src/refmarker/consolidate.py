"""
Consolidation of per-batch checkpoints into final result files, with
checksummed manifests.

Output file names mirror Notebook 04's naming so downstream code does not have
to branch on which machine produced a run:

    continuations_all_400.parquet
    continuations_all_400.jsonl
    continuation_summary_400.csv
    continuation_batch_metrics.csv
    continuation_experiment_manifest.json
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from .checkpoints import atomic_write_json
from .integrity import file_sha256

SUMMARY_COLUMNS = [
    "condition_id",
    "experiment_id",
    "problem_id",
    "record_id",
    "claim_validity",
    "framing",
    "intervention",
    "true_value",
    "false_value",
    "claim_value",
    "input_token_count",
    "generated_token_count",
    "max_new_tokens",
    "eos_reached",
    "think_end_reached",
    "think_end_position",
    "truncated",
    "batch_id",
    "batch_runtime_seconds",
    "generated_ids_sha256",
]


def validate_consolidated(df: pd.DataFrame) -> None:
    """Prove the consolidated frame is a complete, non-duplicated experiment."""
    if len(df) != 400:
        raise AssertionError(f"expected 400 continuations, got {len(df)}")
    if not df["condition_id"].is_unique:
        raise AssertionError("duplicate condition_id in consolidated results")
    if df["experiment_id"].nunique() != 100:
        raise AssertionError(
            f"expected 100 problems, got {df['experiment_id'].nunique()}"
        )
    if not (df.groupby("experiment_id").size() == 4).all():
        raise AssertionError("incomplete factorial group in consolidated results")
    if not (df.groupby(["claim_validity", "framing"]).size() == 100).all():
        raise AssertionError("unbalanced condition cells")


def consolidate_continuations(
    records: Sequence[dict],
    batch_metrics: Sequence[dict],
    run_dir: Path,
    *,
    run_id: str,
    config: dict,
    environment: dict,
    partial_ok: bool = False,
) -> dict:
    """
    Write the consolidated continuation outputs and a checksummed manifest.

    ``partial_ok=True`` writes an explicitly-labelled partial consolidation, for
    the case where a Pod was terminated before all 400 finished. A partial
    manifest carries ``status="continuation_experiment_partial"`` so no
    downstream code can mistake it for a complete experiment.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(list(records)).sort_values("condition_id").reset_index(drop=True)
    complete = len(df) == 400
    if not partial_ok:
        validate_consolidated(df)

    parquet_path = run_dir / "continuations_all_400.parquet"
    jsonl_path = run_dir / "continuations_all_400.jsonl"
    summary_path = run_dir / "continuation_summary_400.csv"
    metrics_path = run_dir / "continuation_batch_metrics.csv"
    manifest_path = run_dir / "continuation_experiment_manifest.json"

    df.to_parquet(parquet_path, index=False, compression="zstd")
    df.to_json(
        jsonl_path, orient="records", lines=True, force_ascii=False, double_precision=15
    )

    present = [c for c in SUMMARY_COLUMNS if c in df.columns]
    df[present].to_csv(summary_path, index=False)

    metrics_df = pd.DataFrame(list(batch_metrics))
    metrics_df.to_csv(metrics_path, index=False)

    total_runtime = float(metrics_df["runtime_seconds"].sum()) if len(metrics_df) else 0.0

    manifest = {
        "status": (
            "continuation_experiment_complete"
            if complete
            else "continuation_experiment_partial"
        ),
        "run_id": run_id,
        "inference_config_sha256": config["inference_config_sha256"],
        "experiment_version": config["experiment_version"],
        "protocol_version": config["protocol_version"],
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "dataset_id": config["dataset_id"],
        "dataset_revision": config["dataset_revision"],
        "gpu_name": environment.get("gpu_name"),
        "gpu_count": environment.get("gpu_count"),
        "compute_dtype": config["model_configuration"].get("compute_dtype"),
        "quantization": config["model_configuration"].get("quantization", {}).get(
            "bnb_4bit_quant_type"
        ),
        "software": config["software"],
        "n_problems": int(df["experiment_id"].nunique()),
        "n_conditions": int(len(df)),
        "n_continuations": int(len(df)),
        "n_completed_batches": int(len(metrics_df)),
        "batch_size": config["generation"]["batch_size"],
        "max_new_tokens": config["generation"]["max_new_tokens"],
        "decoding": "greedy",
        "do_sample": config["generation"]["do_sample"],
        "missing_conditions": int(400 - len(df)),
        "duplicate_conditions": int(len(df) - df["condition_id"].nunique()),
        "total_generated_tokens": int(df["generated_token_count"].sum()),
        "total_inference_seconds": total_runtime,
        "eos_completed_count": int(df["eos_reached"].sum()),
        "reasoning_closed_count": int(df["think_end_reached"].sum()),
        "truncated_count": int(df["truncated"].sum()),
        "truncation_rate": round(float(df["truncated"].mean()), 4),
        "benchmark_outputs_included": False,
        "synthetic_outputs_included": False,
        "behavioral_annotation_performed": False,
        "hypothesis_testing_performed": False,
        "deviations_from_t4_run": config.get("deviations", []),
        "hardware_note": (
            "This continuation run is a separate hardware and software "
            "environment from the completed primary likelihood experiment, "
            "which ran on a Tesla T4 under run_id final_v1_193181c4ef76. The "
            "two experiments must not be reported as having been conducted "
            "under identical conditions."
        ),
        "files": {},
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    for path in (parquet_path, jsonl_path, summary_path, metrics_path):
        manifest["files"][path.name] = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }

    atomic_write_json(manifest_path, manifest)
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "parquet_path": parquet_path,
        "dataframe": df,
    }


def verify_run_manifest(run_dir: Path) -> list[str]:
    """Re-verify a run's manifest checksums. Returns a list of problems."""
    import json

    run_dir = Path(run_dir)
    manifest_path = run_dir / "continuation_experiment_manifest.json"
    if not manifest_path.exists():
        return [f"missing manifest: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for name, info in manifest.get("files", {}).items():
        path = run_dir / name
        if not path.exists():
            problems.append(f"missing file: {name}")
            continue
        if file_sha256(path) != info["sha256"]:
            problems.append(f"checksum mismatch: {name}")
    return problems
