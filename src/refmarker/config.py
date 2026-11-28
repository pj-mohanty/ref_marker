"""
Run configuration: freezing, fingerprinting and documented deviations.

The H100 continuation run gets its own configuration object and its own
fingerprint. The fingerprint is a SHA-256 over the canonical JSON of the
configuration *excluding* the fingerprint field itself, which is how Notebook
04 derived ``193181c4ef76...``. Every checkpoint carries the fingerprint, so a
T4 batch and an H100 batch can never be mistaken for one another or merged.

Any difference from the original T4 configuration has to be listed explicitly
in ``deviations``; the configuration refuses to serialise a silent change to
the model, dataset, prompts, decoding strategy or generation budget.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Fields that are allowed to differ between the T4 and H100 runs without being
# declared a scientific deviation: they describe the machine, not the design.
HARDWARE_FIELDS = {"hardware", "software", "generation.batch_size", "run_id",
                   "inference_config_sha256", "created_utc", "notes", "deviations",
                   "likelihood", "checkpointing", "selection_rationale",
                   "benchmark_outputs_policy", "limitations", "batch_size_selection"}

# Fields that must be identical to the T4 run or the experiment is not the
# same experiment.
INVARIANT_FIELDS = (
    "model_id",
    "model_revision",
    "dataset_id",
    "dataset_revision",
    "seed",
    "prompt_version",
    "protocol_version",
    "experiment_version",
)

INVARIANT_GENERATION_FIELDS = (
    "max_new_tokens",
    "do_sample",
    "num_beams",
    "stop_on_eos",
    "stop_on_think_end",
    "padding_side",
)

INVARIANT_QUANTIZATION_FIELDS = (
    "bnb_4bit_quant_type",
    "bnb_4bit_use_double_quant",
    "bnb_4bit_compute_dtype",
    "load_in_4bit",
)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(config: dict) -> str:
    """SHA-256 over the configuration, excluding the fingerprint and run id."""
    body = {k: v for k, v in config.items()
            if k not in ("inference_config_sha256", "run_id", "created_utc")}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


@dataclass
class Deviation:
    """A declared, documented difference from the original T4 run."""

    field_name: str
    t4_value: Any
    new_value: Any
    reason: str
    scientific_impact: str

    def to_dict(self) -> dict:
        return {
            "field": self.field_name,
            "t4_value": self.t4_value,
            "new_value": self.new_value,
            "reason": self.reason,
            "scientific_impact": self.scientific_impact,
        }


@dataclass
class RunConfig:
    """A frozen configuration for one inference run."""

    experiment_version: str
    protocol_version: str
    prompt_version: str
    model_id: str
    model_revision: str
    dataset_id: str
    dataset_revision: str
    seed: int
    hardware: dict
    software: dict
    model_configuration: dict
    generation: dict
    input_hashes: dict
    run_label: str = "h100"
    deviations: list[Deviation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    batch_size_selection: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "inference_version": "inference_v1",
            "experiment_version": self.experiment_version,
            "protocol_version": self.protocol_version,
            "prompt_version": self.prompt_version,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "seed": self.seed,
            "hardware": self.hardware,
            "software": self.software,
            "model_configuration": self.model_configuration,
            "generation": self.generation,
            "input_hashes": self.input_hashes,
            "batch_size_selection": self.batch_size_selection,
            "deviations": [d.to_dict() for d in self.deviations],
            "notes": self.notes,
            "limitations": self.limitations,
        }
        payload["inference_config_sha256"] = fingerprint(payload)
        payload["run_id"] = f"{self.run_label}_{payload['inference_config_sha256'][:12]}"
        payload["created_utc"] = datetime.now(timezone.utc).isoformat()
        return payload

    @property
    def sha256(self) -> str:
        return self.to_dict()["inference_config_sha256"]

    @property
    def run_id(self) -> str:
        return self.to_dict()["run_id"]


def compare_with_t4(new_config: dict, t4_config: dict) -> tuple[list[str], list[str]]:
    """
    Compare a new configuration against the original T4 configuration.

    Returns ``(undeclared_changes, declared_changes)``. Any entry in the first
    list is a silent change to the experiment and must stop the run.
    """
    declared = {d["field"] for d in new_config.get("deviations", [])}
    undeclared, noted = [], []

    for key in INVARIANT_FIELDS:
        if key in t4_config and new_config.get(key) != t4_config.get(key):
            msg = f"{key}: {t4_config.get(key)!r} -> {new_config.get(key)!r}"
            (noted if key in declared else undeclared).append(msg)

    t4_gen = t4_config.get("generation", {})
    new_gen = new_config.get("generation", {})
    for key in INVARIANT_GENERATION_FIELDS:
        if key in t4_gen and new_gen.get(key) != t4_gen.get(key):
            msg = f"generation.{key}: {t4_gen.get(key)!r} -> {new_gen.get(key)!r}"
            (noted if f"generation.{key}" in declared else undeclared).append(msg)

    t4_q = t4_config.get("model_configuration", {}).get("quantization", {})
    new_q = new_config.get("model_configuration", {}).get("quantization", {})
    for key in INVARIANT_QUANTIZATION_FIELDS:
        if key in t4_q:
            a, b = t4_q.get(key), new_q.get(key)
            if str(a).lower() != str(b).lower():
                msg = f"quantization.{key}: {a!r} -> {b!r}"
                (noted if f"quantization.{key}" in declared else undeclared).append(msg)

    t4_hashes = t4_config.get("input_hashes", {})
    new_hashes = new_config.get("input_hashes", {})
    for key, value in t4_hashes.items():
        if key in new_hashes and new_hashes[key] != value:
            undeclared.append(f"input_hashes.{key} CHANGED -- frozen input differs")

    return undeclared, noted


def save_config(config: dict, path: Path) -> Path:
    from .checkpoints import atomic_write_json

    return atomic_write_json(path, config)


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
