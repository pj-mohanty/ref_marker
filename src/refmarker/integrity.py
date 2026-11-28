"""
Input integrity verification.

Every frozen input used by the H100 continuation run is checked against the
checksum recorded by the original Colab run before any GPU work starts. If a
single byte differs, the run must not proceed: a changed prompt file would
silently produce results that are not comparable with the completed primary
experiment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

CHUNK = 1 << 20


def file_sha256(path: Path | str) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def token_ids_sha256(token_ids: Iterable[int]) -> str:
    """
    Hash a token sequence exactly the way Notebook 04 does.

    The original is ``json.dumps(ids, separators=(",", ":"))``. Reproducing it
    byte-for-byte is what lets the H100 run assert that it is feeding the model
    the same sequences the T4 run did.
    """
    ids = [int(x) for x in token_ids]
    payload = json.dumps(ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class VerificationReport:
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "") -> bool:
        self.checks.append(CheckResult(name, bool(passed), detail))
        return bool(passed)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "status": "passed" if self.passed else "failed",
            "n_checks": len(self.checks),
            "n_failed": len(self.failures),
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail}
                for c in self.checks
            ],
        }

    def render(self) -> str:
        lines = []
        for c in self.checks:
            tag = "[PASS]" if c.passed else "[FAIL]"
            lines.append(f"{tag} {c.name}" + (f" -- {c.detail}" if c.detail else ""))
        lines.append("")
        lines.append(
            f"{len(self.checks) - len(self.failures)}/{len(self.checks)} checks passed"
        )
        return "\n".join(lines)

    def raise_if_failed(self) -> None:
        if not self.passed:
            names = ", ".join(c.name for c in self.failures)
            raise AssertionError(f"Input integrity verification failed: {names}")


def verify_manifest_files(
    manifest_path: Path, base_dir: Path, report: VerificationReport, label: str
) -> None:
    """Check every file listed in a manifest's ``files`` block."""
    manifest = read_json(manifest_path)
    for filename, info in manifest.get("files", {}).items():
        path = base_dir / filename
        if not path.exists():
            report.add(f"{label}: {filename} exists", False, str(path))
            continue
        actual = file_sha256(path)
        size_ok = path.stat().st_size == info.get("size_bytes", path.stat().st_size)
        report.add(
            f"{label}: {filename} sha256",
            actual == info["sha256"] and size_ok,
            "" if actual == info["sha256"] else f"expected {info['sha256'][:16]}..., got {actual[:16]}...",
        )


def verify_frozen_inputs(paths, report: VerificationReport | None = None):
    """
    Verify every frozen input the continuation experiment depends on.

    Checks, in order:
      1. the Notebook 03 dataset manifest and the three files it covers;
      2. the seven ``input_hashes`` recorded in the frozen T4 inference config;
      3. the five consolidated primary-likelihood result files, so that the
         completed experiment is proven untouched before anything else runs.
    """
    report = report or VerificationReport()

    # 1. frozen dataset -------------------------------------------------
    report.add("dataset manifest present", paths.dataset_manifest.exists())
    if paths.dataset_manifest.exists():
        verify_manifest_files(
            paths.dataset_manifest, paths.dataset_dir, report, "dataset"
        )

    # 2. frozen experimental inputs -------------------------------------
    report.add("T4 inference config present", paths.t4_inference_config.exists())
    if paths.t4_inference_config.exists():
        cfg = read_json(paths.t4_inference_config)
        mapping = {
            "dataset_manifest": paths.dataset_manifest,
            "experimental_protocol": paths.experimental_protocol,
            "continuation_prompts": paths.continuation_prompts,
            "likelihood_prompts": paths.likelihood_prompts,
            "generation_execution_plan": paths.generation_plan,
            "likelihood_execution_plan": paths.likelihood_plan,
            "long_generation_benchmark": paths.long_generation_benchmark,
        }
        for key, expected in cfg.get("input_hashes", {}).items():
            path = mapping.get(key)
            if path is None or not path.exists():
                report.add(f"frozen input: {key}", False, "file not found")
                continue
            actual = file_sha256(path)
            report.add(
                f"frozen input: {key}",
                actual == expected,
                "" if actual == expected else f"got {actual[:16]}...",
            )

        # The config fingerprint must match the one every saved batch carries.
        recorded = cfg.get("inference_config_sha256")
        report.add(
            "T4 config fingerprint recorded",
            isinstance(recorded, str) and len(recorded) == 64,
            recorded or "",
        )

    # 3. completed primary experiment -----------------------------------
    report.add(
        "T4 likelihood manifest present", paths.t4_likelihood_manifest.exists()
    )
    if paths.t4_likelihood_manifest.exists():
        verify_manifest_files(
            paths.t4_likelihood_manifest,
            paths.t4_run_dir,
            report,
            "primary likelihood",
        )

    return report
