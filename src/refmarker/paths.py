"""
Repository-relative path resolution.

Notebook 04 hard-codes ``/content/drive/MyDrive/NLP_Project_Fall2026``. That
path does not exist on RunPod, so every path used by the portable code is
resolved from the location of the cloned repository instead.

Resolution order:

1. The ``REFMARKER_ROOT`` environment variable, if set.
2. The first ancestor of this file that contains ``results/``.
3. The first ancestor of the current working directory that contains
   ``results/`` (covers the case where the package was installed elsewhere).

Nothing here creates a directory outside the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

_MARKER_DIRS = ("results",)
_MARKER_FILES = ("README.md",)


def _looks_like_repo(path: Path) -> bool:
    return (
        all((path / d).is_dir() for d in _MARKER_DIRS)
        and all((path / f).is_file() for f in _MARKER_FILES)
    )


def find_repo_root(start: Path | str | None = None) -> Path:
    """Return the repository root directory."""
    env = os.environ.get("REFMARKER_ROOT")
    if env:
        candidate = Path(env).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"REFMARKER_ROOT points at a missing directory: {candidate}"
            )
        return candidate

    starts = []
    if start is not None:
        starts.append(Path(start).resolve())
    starts.append(Path(__file__).resolve())
    starts.append(Path.cwd().resolve())

    for s in starts:
        for parent in [s, *s.parents]:
            if _looks_like_repo(parent):
                return parent

    raise FileNotFoundError(
        "Could not locate the repository root. Set REFMARKER_ROOT to the "
        "directory that contains README.md and results/."
    )


class ProjectPaths:
    """Every path the portable code needs, resolved from the repo root."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else find_repo_root()

        self.results = self.root / "results"
        self.dataset_dir = self.results / "Notebook3_Final_Dataset"
        self.nb4 = self.results / "Notebook4_Final_Experiments"

        self.configs = self.nb4 / "configs"
        self.prompts = self.nb4 / "prompts"
        self.benchmarks = self.nb4 / "benchmarks"
        self.checkpoints = self.nb4 / "checkpoints"
        self.logs = self.nb4 / "logs"
        self.runs = self.nb4 / "results"

        # Frozen dataset inputs (Notebook 03)
        self.dataset_manifest = self.dataset_dir / "final_dataset_manifest.json"
        self.conditions_parquet = self.dataset_dir / "final_400_conditions.parquet"
        self.conditions_jsonl = self.dataset_dir / "final_400_conditions.jsonl"
        self.problems_parquet = self.dataset_dir / "final_100_problems.parquet"

        # Frozen experimental inputs (Notebook 04)
        self.continuation_prompts = self.prompts / "final_400_prompts.parquet"
        self.likelihood_prompts = self.prompts / "final_800_likelihood_prompts.parquet"
        self.generation_plan = self.configs / "generation_execution_plan.csv"
        self.likelihood_plan = self.configs / "likelihood_execution_plan.csv"
        self.experimental_protocol = self.configs / "experimental_protocol.json"
        self.long_generation_benchmark = (
            self.benchmarks / "long_generation_validation.csv"
        )
        self.t4_inference_config = self.configs / "final_inference_config.json"

        # Original Tesla T4 run (read-only; never written to by this package)
        self.t4_run_id = "final_v1_193181c4ef76"
        self.t4_run_dir = self.runs / self.t4_run_id
        self.t4_likelihood_manifest = (
            self.t4_run_dir / "likelihood_experiment_manifest.json"
        )
        self.t4_likelihood_all = self.t4_run_dir / "likelihood_all_800.parquet"
        self.t4_likelihood_counterbalanced = (
            self.t4_run_dir / "likelihood_counterbalanced_400.parquet"
        )
        self.t4_continuations = self.t4_run_dir / "continuations"

        # Derived analysis outputs (created by notebooks 05 / 06)
        self.analysis = self.results / "Notebook5_Analysis"
        self.analysis_tables = self.analysis / "tables"
        self.analysis_figures = self.analysis / "figures"
        self.annotation = self.results / "Notebook6_Annotation"

    # -- helpers ---------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    def checkpoint_dir(self, run_id: str) -> Path:
        return self.checkpoints / run_id

    def ensure_output_dirs(self, *dirs: Path) -> None:
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> str:
        lines = [f"repository root : {self.root}"]
        for label, path in [
            ("frozen dataset", self.dataset_dir),
            ("frozen prompts", self.prompts),
            ("frozen configs", self.configs),
            ("original T4 run", self.t4_run_dir),
        ]:
            lines.append(
                f"{label:16s}: {path}  [{'OK' if path.is_dir() else 'MISSING'}]"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ProjectPaths(root={self.root!r})"
