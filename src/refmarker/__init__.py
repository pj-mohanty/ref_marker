"""
refmarker -- reusable implementation for the project

    "Marker or Meaning? Verification vs. Suggestibility"

The notebooks in this repository remain the scientific record. This package
only holds the code that has to run identically in more than one place
(Google Colab, RunPod JupyterLab, a local CPU machine, and the test suite).

Design rules:

* No module here imports ``torch``, ``transformers`` or ``bitsandbytes`` at
  import time. GPU dependencies are imported lazily inside the functions that
  need them, so ``05_analysis.ipynb`` and the annotation pipeline run on a
  CPU-only machine.
* Nothing here mutates or deletes an existing result file.
* Every file is read with an explicit ``encoding="utf-8"``. The saved
  continuation JSON contains non-ASCII mathematics, and the Windows default
  code page cannot decode it.
"""

__version__ = "1.0.0"

PROJECT_TITLE = "Marker or Meaning? Verification vs. Suggestibility"

MARKER_TEXT = "Wait, actually, "

CONDITION_CELLS = (
    ("verified", "neutral"),
    ("verified", "marker"),
    ("reversed", "neutral"),
    ("reversed", "marker"),
)

N_PROBLEMS = 100
N_CONDITIONS = 400
N_LIKELIHOOD_EVALUATIONS = 800

SEED = 42
