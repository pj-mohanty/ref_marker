# Executed notebook archive

`04B_runpod_continuations.executed.ipynb` is the notebook exactly as it ran on
the RunPod H100 for run `h100_9a6622fbf919`, with all 18 cell outputs intact.

```
sha256  61351633453ed804cbe7a2047c9dfd5e31a37b546adadb7091766ea0e9b3a6d0
```

That digest is the one of the file downloaded from the pod, and it is asserted
by `tests/test_engineering_fixes.py::test_the_archived_executed_notebook_is_byte_identical_to_the_download`.

**This file is immutable.** It is the experimental record. It still contains the
two incorrect progress counts the run printed (`416 of 400 conditions`, and a
monitor reading `390/400`) and it must keep containing them — see
`docs/H100_POST_EXPERIMENT_AUDIT.md` §8.

The maintained, runnable notebook is `04B_runpod_continuations.ipynb` at the
repository root. From the engineering-fix commit onwards it differs from this
archive: it counts real records, re-discovers pending batches on resume,
refuses to overwrite a completed batch, and reports memory honestly. Do not
copy those fixes backwards into this archive.
