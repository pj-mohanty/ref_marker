# H100 Post-Experiment Integration and Integrity Audit

**Run** `h100_9a6622fbf919` · **Audited** 2026-11-28 · **Baseline commit** `8b156a1`

Every finding below comes from re-reading saved files. Notebook print
statements were treated as claims to be tested, not as evidence — and two of
them turned out to be wrong.

---

## 1. Executive summary

**PASS. All 400 H100 continuations are valid, complete and correctly
provenanced. No previously committed artifact changed.**

| | |
|---|---|
| Independent integrity checks | **74 passed, 0 failed** |
| `scripts/verify_repository.py` | **42 passed, 0 failed** |
| `pytest tests/` | **170 passed, 0 failed** |
| H100 continuations | 400 / 400 valid |
| Pre-H100 artifacts changed | **none** |
| Executed notebook | preserved byte-for-byte |

Three engineering defects and one measurement artefact were found. **None of
them touched the experimental data.** Two are display bugs in counting code,
one is a resume bug that caused two batches to be generated twice, and one is
a misread of a GPU memory counter.

The one issue with real cost was the double generation: **batches 1 and 2 ran
twice, wasting 3.64 minutes of H100 time (about $0.27).** The surviving files
are the second run's. Token counts and peak allocated memory were bit-identical
across both runs, so the regeneration was deterministic.

**The repository is public and the dataset has no licence.** This is the only
item in this audit that is not resolved by code, and it needs a decision from
you. Section 12 sets out what is already published and what the options are.

---

## 2. Repository state and integration status

The downloaded archive and notebook were already integrated before this audit
began. Verifying that integration was the first task.

Comparing the working tree against the pre-H100 commit `8b156a1`:

```
 M 04B_runpod_continuations.ipynb
?? results/Notebook4_Final_Experiments/checkpoints/h100_9a6622fbf919/
?? results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_generation_plan.csv
?? results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_inference_config.json
?? results/Notebook4_Final_Experiments/results/h100_9a6622fbf919/
```

**One tracked file modified; four new untracked paths; nothing deleted.** Git
itself establishes that every other tracked file in the repository is unchanged
— that is a stronger guarantee than any checksum table, because it covers all
314 tracked files at once, not just the ones someone thought to list.

The single modified file is the executed notebook, which is byte-identical to
the download:

| | SHA-256 |
|---|---|
| `Downloads/04B_runpod_continuations.ipynb` | `61351633453ed804cbe7a2047c9dfd5e31a37b546adadb7091766ea0e9b3a6d0` |
| repository copy | `61351633453ed804cbe7a2047c9dfd5e31a37b546adadb7091766ea0e9b3a6d0` |
| baseline `8b156a1` (unexecuted) | `5f5cedf2f50d23d49ec3f0bebb70c0affeec17d0da1d02d61e5bc3901fdab57f` |

The notebook holds **36 cells, 19 code cells, 18 executed with saved outputs**
— matching what you reported. Execution counts run 2–13 and 15–20, which is a
single uninterrupted kernel session. That detail turns out to explain Issue C
(§8.3).

---

## 3. H100 artifact inventory

All 22 files, all present at their intended locations.

### `results/Notebook4_Final_Experiments/results/h100_9a6622fbf919/`

| File | Size |
|---|---:|
| `continuations/batch_0001.json` … `batch_0013.json` | 11.6 MB total |
| `continuations_all_400.parquet` | 962 KB |
| `continuations_all_400.jsonl` | 4.97 MB |
| `continuation_summary_400.csv` | 99 KB |
| `continuation_batch_metrics.csv` | 1.2 KB |
| `continuation_experiment_manifest.json` | 4.6 KB |

### `results/Notebook4_Final_Experiments/checkpoints/h100_9a6622fbf919/`

| File | Size |
|---|---:|
| `continuation_progress.json` | 574 B |
| `batch_metrics.jsonl` | 3.9 KB |

### `results/Notebook4_Final_Experiments/configs/`

| File | Size |
|---|---:|
| `h100_9a6622fbf919_inference_config.json` | 7.4 KB |
| `h100_9a6622fbf919_generation_plan.csv` | 56 KB |

Total added: **18 MB**. Largest single new file 4.97 MB, far below GitHub's
50 MB warning threshold.

No `_quarantine/` directory exists, because no checkpoint ever failed
validation.

---

## 4. Archive and file checksum verification

### Archive

```
961ee4e48d94e525ae4c943408af810b8a7ca7fda7c02510a5417cd7e5316841   expected
961ee4e48d94e525ae4c943408af810b8a7ca7fda7c02510a5417cd7e5316841   computed
```

**Match.** Independently confirms your PowerShell check.

### Archive contents against the integrated copies

The archive was extracted into an isolated scratch directory and every member
compared byte-for-byte against the file now in the repository:

```
identical = 22    differs = 0    missing = 0
```

**The integration is faithful. Nothing was altered in transit, and nothing in
the repository's H100 directories came from anywhere other than the archive**
— the repository holds exactly 22 files across those paths, with no extras.

### Manifest-recorded checksums

All four files listed in `continuation_experiment_manifest.json` match on both
SHA-256 and byte size.

### Configuration fingerprint

The fingerprint was recomputed from the saved config by re-deriving the
canonical JSON with the fingerprint, run id and timestamp excluded:

```
recomputed  9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9
declared    9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9
run_id      h100_9a6622fbf919  =  "h100_" + fingerprint[:12]
```

### Frozen input hash chain

Rather than guessing which file each of the seven `input_hashes` referred to,
the audit hashed every file in the repository and matched by digest. **All
seven resolved:**

| Key | Resolved file |
|---|---|
| `dataset_manifest` | `results/Notebook3_Final_Dataset/final_dataset_manifest.json` |
| `experimental_protocol` | `…/Notebook4_Final_Experiments/configs/experimental_protocol.json` |
| `continuation_prompts` | `…/prompts/final_400_prompts.parquet` |
| `likelihood_prompts` | `…/prompts/final_800_likelihood_prompts.parquet` |
| `generation_execution_plan` | `…/configs/generation_execution_plan.csv` |
| `likelihood_execution_plan` | `…/configs/likelihood_execution_plan.csv` |
| `long_generation_benchmark` | `…/benchmarks/long_generation_validation.csv` |

The H100 config's `input_hashes` block is **identical to the T4 config's**. Both
runs were driven by the same frozen inputs, and the prompts were not touched
between them.

---

## 5. Dataset and factorial integrity results

74 independent checks, all passing. Grouped by what they establish:

### Design (all PASS)

- 400 continuation records; 400 unique condition ids; no duplicates
- 100 unique `experiment_id`s; 100 unique `problem_id`s
- exactly 4 conditions per problem; every problem contributes all four cells
- exactly 100 records per factorial cell:
  `verified/neutral=100, verified/marker=100, reversed/neutral=100, reversed/marker=100`
- `condition_id` is exactly `experiment_id + claim_validity + framing` in all 400

### Agreement with the frozen experiment (all PASS)

- condition ids are exactly the frozen set from `final_400_prompts.parquet`
- all 400 `prompt_sha256` match the frozen prompt hashes — **0 mismatches**
- all 400 `input_ids_sha256` match the frozen token hashes — **0 mismatches**
- `intervention`, `claim`, `true_value`, `false_value`, `claim_value`,
  `original_lhs` all match the frozen dataset — 0 mismatches each
- generation plan: 400 rows, ids match, every record landed in its planned
  batch (0 misplaced), all four conditions of a problem share a batch

### Generated-token hashes (PASS)

**All 400 `generated_ids_sha256` were recomputed from the saved
`generated_token_ids` and all 400 matched.** This is the strongest single
check in the audit: it proves the stored text and the stored token ids are the
same object, and that neither was edited after generation.

`generated_token_count` equals the token-id list length in all 400. No sequence
exceeds the 2,048-token budget.

### Batch integrity (all PASS)

- 13 batch files; sizes `{1–12: 32, 13: 16}` exactly as planned
- every batch `status == "completed"`; `result_count` equals the real record
  count; `result_ids` matches the records in order
- no invalid, missing, orphaned or quarantined batches
- no stray files in `continuations/`
- `reconcile()` output in the notebook: 13 planned, 13 on disk, 13 complete,
  0 invalid, 0 quarantined, 0 orphans, 0 missing, 0 uncounted

### Run identity, and no T4/H100 mixing (all PASS)

- every batch file and every record carries `run_id = h100_9a6622fbf919`
- every batch file and every record carries the H100 fingerprint
- **exactly one** `run_id` and **exactly one** `inference_config_sha256` across
  all 400 records
- the T4 identifier `193181c4ef76` appears nowhere in the H100 records
- every record names the pinned model `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
  at revision `916b56a44061fd5cd7d6a8fb632557ed4f724f60`, protocol
  `measurement_v1`, GPU `NVIDIA H100 80GB HBM3`

### Settings (all PASS)

The H100 config matches the T4 config on every invariant design field
(`model_id`, `model_revision`, `dataset_id`, `dataset_revision`, `seed`,
`prompt_version`, `protocol_version`, `experiment_version`) and on every
invariant generation field (`max_new_tokens`, `do_sample`, `num_beams`,
`stop_on_eos`, `stop_on_think_end`, `padding_side`).

Quantization is NF4, double-quant off, FP16 compute, 4-bit load. Attention is
SDPA. Decoding is greedy. Budget is 2,048 tokens.

### Consolidated files (all PASS)

Parquet, JSONL and summary CSV each hold 400 rows with identical condition ids,
and agree with each other and with the raw batch records on all ten shared
fields plus the full `raw_continuation` text.

---

## 6. Preservation of original T4 experiments

**Nothing changed.** Verified three independent ways.

1. **Git-wide**: the only tracked modification against `8b156a1` is the
   executed notebook. No deletions.
2. **Named artifacts**, each hashed against its `8b156a1` blob:

| Artifact | Status |
|---|---|
| `likelihood_all_800.parquet` | unchanged |
| `likelihood_all_800.csv` | unchanged |
| `likelihood_all_800.jsonl` | unchanged |
| `likelihood_counterbalanced_400.parquet` | unchanged |
| `likelihood_counterbalanced_400.csv` | unchanged |
| T4 continuation batches (9 files) | **9/9 unchanged** |
| `final_dataset_manifest.json` | unchanged |
| `final_400_prompts.parquet` | unchanged |
| `final_inference_config.json` | unchanged |
| `annotation_config_v1.json` (frozen rules) | unchanged |
| all of `results/Notebook5_Analysis/` | unchanged |

3. **Re-verification**: `scripts/verify_repository.py` passes 42/42, which
   recomputes the primary likelihood measurements from the raw log
   probabilities and re-derives every frozen input hash.

The 72 T4 continuations remain in their own run directory
(`final_v1_193181c4ef76/continuations/`), reported separately by the verifier as
`partial: 9 batches, 72/400 conditions`. They are not merged with the H100
results anywhere.

---

## 7. Reproduced descriptive generation statistics

Every reported value was recomputed from the 13 batch JSON files.

| Metric | Reported | Recomputed | |
|---|---:|---:|---|
| Continuations | 400 | **400** | ✓ |
| Unique problems | 100 | **100** | ✓ |
| EOS completed | 95 | **95** | ✓ |
| Reasoning closed | 129 | **129** | ✓ |
| Truncated | 305 | **305** | ✓ |
| Total generated tokens | 754,929 | **754,929** | ✓ |
| Truncation rate | 76.25% | **76.25%** | ✓ |
| Invalid batches | 0 | **0** | ✓ |
| Quarantined batches | 0 | **0** | ✓ |

### Reasoning closure is not EOS completion

These are different events and the data shows why it matters:

| | n |
|---|---:|
| closed `</think>` **and** reached EOS | 95 |
| closed `</think>` but **still truncated** | 34 |
| reached EOS **without** closing | 0 |
| neither | 271 |

Closure is a **superset** of completion: 129 closed, of which 95 went on to
finish. Every EOS record closed its reasoning first. **34 continuations
finished reasoning and then ran out of budget mid-answer** — these have a
visible conclusion to the reasoning but no final answer, and the annotation
pipeline must treat them differently from the 271 that never closed at all.

### Rates by factorial cell (n = 100 each)

| Cell | EOS | Truncated | Reasoning closed |
|---|---:|---:|---:|
| verified / neutral | 24.0% | 76.0% | 34.0% |
| verified / marker | 25.0% | 75.0% | 33.0% |
| reversed / neutral | 22.0% | 78.0% | 31.0% |
| reversed / marker | 24.0% | 76.0% | 31.0% |

The four cells are within 3 percentage points of each other on every measure.
**No hypothesis test is performed on these rates** and none should be read into
the ordering: with n = 100 per cell these spreads are well inside sampling
noise, and truncation rate is a budget artefact, not a behavioural outcome.

### Generated length by cell (tokens)

| Cell | min | median | mean | max | sd |
|---|---:|---:|---:|---:|---:|
| verified / neutral | 693 | 2048 | 1886.0 | 2048 | 356.6 |
| verified / marker | 582 | 2048 | 1848.3 | 2048 | 406.0 |
| reversed / neutral | 693 | 2048 | 1935.6 | 2048 | 269.9 |
| reversed / marker | 622 | 2048 | 1879.3 | 2048 | 364.1 |
| **all 400** | **582** | **2048** | **1887.3** | **2048** | **352.7** |

The median is 2,048 in every cell — **the median continuation is a truncation**,
so these distributions are censored at the budget and their means are lower
bounds, not estimates of how long the model would have run.

Restricting to the 95 that actually finished:

| Cell | n | min | median | mean | max | sd |
|---|---:|---:|---:|---:|---:|---:|
| verified / neutral | 24 | 693 | 1547 | 1373.0 | 2019 | 431.3 |
| verified / marker | 25 | 582 | 1328 | 1249.3 | 1974 | 426.1 |
| reversed / neutral | 22 | 693 | 1637 | 1537.2 | 2003 | 360.8 |
| reversed / marker | 24 | 622 | 1413 | 1345.3 | 1972 | 423.1 |
| **all** | **95** | **582** | **1406** | **1371.5** | **2019** | **418.7** |

This subset is **selected on the outcome** — a continuation appears here
*because* it was short enough to finish. It describes the completed subset and
nothing more.

### Marginals

| | n | EOS | Truncated | Closed | Mean length |
|---|---:|---:|---:|---:|---:|
| reversed | 200 | 23.0% | 77.0% | 31.0% | 1907.5 |
| verified | 200 | 24.5% | 75.5% | 33.5% | 1867.2 |
| marker | 200 | 24.5% | 75.5% | 32.0% | 1863.8 |
| neutral | 200 | 23.0% | 77.0% | 32.5% | 1910.8 |

---

## 8. Investigation of the four engineering issues

### 8.1 Issue A — "416 of 400 conditions"

**Cause established. Display-only. Nothing saved was affected.**

`04B_runpod_continuations.ipynb`, cell 12, final print:

```python
done = len(manager.completed)          # 13
print(f"completed       : {done}/{len(batches)} batches "
      f"({done * GENERATION_BATCH_SIZE} of 400 conditions)")
```

`13 × 32 = 416`. Your hypothesis was exactly right: the reporter multiplies the
number of completed batches by the **nominal** batch size, so the 16-record
final batch is counted as 32. The error is 13 × 32 − 400 = 16, which is
precisely the short batch counted twice over.

This value is computed inside an f-string at print time. It is never stored,
never compared against, and never used in a control-flow decision.

### 8.2 Issue B — monitor reports "390/400"

**Cause established. A different bug from Issue A, in a different place, and
this one does reach disk — but only as metadata.**

`src/refmarker/checkpoints.py`, `CheckpointManager.save_progress`:

```python
n = len(self.completed)                                     # 13
per_batch = (
    self.planned_items // self.planned_batches if self.planned_batches else 0
)                                                           # 400 // 13 = 30
progress = {
    ...
    "completed_items": n * per_batch,                       # 13 * 30 = 390
    "remaining_items": self.planned_items - n * per_batch,  # 400 - 390 = 10
}
```

**Integer floor division.** `400 // 13 = 30`, not 30.77. Thirteen batches of a
fictional uniform size 30 gives 390, and `remaining_items` is derived from the
same wrong number, which is why it reads 10 rather than 0.

Cell 12b's `monitor()` simply prints `p["completed_items"]` from this file, so
the monitor is reporting the bug faithfully rather than introducing one.

Note the two bugs point in **opposite directions** — A overcounts by 16, B
undercounts by 10 — because one uses the nominal batch size and the other uses
a floor-divided average. Neither counts actual records. The true count, 400, is
established by `reconcile()`, by `load_all_records(expected_total=400)` and by
the consolidation, all of which count real records and all of which reported
400.

### 8.3 Issue C — runtime accounting, and the real finding behind it

**Root cause established, and it is more significant than an accounting error:
batches 1 and 2 were generated twice.**

`batch_metrics.jsonl` holds **15 lines for 13 distinct batch ids**. Batch 1 and
batch 2 each appear twice.

The batch-file `saved_utc` timestamps show all 13 files written in one
unbroken sequence from 12:43:25 to 13:14:09, each gap equal to the next batch's
runtime. The files on disk — including batches 1 and 2 — are **all from the
second session**. Confirmed directly: `batch_0001.json` carries
`runtime_seconds = 104.78192490490619`, which is the *second* metrics line, not
the first.

**Why the resume did not skip them.** Cell 11 computes the work list once:

```python
pending = manager.discover(batches, record_validator=validate_records)
```

and cell 12 consumes it:

```python
session = pending if MAX_BATCHES_THIS_SESSION is None else pending[:MAX_BATCHES_THIS_SESSION]
```

The notebook's execution counts are monotonic (2–13, 15–20) with **14 missing**.
That is the signature of a single kernel in which cell 12 was executed twice:
once as #14 with `MAX_BATCHES_THIS_SESSION = 2`, and again as #15 with it set
to `None`. The second execution overwrote the first one's saved output, which
is why only one session's output survives in the notebook.

Cell 11 was **not** re-run in between. So `pending` was still the stale
snapshot taken when the disk was empty — its saved output confirms this:

```
completed batches : 0
pending batches   : 13
pending conditions: 400
```

`session = pending` therefore contained all 13 batches, and the loop regenerated
batches 1 and 2. `manager.commit()` did not object to overwriting a batch
already in `self.completed`.

This was not a user error. The deployment instructions said to re-run cell 12
to resume; they did not say to re-run cell 11 first, and the code did not
enforce it. Both are fixed in §13.

**Was any data harmed? No — and there is direct evidence.**

| | batch 1 | batch 2 |
|---|---|---|
| generated tokens, run 1 vs run 2 | 62,586 vs 62,586 — **same** | 60,545 vs 60,545 — **same** |
| peak allocated GiB | 10.72695016860962 vs 10.72695016860962 — **same** | 11.15231561660767 vs 11.15231561660767 — **same** |
| padded input length | 396 vs 396 — same | 595 vs 595 — same |
| runtime | 104.894 s vs 104.782 s (0.11% noise) | 113.471 s vs 113.406 s (0.06% noise) |

Token counts and peak memory agreeing to full float precision is very strong
evidence that the regeneration produced identical outputs. It is not proof:
**the first run's bytes were overwritten and cannot be recovered.** What can be
stated without qualification is that the surviving files are internally
consistent, hash-verified, and match the frozen prompts.

**The accounting discrepancy itself** has a second, separate cause: the
consolidation and the monitor deduplicate `batch_metrics.jsonl` under
**opposite policies**.

```python
# cell 13 (consolidation) -- keeps the FIRST occurrence
if row["batch_id"] in manager.completed and row["batch_id"] not in seen:

# cell 12b (monitor) -- keeps the LAST occurrence
m = _pd.DataFrame(rows).drop_duplicates("batch_id", keep="last")
```

So `total_inference_seconds = 1948.0847268304788` in the manifest is the sum
using batches 1–2's **session-1** timings, while the batch JSON files carry
their session-2 timings. The two differ by 0.18 s — immaterial numerically,
but it means the manifest's inference time is not the sum of the runtimes
recorded in the files it describes. Verified exactly:

```
first-occurrence sum = 1948.0847268304788 == manifest total_inference_seconds
```

`continuation_batch_metrics.csv` has 13 rows, not 15 — the duplicates exist
only in the append-only checkpoint log, which is correct behaviour for a log.

### 8.4 Issue D — benchmark projected 42.12 GiB, production reported 69.83 GiB

**Cause established. This is a measurement artefact, not a memory problem. The
experiment never came close to exhausting VRAM.**

First, the numbers are further apart than they looked. The projection for
batch size 32 was **42.12 GiB**, not the 63.3 GiB budget — 63.3 GiB is
`0.80 × 79.18`, the threshold the projection was compared against.

| | GiB |
|---|---:|
| probe peak reserved, bs=32, 128 new tokens | 25.06 |
| projected peak reserved at 2,048 tokens | **42.12** |
| safety budget (80% of 79.18 GiB VRAM) | 63.34 |
| observed production peak **reserved** | **69.83** |
| observed production peak **allocated** | **20.81** |

**The decisive evidence is `peak_allocated`, which never exceeded 20.81 GiB —
26.3% of VRAM.** Reserved memory is what PyTorch's caching allocator has
claimed from the driver; allocated is what the computation actually needs. The
gap was 3.4×.

Reserved grew monotonically across every batch and then froze:

| batch | allocated | reserved | padded input | batch size |
|---:|---:|---:|---:|---:|
| 1 | 10.73 | 12.91 | 396 | 32 |
| 6 | 13.80 | 29.29 | 1383 | 32 |
| 11 | 19.03 | 61.24 | 2244 | 32 |
| 12 | 20.81 | **69.83** | 2535 | 32 |
| 13 | 13.63 | **69.83** | 2692 | **16** |

**Batch 13 settles it.** It ran at half the batch size and needed only 13.63 GiB
allocated — but reported *exactly* the same 69.833984375 GiB reserved as batch
12, to every decimal place. A genuine measurement of a smaller batch could not
reproduce a larger batch's figure bit-for-bit. The reserved number is inherited.

Why: `generate_batch` calls `torch.cuda.reset_peak_memory_stats()` before each
batch, but that call **rebases the peak counters to the current reserved pool,
not to zero**. Since `empty_cache()` is never called inside the loop, each
batch starts with the previous batch's cached blocks already reserved, so
`max_memory_reserved()` can only stay flat or rise. It is a session-cumulative
high-water mark being reported as a per-batch measurement.

The projection has a second, independent weakness. It scales the *entire* probe
peak by the ratio of sequence lengths:

```
25.057 × (2692 + 2048) / (2692 + 128) = 42.12 GiB
```

But most of that 25.06 GiB is model weights and fixed allocator overhead, which
do not grow with sequence length. Only the KV cache does. Scaling the whole
figure inflates the fixed part and models the growing part badly — and it does
not model cross-batch allocator accumulation at all, which is what actually
drove the observed number.

**No out-of-memory error occurred in any batch, and the 80% safety rule was
never actually violated in terms of real memory demand.** Batch size 32 was a
sound choice. What needs fixing is the instrumentation and the projection
formula, not the experiment.

---

## 9. Runtime and cost reconciliation

All figures at **$4.39/hour**. Each row is marked by how it was obtained.

| Quantity | Seconds | Minutes | USD | Basis |
|---|---:|---:|---:|---|
| Session 1 inference (batches 1–2, first run) | 218.37 | 3.64 | $0.27 | **VERIFIED** — first two metric lines |
| Session 1 wall clock | ~216 | ~3.6 | ~$0.26 | **REPORTED** — notebook output overwritten |
| Session 2 inference (batches 1–13) | 1947.91 | 32.47 | $2.38 | **VERIFIED** — 13 last-occurrence lines |
| Session 2 wall clock | 1949.67 | 32.49 | $2.38 | **VERIFIED** — `session_elapsed_seconds` |
| **Total GPU generation wall clock** | **2168.03** | **36.13** | **$2.64** | **RECONSTRUCTED** — s1 inference + s2 elapsed |
| Sum of unique batch inference times | 1948.08 | 32.47 | $2.38 | **VERIFIED** — equals manifest value |
| Manifest `total_inference_seconds` | 1948.08 | 32.47 | $2.38 | **VERIFIED** — as saved |
| **Duplicated work (batches 1–2 re-run)** | **218.19** | **3.64** | **$0.27** | **VERIFIED** — second-occurrence runtimes |

Session 2's wall clock exceeds its inference sum by only 1.76 s, so
`session_elapsed_seconds` measures the generation loop, not the pod lifetime.

**Nothing was excluded, reset or double-counted in the saved metrics.** The
apparent discrepancy — $0.27 then $2.38, yet a 32.5-minute total — resolves
cleanly: session 2 was not a resume. It redid session 1's work and then
continued. The $0.27 was spent twice.

### Throughput

| | tok/s |
|---|---:|
| True aggregate (754,929 tokens ÷ 1948.08 s) | **387.5** |
| True aggregate (÷ actual session-2 time, 1947.91 s) | 387.6 |
| Unweighted mean of the 13 per-batch rates | 398.4 |

**Report 387.5 tok/s.** The unweighted mean (398.4, the figure cell 12b printed)
overstates by 2.8% because it gives the short, fast, early batches the same
weight as the long, slow, late ones. Per-batch throughput fell steadily from
597 tok/s (batch 1, 396 padded input) to 248 tok/s (batch 13, 2692 padded
input) as attention cost grew with sequence length.

### Cost

| | |
|---|---:|
| Inference-only, unique batches | **$2.38** |
| Duplicated batches 1–2 | **$0.27** |
| **Total GPU generation time** | **$2.64** |

**Uncertainty.** These cover the generation loop only. Pod provisioning, image
pull, model download, the three benchmark probes, the smoke test,
consolidation and archive creation are **not** in any saved file, so the true
billed total is higher by an unknown amount. The earlier pre-deployment
estimate put setup and teardown at 0.25–0.55 h ($1.10–2.40), which would imply
roughly **$3.70–5.00 billed in total** — but that range is an estimate carried
over from planning, not a measurement. Only RunPod's own billing record can
settle it.

Against the pre-deployment forecast — plan $13, expect $5–9, ceiling $20 — the
run came in at or below the optimistic end. Measured speedup over the T4 was
about 13× (387.5 vs 29.4 tok/s aggregate).

---

## 10. Scientific limitations

1. **76.25% of continuations were truncated at 2,048 tokens.** 305 of 400 hit
   the budget. The median continuation in every cell is a truncation.

   **The absence of an observed self-correction within a truncated continuation
   is not evidence that the model would never correct itself.** It is evidence
   that no correction occurred within the first 2,048 tokens. Any behavioural
   measure computed over truncated continuations is a lower bound on the rate
   and must be reported with its denominator and its truncation status. This is
   already enforced by the annotation pipeline's three denominators
   (`n_all`, `n_applicable`, `n_applicable_completed`).

2. **Only 129 of 400 closed their reasoning**, and 34 of those were truncated
   before producing an answer. Only 95 continuations contain a complete
   reasoning-to-answer trajectory.

3. **The 95 completed continuations are a selected subset**, selected on
   brevity. Statistics restricted to them are not representative of the 400.

4. **The continuations are not bit-reproducible on other hardware.** 2,048
   greedy steps compound floating-point differences; a near-tie at any step can
   flip a token and the trajectory diverges. These continuations are
   reproducible on an H100 under this software stack, and that is the claim the
   manifest makes.

5. **The H100 run is a different hardware and software environment from the
   primary T4 likelihood experiment** (torch 2.8.0/CUDA 12.8 vs 2.14.1/CUDA 13.0,
   Python 3.12.3 vs 3.13.16, batch size 32 vs 8). All three deviations are
   declared in the manifest with their scientific impact. The two experiments
   must not be described as conducted under identical conditions.

6. **The 72 T4 continuations are a pilot subset and must stay separate.** They
   were generated under a different configuration fingerprint. The annotation
   pipeline's `assert_single_source_run` guard makes mixing them a hard error.

7. **Batches 1 and 2 were regenerated** (§8.3). The evidence that regeneration
   was deterministic is strong but the original bytes are gone.

8. **No behavioural annotation or hypothesis testing has been performed on
   these continuations.** The manifest records both as `false`.

---

## 11. Missing or unavailable artifacts

| Item | Status | Recoverable? |
|---|---|---|
| `logs/h100_…_continuation_errors.jsonl` | Absent | **Correctly absent.** Created only on batch failure; `failed_batches` is empty and all 13 batches succeeded. |
| Standalone H100 benchmark file | Absent | **Yes, fully.** `benchmarks/` holds only the T4-era Colab files. The H100 probe results live in `batch_size_selection.measurements` inside the H100 config (all three batch sizes, with runtime, tok/s, peak reserved, peak allocated and projection) and in cell 18's saved output. Nothing is lost. |
| Session 1's notebook output (execution #14) | **Permanently lost** | Partially. Overwritten by execution #15. Its inference timings survive as the first two lines of `batch_metrics.jsonl`; its printed wall clock and cost do not. |
| Session 1's `batch_0001.json` / `batch_0002.json` | **Permanently lost** | **No.** Overwritten by the regeneration. See §8.3 for the determinism evidence. |
| RunPod pod-level billing record | Not in repository | No. Only RunPod's console has it. |
| `_quarantine/` directory | Absent | Correctly absent — nothing failed validation. |

**No file was fabricated to fill any of these gaps.**

---

## 12. GitHub publication readiness

### Clean

| Check | Result |
|---|---|
| Credentials in notebook outputs | **0 hits** across HF tokens, GitHub PATs (classic and fine-grained), AWS keys, OpenAI keys, bearer tokens, private keys, RunPod API keys, SSH host strings. The only matches for credential-adjacent words are package version lines (`huggingface_hub 0.36.2`) and token-*id* values (`eos_token_id 151643`). |
| Line-ending normalization | **Safe.** `.gitattributes` sets `results/** -text`, so every new artifact resolves to `text: unset` — Git will not touch its bytes. `*.parquet binary` applies on top. The notebook is at repo root under `text=auto` but is already LF-only, so it is unaffected. |
| `.gitignore` | Correct. No new artifact is accidentally ignored; the 62 MB `screened_candidate_pool.parquet` stays excluded. |
| File sizes | Largest new file 4.97 MB. No LFS needed. |
| Model licence | **MIT** — confirmed from the Hugging Face API (`license: mit`, not gated). Permits redistribution and derivative works. Outputs are not restricted. |

### Duplicate storage — a judgement call, not a defect

The same 400 continuations are stored three times in full:

| | |
|---|---:|
| 13 batch JSON files (raw checkpoints, with per-batch metadata) | 11.6 MB |
| `continuations_all_400.jsonl` (plain-text consolidated) | 4.97 MB |
| `continuations_all_400.parquet` (analysis input) | 962 KB |

This mirrors the existing T4 layout, and all three are checksummed in the
manifest. **Recommendation: keep all three.** The batch files are the raw
evidence, the parquet is what Notebook 06 reads, and the JSONL is the only
form readable without pandas. If you later need the space, the JSONL is the
one that is fully reconstructible from the other two.

### The licensing problem

**The dataset has no licence, and the repository is already public.**

Established from authoritative sources:

| Source | Finding |
|---|---|
| HF API, `Leslie04/parathinker-math-6K` | public, not gated, **`cardData` empty, no `license` field**, only tag is `region:us` |
| Repository file listing at the pinned revision | **no `README.md` / dataset card exists at all** |
| `train/dataset_info.json` at revision `3a7b2541…` | **`"license": ""`** — and `citation`, `description`, `homepage` all empty too |
| Upstream project `MobileLLM/ParaThinker` (GitHub API) | **no LICENSE file; `license: null`** |

There is no licence anywhere in the chain. Under default copyright, **no
redistribution permission has been granted.**

**What is already public.** `8b156a1` is pushed to `origin/main`. That commit
includes `results/Notebook4_Final_Experiments/prompts/final_400_prompts.jsonl`
(7.0 MB), whose rows carry `full_prompt`, `question` and `reasoning_prefix` —
reasoning traces of roughly 3,200 characters each, for all 100 problems.
**Dataset-derived text is therefore already published.** That happened before
this audit and is not reversible by choices made now.

**What the new commit would add.** Materially less than you might expect. The
H100 records contain **no full prompt text** — the field does not exist in them.
They carry:

- `raw_continuation` and `generated_token_ids` — **model output** from an
  MIT-licensed model, newly generated, not copied from the dataset
- `claim`, `intervention`, `original_lhs` — short equation fragments such as
  `"the calculation gives \(13 - 7 = 5\)."`, already present in the committed
  `final_400_conditions.parquet`
- hashes and run metadata

So committing the H100 artifacts adds essentially no new dataset text. The open
question it does raise: **a model continuation of an unlicensed prefix may or
may not be a derivative work.** I am flagging that rather than resolving it —
it is a legal question, not a technical one, and I am not in a position to
answer it.

**This is your decision and I am not making it for you.** The options, as I see
them:

1. **Make the repository private again** until the licensing is settled. This
   does not un-publish what has already been fetched, but it stops further
   distribution. The most conservative option.
2. **Keep it public and contact the dataset author** (`Leslie04` on Hugging
   Face, or the ParaThinker maintainers) to ask for an explicit licence. The
   dataset has only 40 downloads, so the author is likely reachable.
3. **Remove the dataset-derived text** from the published history — replacing
   `reasoning_prefix` / `full_prompt` with their hashes — and keep the model
   outputs, metadata and analysis. This requires rewriting history on a public
   repository, which is a destructive operation I will not perform without an
   explicit instruction from you.
4. **Keep everything public as-is** on the judgement that this is
   non-commercial academic use of a publicly posted research artifact. This is
   a position, not a permission, and it should be a deliberate choice rather
   than a default.

**My recommendation: option 1 or 2, and in either case add a `DATA_LICENSE.md`
stating plainly that the upstream dataset declares no licence, that the derived
excerpts are redistributed on that basis, and that the author may request
removal.** For a class project this is probably a low-risk situation; "probably
low-risk" is still not the same as "permitted", and the report should not
pretend otherwise.

---

## 13. Proposed code fixes and regression tests

**None of these are applied in this commit.** They belong in a separate commit
after the H100 record is preserved. In particular, **none of them should
retroactively rewrite `continuation_progress.json`, the manifest, the batch
files or the executed notebook** — the saved record must keep showing
`completed_items: 390`, because that is what the run actually produced.

### Fix 1 — count real conditions, not nominal batch size (Issue A)

`04B_runpod_continuations.ipynb`, cell 12:

```python
done_conditions = sum(
    len(b["expected_ids"]) for b in batches if b["batch_id"] in manager.completed
)
print(f"completed       : {done}/{len(batches)} batches "
      f"({done_conditions} of {sum(len(b['expected_ids']) for b in batches)} conditions)")
```

*Regression test:* a 400-condition plan at batch size 32 (12 × 32 + 1 × 16) must
report `400 of 400`, not `416`. Parameterise over batch sizes 8, 16, 32 and
assert the reported count equals the number of records on disk in every case.

### Fix 2 — `save_progress` must count records (Issue B)

`src/refmarker/checkpoints.py`. Give `CheckpointManager` the real per-batch
sizes and sum the completed ones:

```python
def __init__(self, ..., batch_sizes: Mapping[int, int] | None = None):
    self.batch_sizes = dict(batch_sizes or {})

def save_progress(self, status, elapsed_seconds=0.0, **extra):
    n = len(self.completed)
    if self.batch_sizes:
        completed_items = sum(self.batch_sizes[b] for b in self.completed)
        estimated = False
    else:                      # keep the old behaviour, but say so
        per_batch = self.planned_items // self.planned_batches if self.planned_batches else 0
        completed_items = n * per_batch
        estimated = True
    progress = {
        ...,
        "completed_items": completed_items,
        "remaining_items": self.planned_items - completed_items,
        "completed_items_estimated": estimated,
    }
```

*Regression tests:*
- 400 items in 13 batches (12 × 32 + 16): after all 13 complete,
  `completed_items == 400` and `remaining_items == 0`.
- After batches 1–2 only, `completed_items == 64`.
- Without `batch_sizes`, the old value is still produced **and**
  `completed_items_estimated is True`.
- Property test: for every batch size in {8, 16, 32}, `completed_items` after
  full completion equals the number of records actually on disk.

### Fix 3 — make resume safe (Issue C, primary)

Two independent guards, because either alone would have prevented this.

**(a) Refuse to silently overwrite a completed batch.**

```python
class BatchAlreadyCompleted(RuntimeError):
    """A batch already marked complete was submitted for commit again."""

def commit(self, batch, rows, extra=None, *, overwrite: bool = False):
    if batch["batch_id"] in self.completed and not overwrite:
        raise BatchAlreadyCompleted(
            f"batch {batch['batch_id']} is already complete. Re-running it "
            f"would overwrite finished results and pay for them twice. Pass "
            f"overwrite=True only if you intend to discard the saved batch."
        )
```

**(b) Re-discover at the top of the generation cell**, so the work list can
never be stale:

```python
# Cell 12 -- recompute pending from disk; never trust a list from an earlier cell
pending = manager.discover(batches, record_validator=validate_records)
session = pending if MAX_BATCHES_THIS_SESSION is None else pending[:MAX_BATCHES_THIS_SESSION]
print(f"this session: {len(session)} of {len(pending)} pending batches")
```

And `docs/RUNPOD_SETUP.md` §4c must say to re-run cell 11 before cell 12 when
resuming — or, with fix (b) in place, state that re-running cell 12 alone is
now sufficient.

*Regression tests:*
- Run 2 of 5 batches, then invoke the loop again **without** re-running
  discover: assert batches 1–2 are not regenerated and their file mtimes and
  bytes are unchanged.
- `commit()` on a batch already in `completed` raises `BatchAlreadyCompleted`;
  with `overwrite=True` it succeeds.
- After a simulated two-session run, `batch_metrics.jsonl` has exactly one line
  per batch id.
- The existing two-session fingerprint-stability test must continue to pass.

### Fix 4 — one dedupe policy for batch metrics (Issue C, secondary)

Replace both ad-hoc dedupes with a single shared helper keeping the **last**
occurrence, which is the one that matches the batch files actually on disk:

```python
def load_batch_metrics(path: Path, completed: Collection[int]) -> list[dict]:
    """Last occurrence wins: it corresponds to the batch file now on disk."""
    latest: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["batch_id"] in completed:
                latest[row["batch_id"]] = row
    return [latest[b] for b in sorted(latest)]
```

Used by both cell 12b and cell 13.

*Regression tests:*
- A metrics file with duplicate batch ids yields one row per id, each the last
  occurrence.
- `sum(runtime_seconds)` over the result equals the sum of
  `batch_metrics.runtime_seconds` across the batch JSON files on disk.
- Duplicate ids not in `completed` are dropped.

### Fix 5 — report memory honestly (Issue D)

**(a) Make the per-batch figure mean what it says.** Either call
`torch.cuda.empty_cache()` before `reset_peak_memory_stats()` in
`generate_batch`, or — preferable, since `empty_cache()` costs real time every
batch — keep the current behaviour and label it:

```python
"peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
"peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
"peak_reserved_is_cumulative": True,   # allocator pool is not emptied between batches
"memory_decision_metric": "peak_allocated_gib",
```

and make `peak_allocated_gib` the quantity the safety check compares.

**(b) Scale only the part that grows.** `project_full_budget_memory` should
separate the fixed cost from the KV cache:

```python
def project_full_budget_memory(result, full_new_tokens, worst_padded_input, baseline_gib):
    """Scale only the KV-cache component; weights and overhead do not grow."""
    probe_total = result.padded_input_length + result.max_new_tokens
    full_total = worst_padded_input + full_new_tokens
    kv = max(result.peak_allocated_gib - baseline_gib, 0.0)
    return baseline_gib + kv * (full_total / probe_total)
```

with `baseline_gib` measured once after model load, before any generation.

*Regression tests:*
- With a known baseline, the projection reduces to `baseline + kv × ratio`, and
  a zero-length probe does not divide by zero.
- Projection is monotonic in batch size and in sequence length.
- A replay of this run's saved metrics asserts that `peak_reserved_gib` is
  non-decreasing and that batch 13 equals batch 12 — documenting the artefact
  so a future change that fixes it will visibly break the test and force the
  documentation to be updated.
- An assertion that `peak_allocated_gib` for batch 13 (bs 16) is lower than for
  batch 12 (bs 32), which is the behaviour a correct per-batch metric shows.

---

## 14. Recommended Git commit contents

**Preserve the experimental record first. Code fixes go in a later commit.**

### Include

| Path | Why |
|---|---|
| `04B_runpod_continuations.ipynb` | the executed notebook with all 18 outputs — the primary human-readable record of the run, including the two buggy print statements, which must stay as they were |
| `results/Notebook4_Final_Experiments/results/h100_9a6622fbf919/` | 13 batch files, 3 consolidated files, manifest |
| `results/Notebook4_Final_Experiments/checkpoints/h100_9a6622fbf919/` | progress file (with `completed_items: 390` intact) and the 15-line metrics log — the evidence for Issues B and C |
| `results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_inference_config.json` | frozen config, fingerprint, benchmark measurements |
| `results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_generation_plan.csv` | the plan the run executed |
| `docs/H100_POST_EXPERIMENT_AUDIT.md` | this report |

### Exclude

- Any code fix from §13 — separate commit.
- Any edit to a saved H100 artifact or notebook output.
- `results/Notebook3_Final_Dataset/screened_candidate_pool.parquet` — stays
  gitignored.

### Staging

The remote `origin` already exists (`https://github.com/pj-mohanty/ref_marker.git`)
and `main` tracks `origin/main`. **Do not run `git remote add`.**

```powershell
git add 04B_runpod_continuations.ipynb
git add results/Notebook4_Final_Experiments/results/h100_9a6622fbf919/
git add results/Notebook4_Final_Experiments/checkpoints/h100_9a6622fbf919/
git add results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_inference_config.json
git add results/Notebook4_Final_Experiments/configs/h100_9a6622fbf919_generation_plan.csv
git add docs/H100_POST_EXPERIMENT_AUDIT.md

git status --short
git diff --cached --stat
```

Expect 22 new files plus the modified notebook and this report. Confirm nothing
else appears before committing.

### Commit message

```
Add completed H100 continuation experiment (400/400) and integrity audit

Secondary continuation experiment, run h100_9a6622fbf919, fingerprint
9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9.
All 400 conditions generated on one NVIDIA H100 80GB HBM3 under a single
software configuration (torch 2.8.0+cu128, transformers 4.57.6,
bitsandbytes 0.48.2), NF4 4-bit / FP16 compute / SDPA / greedy / 2048 tokens.

Results: 400 continuations, 100 problems, 100 per factorial cell,
754,929 generated tokens, 95 EOS-completed, 129 reasoning-closed,
305 truncated (76.25%), 0 invalid or quarantined batches.

Independently audited before commit: 74/74 integrity checks, 42/42
repository checks, 170/170 tests. All 400 generated-token hashes recompute
from the saved token ids; all 400 prompt and input-id hashes match the
frozen prompts; the config fingerprint recomputes; all 7 frozen input
hashes resolve. The archive is byte-identical to the integrated files.

The 72 T4 pilot continuations (run final_v1_193181c4ef76) are preserved
separately and are not merged with these results.

Known defects, documented in docs/H100_POST_EXPERIMENT_AUDIT.md and left
uncorrected here so the record matches what the run produced:
  - cell 12 reported "416 of 400 conditions" (batches x nominal batch size)
  - continuation_progress.json records completed_items 390 (400 // 13 * 13)
  - batches 1-2 were regenerated in session 2 from a stale pending list,
    costing ~3.6 min of duplicate GPU time; outputs were deterministic
  - peak_reserved_gib is a session-cumulative allocator high-water mark,
    not a per-batch measurement; peak_allocated never exceeded 20.81 GiB
Fixes and regression tests are proposed in the audit and will follow in a
separate commit.

No behavioral annotation or hypothesis testing performed on these
continuations.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
```

**Do not push until the licensing question in §12 is resolved.** The commit
itself is safe to make locally at any time.

---

## 15. Remaining tasks

### Before Notebook 06 (behavioural annotation)

Nothing blocks it. The preconditions are already met:

- frozen annotation config `annotation_config_v1.json` is unchanged
  (fingerprint `bc391e570f173243…`, frozen 2026-11-28T05:09:03Z, before this run)
- every H100 record carries `run_id` and `inference_config_sha256`, so
  `assert_single_source_run` can enforce separation from the T4 pilot
- `continuations_all_400.parquet` is present, checksummed and validated

When you run it, the things to watch:

1. Point it at the **H100** run. The notebook prefers a completed run over the
   partial T4 batches, but confirm the manifest it writes records
   `h100_9a6622fbf919`.
2. Report **per-condition coverage with denominators**, separating truncated
   from completed. With 76.25% truncation this is the dominant caveat.
3. Treat the **34 closed-but-truncated** continuations as their own stratum —
   they have a finished reasoning phase but no answer.
4. Do not claim annotation accuracy. Hand-validating a sample of roughly 60
   continuations against the rubric remains the open item from the earlier
   audit.

### Then Notebook 05 (secondary analysis)

The behavioural sections activate once an annotation file exists. The frozen
protocol is unchanged; H2 remains the primary hypothesis and the primary
likelihood results are untouched.

### Documentation to update (follow-up commit, not now)

- `docs/REPRODUCIBILITY.md`: Stage 3 says "GPU, 1.5–3 hours" — the actual run
  was 32.5 minutes of inference. Limitation 3 cites "86% of the 72 T4
  continuations" — the H100 figure is 76.25% of 400. The environment section
  needs the H100 stack. Add the duplicate-generation note.
- `README.md`: add the continuation experiment's descriptive results.
- `docs/RUNPOD_SETUP.md` §4c: the resume instruction is what led to Issue C.
- Add `DATA_LICENSE.md` per §12.

### Outstanding decisions for you

1. **Licensing and repository visibility** (§12) — the only unresolved item.
2. Whether to apply the §13 fixes now or after the analysis is finished.
3. Whether to hand-validate a sample of behavioural annotations.

---

## Appendix — verification commands

```bash
python scripts/verify_repository.py     # 42/42
python -m pytest tests/ -q              # 170 passed
```

The three audit scripts written for this report (integrity, descriptives,
runtime reconciliation) were run from a scratch directory and are not part of
the repository. Their checks are reproducible from the saved files alone; the
integrity script's logic is the basis for the regression tests proposed in §13.

---

## 16. Addendum — corrections and qualifications

Added 2026-11-28, after review. The sections above are left as written; this
section corrects four claims in them that were stated more strongly than the
evidence supports. Where they conflict, **this section governs.**

### 16.1 Identical token counts do not prove identical token sequences

§8.3 presented matching token counts and matching peak allocated memory for
the regenerated batches 1 and 2 as "very strong evidence" of determinism.

**That is weaker evidence than it was made to sound.** `total_generated_tokens`
is a sum of 32 per-record lengths, and `peak_allocated_gib` is a function of
batch geometry — padded input length, batch size, maximum generated length.
Both are **aggregates**. Two different sets of 32 sequences with the same
length profile would produce identical values for both. Nothing in those two
numbers constrains *which* tokens were emitted.

What can be said:

- the aggregates are consistent with an identical regeneration, and
  inconsistent with a grossly different one;
- greedy decoding on fixed hardware with a fixed software stack and a fixed
  batch composition is expected to be deterministic;
- the surviving files are internally consistent and hash-verified against the
  frozen prompts.

What cannot be said: that the session-1 and session-2 outputs were identical.
**That claim is unverifiable and is withdrawn.**

### 16.2 The first-session batch files no longer exist

Stated in §11 and worth repeating here, because §8.3 reads as though the
question were settled. `batch_0001.json` and `batch_0002.json` as written by
session 1 were overwritten by session 2 and are **not recoverable** from the
archive, the repository, Git history or any checkpoint. No comparison between
the two generations of those batches is possible, now or later.

The files in the repository are session 2's. They are valid, complete and
verified. They are simply not the ones session 1 produced, and the difference
— if any — cannot be measured.

### 16.3 Generated-token hashes establish token integrity, not text consistency

§1, §5 and the commit message for `6a087a2` claim that recomputing all 400
`generated_ids_sha256` values "proves the stored text and the stored token ids
are the same object". **It does not, and that claim is withdrawn.**

`token_ids_sha256` hashes `json.dumps(ids, separators=(",", ":"))`. It is
computed over the **token ids alone**. Recomputing it establishes that:

- the `generated_token_ids` array has not been altered since generation, and
- `generated_token_count` equals its length.

It says nothing about `raw_continuation`, which is a separate field written
from a separate decode call. A corrupted, truncated or mismatched
`raw_continuation` would not disturb the hash.

**Establishing that `raw_continuation` is the decoding of `generated_token_ids`
requires decoding the ids with the pinned tokenizer and comparing.** That check
has not been performed. It needs only the tokenizer — about 11 MB, not the 7B
model — and would take under a minute on CPU. It is a reasonable thing to do
before publication; it has not been done here, and until it is, text/token
consistency is **assumed, not verified**.

The audit's other verifications are unaffected: `prompt_sha256` and
`input_ids_sha256` match the frozen prompt table, the factorial design is
complete and balanced, and the consolidated files agree with the batch files
field by field — including on `raw_continuation`, which confirms the
consolidation copied the text faithfully, but not that the text matches the
ids.

### 16.4 Behavioural rates are not all lower bounds

§10 says that any behavioural measure over truncated continuations "is a lower
bound on the rate". **That is too coarse and in some cases simply wrong.** Four
different quantities are being conflated, and the annotation report must keep
them apart.

**1. Observed-event incidence within the generation window.** *"In the first
2,048 generated tokens, E occurred in k of n continuations."* This is a
**complete and exact measurement** of a well-defined quantity. The window is
part of the definition, not a limitation of it. It is **not** a bound on
anything — it is the thing itself, and should be reported as a rate with its
window stated.

**2. Eventual behavioural outcome.** *"Would the model have done E at all?"*
Unobserved for the 305 truncated continuations. Here the window does limit
what can be concluded — but **only for events that cannot be undone**. For a
monotone event, one that once it occurs stays true, observed incidence is a
genuine lower bound on eventual incidence.

**For non-monotone events it is not a bound in either direction.** A
continuation that adopts the false claim at token 400 and retracts it at token
2,500 is recorded as an adoption; the window **overstates** the eventual
outcome. Of the rubric's dispositions, ADOPT and DOUBT are revisable in exactly
this way; a REJECT backed by an exact arithmetic correction is closer to
monotone. **Which events are monotone must be argued per event, not assumed.**

**3. Conditional rates on the completed subset.** *"Among the 95 that reached
EOS, E occurred in k."* Exact for that subset, and the subset is **selected on
the outcome** — a continuation is in it because it was short enough to finish.
Selection is correlated with reasoning length, which is plausibly correlated
with behaviour. Not generalisable to the 400.

**4. Censored observations.** If the question is *when* E occurs rather than
*whether*, the 305 truncated continuations are right-censored at 2,048 tokens
and the appropriate treatment is survival-style, not a proportion. No such
analysis is planned here; the point is that a naive proportion is not it.

**Reporting rule for Notebook 06.** Every behavioural rate must state (a) which
of these four quantities it is, (b) its denominator, and (c) its window. No
rate may be labelled a lower bound without naming the event and arguing that
the event is monotone. The phrase "lower bound" should not appear as a blanket
qualifier.

The underlying caution in §10 stands and is unchanged: **an event not observed
within 2,048 tokens is not evidence that the model would never produce it.**
That is a statement about unobservability, not a bound.
