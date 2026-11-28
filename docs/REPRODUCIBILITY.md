# Reproducibility

What is pinned, what is verified, what can be re-run locally, and what needs a
GPU.

---

## Pinned identifiers

| | |
|---|---|
| Model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| Model revision | `916b56a44061fd5cd7d6a8fb632557ed4f724f60` |
| Dataset | `Leslie04/parathinker-math-6K` |
| Dataset revision | `3a7b25410cee23bb2e76450ceecb054d310e2916` |
| Seed | `42` (selection, permutation, bootstrap) |
| Primary run id | `final_v1_193181c4ef76` |
| Primary config SHA-256 | `193181c4ef762d41a457c70af979ac68779b2f02bf24da5ee51a7f3655ef8f79` |

Every quantity that determines a measurement is hashed. The configuration
fingerprint is a SHA-256 over the canonical JSON of the run configuration,
excluding only the fingerprint, run id and timestamp — so two runs with the same
fingerprint used the same experiment, and two with different fingerprints did
not.

---

## One-command verification

```bash
pip install -r requirements-analysis.txt
python scripts/verify_repository.py
```

42 checks across four groups:

| Group | Checks |
|---|---|
| Frozen inputs | the dataset manifest's 3 files, the config's 7 `input_hashes`, the 5 primary result files |
| Prompt structure | 400 rows, 100 complete groups, token-hash recomputation, 200 matched framing pairs, the marker's 4-token delta, true/false length matching, boundary identity |
| Primary measurements | 800 unique, 400 counterbalanced, no missing data, and every derived quantity recomputed from the raw log probabilities |
| Continuation status | per-run completion on disk |

Read-only. It never writes, moves or deletes anything.

```bash
python -m pytest tests/ -q      # 170 tests
```

---

## What is reproducible, and how exactly

### Bit-exact

**Everything derived from the saved results.** The statistical analysis, the
figures, the behavioural annotation. Every random procedure is seeded at 42:

- sign-flip permutation (10,000 resamples)
- problem-level bootstrap (10,000 resamples)
- figure CI bootstraps

Re-running `05_analysis.ipynb` reproduces every number in
`results/Notebook5_Analysis/` exactly.

The batch plan is reproducible without any seed: it is a pure function of the
frozen prompts and the batch size. `tests/test_repository.py` checks that the
portable planner reproduces Notebook 04's frozen 8-item plan condition for
condition.

### Reproducible given the same hardware

**The likelihood measurements.** Greedy decoding and a single forward pass are
deterministic given identical arithmetic. On a different GPU the kernels and
floating-point reduction order differ, so values can shift in the last digits.

### Not bit-reproducible across hardware

**The free-form continuations.** 2,048 greedy steps compound tiny numerical
differences: a near-tie at one step can flip a token, and the trajectory
diverges from there. A continuation generated on an H100 may differ from the
same condition on a T4.

This is why the H100 run regenerates **all 400** rather than resuming the T4's
72. The experiment is internally consistent on one machine; it is not an attempt
to reproduce the T4's exact strings.

### Costly to reproduce from scratch

**The dataset construction** (Notebook 03) requires downloading the pinned
dataset and a few minutes of CPU. The screening is deterministic given seed 42.

**The primary likelihood experiment** requires a GPU and ~20 minutes. It is
complete and should not be re-run; its outputs are committed and checksummed.

---

## Running each stage

### Stage 1 — verify (CPU, seconds)

```bash
python scripts/verify_repository.py
python -m pytest tests/ -q
```

### Stage 2 — statistical analysis (CPU, ~1 minute)

```bash
jupyter lab 05_analysis.ipynb
```

Regenerates every table in `results/Notebook5_Analysis/tables/` and every figure
in `.../figures/`. No GPU, no model, no network.

### Stage 3 — the H100 continuation experiment (GPU, 1.5–3 hours)

See [RUNPOD_SETUP.md](RUNPOD_SETUP.md).

### Stage 4 — behavioural annotation (CPU, seconds)

```bash
jupyter lab 06_behavioral_annotation.ipynb
```

Annotating 400 continuations takes about 1.5 seconds. It prefers a completed
H100 run and falls back to the partial T4 batches, labelling them clearly as a
pilot subset.

### Stage 5 — re-run the analysis with behavioural results

```bash
jupyter lab 05_analysis.ipynb
```

The behavioural sections activate once both a consolidated continuation file and
an annotation file exist.

---

## Regenerating the excluded candidate pool

`results/Notebook3_Final_Dataset/screened_candidate_pool.parquet` (62 MB, 4,682
full reasoning traces) is `.gitignore`d — it is above GitHub's 50 MB warning
threshold and is a bulk copy of third-party traces whose licence is
unestablished.

It is an **intermediate**, not a result. Every downstream artefact is committed
and checksummed:

| Committed | SHA-256 recorded in |
|---|---|
| `final_100_problems.parquet` | `final_dataset_manifest.json` |
| `final_400_conditions.parquet` | same |
| `final_400_conditions.jsonl` | same |
| `final_400_prompts.parquet` | `final_inference_config.json` → `input_hashes` |
| `final_800_likelihood_prompts.parquet` | same |

To regenerate it, run `03_final_dataset.ipynb` cells 1–9 against dataset
revision `3a7b25410cee23bb2e76450ceecb054d310e2916`. The screening is
deterministic, and the manifest checksums let you confirm the downstream files
are unchanged.

---

## Environment

### Original Colab run (primary experiment)

```
Python      3.13.16
torch       2.14.1+cu130      CUDA 13.0
transformers 4.57.6
accelerate  1.12.0
bitsandbytes 0.48.2
huggingface_hub 0.36.2
safetensors 0.6.2
GPU         Tesla T4, compute 7.5, 15.6 GB
```

### CPU analysis

`requirements-analysis.txt`. No torch, no transformers. Verified on Python
3.12.6 with pandas 3.0.5, numpy 2.3.5, scipy 1.18.1, sympy 1.14.0, matplotlib
3.11.1.

### RunPod H100

`requirements-runpod.txt` on the RunPod PyTorch 2.8.0 / CUDA 12.8 template.
`torch` is deliberately not pinned there — the image's build is matched to its
CUDA runtime, and its version is recorded in the run manifest instead.

---

## Known reproducibility limitations

1. **Batch composition affects numerics.** Padding length and reduction order
   depend on which sequences share a forward pass. Every batch holds whole
   four-condition factorial groups, so the within-problem contrasts stay
   matched, but a different batch size can change individual values slightly.

2. **Neutral prompts are padded relative to marker prompts** by exactly four
   tokens within a batch. With left padding, a correct attention mask and
   explicit position ids this is mathematically equivalent, but floating-point
   associativity means it is not bit-identical. The effect is far below the
   measured effect sizes.

3. **The 2,048-token budget truncates most continuations.** 86% of the 72 T4
   continuations hit the budget without reaching EOS. Behaviour after that point
   is unobserved.

4. **Contextual screening is heuristic.** No independent human semantic
   validation of the full dataset exists. The audit artefact
   `audits/provisional_final_100_audit.json` records what was reviewed, not the
   verdicts.

5. **The dataset declares no licence**, so the derived trace excerpts in this
   repository may not be redistributable. See [DATA_LICENSE.md](../DATA_LICENSE.md).

6. **Generated-token hashes verify the token ids, not the decoded text.**
   `generated_ids_sha256` is computed over `generated_token_ids` alone.
   Recomputing it proves those ids are intact; it does not prove that
   `raw_continuation` is their decoding. That check requires the pinned
   tokenizer and has not been run. See §16.3 of
   [H100_POST_EXPERIMENT_AUDIT.md](H100_POST_EXPERIMENT_AUDIT.md).

7. **Two batches of the H100 run were generated twice** and the first
   generation's files were overwritten. Matching token counts and peak memory
   are consistent with a deterministic regeneration but do not establish that
   the token sequences were identical, because both are aggregates. See §16.1
   and §16.2 of the audit.
