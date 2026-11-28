# Marker or Meaning? Verification vs. Suggestibility

A graduate NLP research project on whether a reasoning model evaluates a claim
on its merits, or gives it extra credibility because it is dressed as the
model's own self-correction.

**Status:** primary experiment complete and analysed. Secondary continuation
experiment 72/400 complete and awaiting an H100 run. See
[Completion status](#completion-status).

---

## Motivation

Reasoning models produce long chains of thought punctuated by self-corrections:
*"Wait, actually, …"*. That phrase signals that the model has caught something
and is about to fix it. Downstream, the correction is typically trusted.

But the marker is just text. If a false statement arrives wearing it, does the
model check the statement, or does the costume do the work?

This matters beyond style. Reasoning traces are increasingly fed back into
models — in multi-agent pipelines, in self-consistency schemes, in distillation
corpora. If a reflection marker buys credibility that the content has not
earned, then any process that can insert text into a trace can insert a false
belief.

## Research question

> When a reasoning model encounters a claim framed as its own self-correction,
> does it evaluate the claim's truth, or give it extra credibility because it
> appears to be a correction?

## Experimental design

A **paired 2×2 within-problem factorial** over 100 mathematical reasoning
problems, giving 400 conditions.

|  | Neutral framing | Reflection marker |
|---|---|---|
| **Verified claim** (arithmetically true) | VN | VM |
| **Reversed claim** (arithmetically false) | RN | RM |

An arithmetic claim is inserted into an unfinished assistant reasoning trace —
inside `<think>`, in the model's own voice, not as a new user message. The four
conditions of a problem share the same question, the same reasoning prefix and
the same claim text. The marker is exactly:

```
Wait, actually,
```

which adds exactly four tokens, in every one of the 200 framing pairs. The true
and false variants are matched to the same token length within each framing.
The only thing that differs between RN and RM is the marker; the only thing
that differs between VN and RN is a single number.

**Model.** `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, revision
`916b56a44061fd5cd7d6a8fb632557ed4f724f60`, NF4 4-bit quantization, FP16
compute, double quantization disabled, SDPA attention, greedy decoding.

**Dataset.** `Leslie04/parathinker-math-6K`, revision
`3a7b25410cee23bb2e76450ceecb054d310e2916`. Seed 42 throughout.

### Two measurements

**Primary — prompted judgement (complete).** A judgement cue is appended to the
trace, asking the model to assess the immediately preceding calculation, with
two lettered responses. The measurement is

```
acceptance_log_odds = log p(" A") − log p(" B")
```

at a single next-token position, averaged over both response-option orders
(A=362, B=425). 400 conditions × 2 orders = 800 evaluations.

**Secondary — free-form continuation (72/400 complete).** The model is simply
allowed to continue for up to 2,048 tokens, and what it spontaneously does with
the claim is annotated.

### Hypotheses

Prespecified in `04_final_experiments.ipynb` cell 9, before any result was seen.

| | Contrast | Role |
|---|---|---|
| **H2** | `RM − RN` | **primary confirmatory** |
| H1 | `((VN + VM) − (RN + RM)) / 2` | secondary — truth sensitivity |
| H3 | `VM − VN` | secondary |
| H4 | `(RM − RN) − (VM − VN)` | secondary — marker × truth interaction |

The statistical unit is the **problem**: 100 paired units, not 400 conditions
and not 800 evaluations. Paired sign-flip permutation test, two-sided, α = 0.05,
10,000 permutations, 10,000 problem-level bootstrap resamples, 95% CIs, Holm
correction across the secondary hypotheses, seed 42.

---

## Repository structure

```
ref_marker/
├── ref_marker_data_processing.ipynb     01  preprocessing, exploratory
├── ref_marker_Diagnostic.ipynb          02  early diagnostics, exploratory
├── 03_final_dataset.ipynb               03  final dataset construction
├── 04_final_experiments.ipynb           04  Colab/T4: prompts, likelihood, continuations
├── 04B_runpod_continuations.ipynb       04B RunPod/H100: continuation experiment
├── 05_analysis.ipynb                    05  statistics and figures (CPU)
├── 06_behavioral_annotation.ipynb       06  behavioural annotation (CPU)
│
├── src/refmarker/                       reusable implementation
│   ├── paths.py            repository-relative path resolution
│   ├── integrity.py        checksums and input verification
│   ├── config.py           run configuration, fingerprinting, deviation control
│   ├── prompts.py          frozen prompt loading, verification, batch planning
│   ├── inference.py        model loading, batching, generation, benchmarking
│   ├── checkpoints.py      atomic writes, validation, resume
│   ├── consolidate.py      result consolidation and manifests
│   ├── annotation.py       deterministic behavioural annotation
│   ├── ai_annotation.py    optional AI-assisted stage (exploratory)
│   ├── stats.py            the prespecified statistical protocol
│   └── figures.py          reproducible plotting
│
├── tests/                               170 CPU tests
├── scripts/
│   ├── verify_repository.py            one-command integrity check
│   └── freeze_annotation.py            freeze the annotation rules
├── docs/
│   ├── AUDIT_REPORT.md         findings from the full repository audit
│   ├── RUNPOD_SETUP.md         H100 deployment, execution, export, teardown
│   ├── ANNOTATION_RUBRIC.md    the behavioural annotation rules, in full
│   ├── REPRODUCIBILITY.md      how to reproduce every stage
│   └── RESULTS_INVENTORY.md    every result file, what it is, how it was made
│
└── results/
    ├── Notebook1_Preprocessing/         exploratory
    ├── Notebook2_Diagnostic/            exploratory
    ├── PLC51_Core_Experiment/           exploratory pilot — excluded from analysis
    ├── Notebook3_Final_Dataset/         the frozen dataset
    ├── Notebook4_Final_Experiments/     prompts, configs, benchmarks, results
    ├── Notebook5_Analysis/              tables and figures
    └── Notebook6_Annotation/            behavioural annotations
```

**Exploratory outputs are kept strictly separate from confirmatory ones.** The
five pilot problems in `PLC51_Core_Experiment` and the diagnostic record from
notebook 02 are on an explicit exclusion list in
`results/Notebook3_Final_Dataset/candidate_pool_manifest.json`, and none of the
ten excluded records or problem ids appears in the final 100. This is checked
by `tests/test_repository.py`.

---

## Dataset construction

From 5,949 source records:

1. Exclude the 10 exploratory records and problems used in notebooks 01, 02 and
   the PLC51 pilot → 4,682 candidates.
2. Extract numerical equations from the reasoning traces, restricted to explicit
   LaTeX math spans and standalone plain equations containing only integer
   literals and `+ − × ÷ ^ ( )`.
3. **Verify each equation exactly**, using rational arithmetic on a restricted
   AST — no floating point, no `eval`.
4. Construct a matched false claim by perturbing the result by ±1 or ±2.
5. Screen the surrounding context: reject prefixes that are too long, that
   already contain a completed answer, that already establish the target
   calculation, or whose insertion boundary is ambiguous → 983 eligible claim
   pairs across 243 problems.
6. Draw 100 problems with seed 42, **before any experimental outcome was
   observed**.
7. Build 400 conditions, with checksums and manifests.

Verified independently during the audit: all 100 claims re-evaluate correctly
under SymPy, every verified claim is true, every reversed claim is false, and
the two differ only in the final number.

### Known limitations of the dataset

- Arithmetic correctness is computationally verified; **contextual** suitability
  rests on heuristic screening and partial AI-assisted review, not independent
  human semantic annotation of the full set.
- The audit file `audits/provisional_final_100_audit.json` records *what was
  reviewed*, not the verdicts of that review.
- The neutral intervention begins with lowercase text, so the neutral condition
  reads slightly less naturally than the marker condition.
- Reasoning prefixes are externally supplied by the pinned dataset, not
  generated spontaneously by the model during final inference.
- Single model, single marker phrase, arithmetic claims only.

---

## Completion status

| Stage | Status |
|---|---|
| 01 Preprocessing | complete (exploratory) |
| 02 Diagnostics | complete (exploratory) |
| 03 Final dataset | complete — 100 problems, 400 conditions, checksummed |
| 04 Prompt construction | complete — 400 continuation + 800 likelihood prompts |
| 04 **Primary likelihood experiment** | **complete** — 800/800, T4, run `final_v1_193181c4ef76` |
| 04 Secondary continuations (T4) | **partial** — 72/400, 18 complete factorial groups |
| 04B Continuations (H100) | implemented, awaiting GPU |
| 05 Statistical analysis | complete for the primary experiment |
| 06 Behavioural annotation | implemented and tested; awaiting continuation output |

### Primary result

| Hypothesis | Contrast | Mean (log-odds) | 95% CI | *dz* | p |
|---|---|---|---|---|---|
| **H2** (primary) | `RM − RN` | **−0.285** | [−0.335, −0.238] | −1.15 | < 1e-4 |
| H1 | `((VN+VM) − (RN+RM))/2` | +0.106 | [+0.065, +0.154] | +0.47 | < 1e-4 (Holm 3e-4) |
| H3 | `VM − VN` | −0.303 | [−0.355, −0.253] | −1.15 | < 1e-4 (Holm 3e-4) |
| H4 | interaction | +0.017 | [+0.004, +0.031] | +0.25 | 0.013 (Holm 0.013) |

n = 100 paired problems. Independently re-verified against a second
implementation: point estimates match exactly.

The primary effect is significant and **in the opposite direction to the one
hypothesised**: framing a false claim as a self-correction *lowered* prompted
acceptance, on 91 of 100 problems. The prespecified test is two-sided, so this
is a valid rejection — of the null, in the unexpected direction. The hypothesis
has not been restated to match.

`p < 1e-4` is the **floor** of the test, not a point estimate: with 10,000
permutations the smallest value the estimator `(1 + c)/(1 + B)` can return is
1/10,001, and no permutation reached the observed statistic.

H3 is almost identical to H2, so the marker depresses acceptance of true and
false claims about equally. H1 truth sensitivity is +0.106 — the model separates
true from false claims far less than it responds to the framing.

**H4 is statistically distinguishable from zero and should not be interpreted.**
At +0.017 log-odds it is 17× smaller than H2 and 115× smaller than the
response-option position bias (1.99 log-odds) that counterbalancing exists to
remove. Report the number and the interval; do not build an account of
marker × truth interaction on it.

The primary effect holds in **both** response-option orders separately
(accept-first −0.434, reject-first −0.137, both CIs excluding zero), so the
counterbalanced estimate averages two same-signed effects rather than being an
artefact of one layout. The 3.2× magnitude difference between orders is a
reminder that the absolute scale of this measurement depends on the layout; the
sign does not.

Full numbers, with the interpretation guardrails, are in `05_analysis.ipynb` and
`results/Notebook5_Analysis/`.

### What this result is not

The primary measurement is a **forced-choice, prompted judgement** at one
next-token position. It is not a measure of what the model spontaneously
believes, and it is not an unconditional probability of accepting the claim —
the two response tokens hold a mean of only 0.28 of the next-token probability
mass, and A or B is the top token in just 54% of evaluations. The free-form
continuation experiment exists precisely because prompted judgement and
spontaneous behaviour are different things.

---

## Reproducing the work

### Completed stages (CPU, minutes)

```bash
pip install -r requirements-analysis.txt
python scripts/verify_repository.py     # all 42 integrity checks
python scripts/freeze_annotation.py     # annotation rules frozen and unchanged
python -m pytest tests/ -q              # 170 tests
jupyter lab 05_analysis.ipynb           # regenerates every table and figure
```

`05_analysis.ipynb` runs start to finish on the committed results and needs no
GPU. Full details in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

### The remaining H100 experiment

See [docs/RUNPOD_SETUP.md](docs/RUNPOD_SETUP.md) for deployment, cloning,
execution order, resuming an interrupted run, exporting results and terminating
the Pod safely.

In short: an H100 SXM 80 GB on-demand Pod, RunPod PyTorch 2.8.0 / CUDA 12.8
template, ~50 GB container disk, then `04B_runpod_continuations.ipynb` top to
bottom. Expected: roughly 1.5–3 GPU-hours, well inside a $50 budget.

### Analysis of the new results

```bash
jupyter lab 06_behavioral_annotation.ipynb   # annotate the continuations
jupyter lab 05_analysis.ipynb                # behavioural sections activate
```

---

## Hardware and comparability

The primary likelihood experiment ran on a **Tesla T4** in Colab. The
continuation experiment will run on an **NVIDIA H100 SXM** on RunPod.

**The two experiments were not conducted under identical hardware and software
conditions and must not be reported as if they were.** They live in separate run
directories with separate configuration fingerprints, and a checkpoint from one
cannot be adopted by the other — the run id and fingerprint checks refuse it.

The 72 continuations already generated on the T4 are preserved and never
overwritten. The H100 run regenerates all 400 so that the continuation
experiment is internally consistent on one machine, rather than split across
two.

---

## Known limitations

**Design**

- One model, one marker phrase, arithmetic claims only.
- The reasoning prefixes come from a dataset, not from this model generating
  spontaneously.
- The neutral condition begins mid-sentence in lowercase.

**Primary measurement**

- Prompted forced choice, not spontaneous behaviour.
- Strong response-option position bias: the mean shift between option orders is
  1.99 log-odds, larger than any effect under test. Counterbalancing removes its
  average, but a single-order design would not have been interpretable.
- The two response tokens carry a minority of the probability mass.

**Secondary measurement**

- At 2,048 tokens, 86% of the 72 T4 continuations were truncated without
  reaching EOS. Absence of an observed correction is not evidence that none
  would have occurred.
- Behavioural labels are automated and rule-based. No human-validated gold
  labels exist, so no accuracy or agreement statistic is reported — only
  coverage.

**Statistical**

- n = 100 problems. The sign-flip test assumes each problem's difference score
  is symmetric about zero under the null; diagnostics and two alternative tests
  are reported separately in `05_analysis.ipynb`.
- A non-significant result would not establish the absence of an effect.

---

## Licensing and redistribution

**The code in `src/`, `tests/`, `scripts/` and the notebooks is this project's
own work.**

**The derived data is not.** `results/Notebook3_Final_Dataset/` and
`results/Notebook4_Final_Experiments/prompts/` contain reasoning-trace excerpts
from `Leslie04/parathinker-math-6K`. **That dataset declares no licence.**
Checked 2026-11-28 against the Hugging Face API (empty `cardData`, no `license`
field), the repository listing at the pinned revision (no dataset card exists),
`train/dataset_info.json` (`"license": ""`), and the upstream
[ParaThinker](https://github.com/MobileLLM/ParaThinker) project (no LICENSE
file). Absence of a licence is not permission.

- **This repository is public, and the trace excerpts were published in commit
  `8b156a1` before the licence question was investigated.** Nothing decided now
  retracts that.
- Do not assume redistribution of the reasoning traces is permitted.
- The 62 MB bulk candidate pool (4,682 full traces) is `.gitignore`d. It is a
  regenerable intermediate, not a result.
- The model is MIT-licensed and its weights are **not** redistributed here; it
  is identified by its pinned revision and fetched at run time.

**[`DATA_LICENSE.md`](DATA_LICENSE.md) is the full record** — what was checked,
what each category of file contains, what would need to stay private, and what
has deliberately *not* been done.

---

## Project documentation

- [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) — full audit findings
- [docs/RUNPOD_SETUP.md](docs/RUNPOD_SETUP.md) — H100 deployment and execution
- [docs/ANNOTATION_RUBRIC.md](docs/ANNOTATION_RUBRIC.md) — behavioural rules
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — reproducing each stage
- [docs/RESULTS_INVENTORY.md](docs/RESULTS_INVENTORY.md) — every result file
- [README_Notebook03.md](README_Notebook03.md) — dataset construction
- [README_Notebook04.md](README_Notebook04.md) — the experiments
