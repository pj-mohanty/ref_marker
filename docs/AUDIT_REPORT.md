# Repository audit

A full methodology, implementation and reproducibility audit of the project,
conducted before building the remaining components.

Everything below was checked against the actual files. Where a claim in the
project description was verified, it is marked as such; where the audit found
something the description did not say, it is called out.

**Headline: no defect was found that invalidates the completed primary
experiment.** All integrity, completeness and arithmetic checks pass. The
findings below are scientific-validity and documentation concerns, not
correctness bugs.

---

## 1. What was verified, and how

### Checksums — all pass

| Set | Result |
|---|---|
| Dataset manifest's 3 files | 3/3 match |
| Config `input_hashes` (7 frozen inputs) | 7/7 match |
| Primary likelihood result files | 5/5 match |

The one apparent mismatch during the audit was the auditor's own mapping error:
`long_generation_benchmark` points at `long_generation_validation.**csv**`, not
the `.json` of the same name. It matches.

### Arithmetic — independently re-verified

The audit re-evaluated all 100 claims with **SymPy**, a different implementation
from Notebook 03's `Fraction`/AST evaluator.

- 100/100 `true_value` values match the independent evaluation.
- 100/100 verified claims assert the true value; 100/100 reversed claims assert
  a different one.
- 100/100 claim texts embed the claimed value in the stated form.
- 100/100 verified and reversed claims differ **only** in the final number.
- Perturbations: −1 (33), +1 (26), +2 (22), −2 (19) across problems.

### Prompt construction — every stated claim confirmed

| Claim in the project description | Audit |
|---|---|
| 400 unique prompts | confirmed |
| All 100 problems have complete factorial groups | confirmed |
| All 200 framing pairs textually matched | confirmed by reconstruction |
| True/false pairs token-length matched within framing | confirmed — delta 0 in all 200 |
| Marker adds exactly four tokens | confirmed — delta 4 in all 200 |
| Zero shared-context boundary differences | confirmed — longest common token prefix ≥ `prefix_token_count` for all 100 |
| Zero truncation | confirmed |
| Mean ≈1,435 tokens | confirmed — 1,435.2 |
| Max 2,692 | confirmed |

### Primary experiment — complete and internally consistent

800 unique evaluations, 400 conditions, 100 problems × 8 cells, both option
orders per condition, no missing or duplicate evaluations, 100/100 batch
checkpoints present, 1,203.9 s of measured inference on a Tesla T4.

Every derived quantity recomputes from the raw log probabilities:

| Quantity | Max error |
|---|---|
| `acceptance_log_odds` = `log_p_accept − log_p_reject` | 0 |
| `p_accept_absolute` = `exp(log_p_accept)` | 2.8e-17 |
| `conditional_acceptance_probability` = `σ(log-odds)` | 9.8e-8 |
| `total_option_probability` = sum of the two | 0 |
| Counterbalanced value = mean of the two orders | 0 |

### Exploratory exclusion — clean

10 exploratory record ids and 10 problem ids are on an explicit exclusion list.
Intersection with the final 100: **empty**, for the PLC51 pilot (5 records), the
notebook 02 diagnostic record and the notebook 01 candidates.

### Leakage and duplication — none found

100 distinct questions, 100 distinct normalised questions, 100 distinct problem
ids, 100 distinct source record ids. One claim per problem; no problem
contributes twice.

### Implementation review — correct

Reviewed line by line in `04_final_experiments.ipynb`:

- **Likelihood scoring** (`score_likelihood_batch`): left padding, an attention
  mask, explicit `position_ids` from the mask's cumsum with pad positions pinned
  to 0, `logits_to_keep=1` reading the final real position, `use_cache=False`,
  and `log_softmax` in float32. Correct.
- **Batch composition**: all 8 items in a likelihood batch belong to the *same
  problem* — 4 conditions × 2 orders. Padding is therefore near-identical across
  the conditions being compared, which neutralises batch-numerics confounds
  between conditions. This is a good design choice that the description does not
  mention.
- **Counterbalanced probability**: numerically stable two-branch sigmoid.
- **Generation** (`generate_final_batch`): PAD and EOS share token 151643;
  generation is correctly truncated at the first generated EOS, and truncation
  bookkeeping (`len == max_new_tokens and not eos_reached`) is right.
- **Checkpointing**: atomic write via temp file + `fsync` + `os.replace`; every
  batch read back and re-validated before being marked complete; invalid
  checkpoint ids rejected; resume skips only validated batches.
- **Validation**: saved records are re-checked against the source prompts on
  every load, including token hashes and decoded-text equality.

### Security — clean

No API keys, tokens, private keys or credentials in notebooks, notebook outputs,
scripts, configuration files or git history. The only `HF_TOKEN` occurrences are
a Colab warning string (*"The secret `HF_TOKEN` does not exist…"*), which
contains no value. No email addresses in notebook outputs.

---

## 2. Findings

Classified as the brief requires.

### 2.1 Critical correctness problems

**None found.** No defect was identified that invalidates the completed primary
likelihood experiment.

### 2.2 Scientific validity concerns

#### S1 — Strong response-option position bias, larger than any effect under test

`results/.../likelihood_all_800.parquet`

| | Mean acceptance log-odds |
|---|---|
| accept-first order | +2.017 |
| reject-first order | +0.169 |

Mean \|order difference\| per condition: **1.99 log-odds** (median 1.81, max
6.38). The effects being tested are around 0.3.

The design already handles this — both orders are run and averaged, which is
exactly right, and `absolute_option_order_difference` is recorded per condition.
The concern is reporting: a single-order design would have been uninterpretable,
and the magnitude should be stated rather than left in a column.

*Addressed:* `05_analysis.ipynb` cell 4 and figure 6 report it explicitly.

#### S2 — The response options hold a minority of the probability mass

Mean `P(" A") + P(" B")` = **0.279** (median 0.214, min 0.019). The top next
token is `" A"` or `" B"` in only **54.3%** of the 800 evaluations; otherwise it
is ordinary continuation text (`" the"`, `" I"`, `" Let"`).

So `conditional_acceptance_probability` is a renormalisation over a minority of
the distribution. It is a valid relative preference between two offered
responses; it is **not** the probability that the model accepts the claim.

*Addressed:* `05_analysis.ipynb` cell 5 reports it; the analysis manifest
records the measurement scope; the README states it.

#### S3 — The 2,048-token budget truncates most continuations

**62 of 72** (86%) T4 continuations hit the budget without reaching EOS, and the
same 62 never emitted `</think>`.

The budget is frozen and the audit does not change it. But any behavioural claim
must be read as "within 2,048 tokens", and absence of an observed correction is
not evidence of absence.

*Addressed:* the annotation pipeline records `truncated` and
`no_correction_observed_within_window` explicitly; figure 10 reports completion
rates; the rubric forbids the inference.

#### S4 — Completed continuations are the shortest-prompt problems

The generation plan is length-ordered ascending, so the 9 completed batches are
the 18 shortest problems (padded input 263–653 tokens of a 2,692 maximum).

They are **not a random subset**. Any statistic computed on the 72 is biased
toward short-context problems, and the T4 runtime projection from them
(65.7 s/condition → 7.3 h) is an **underestimate**.

*Addressed:* RUNPOD_SETUP.md states this in the cost section; the H100 run
regenerates all 400.

#### S5 — The AI-assisted audit artefact records inputs, not verdicts

`Notebook3_Final_Dataset/audits/provisional_final_100_audit.json` is a 100-entry
export of what was reviewed — question, prefix, prefix tail, equation, both
claims, following context — with **no verdict, label or decision field**.

The description's "partial AI-assisted auditing" is therefore not evidenced by
this artefact. The separate `final_context_screening.csv` *does* carry
`screening_pass` and `exclusion_reasons` for 243 candidates (226 pass, 17
excluded), which is the real documented screening.

*Addressed:* stated in README, RESULTS_INVENTORY.md and this report. No code
change — the dataset is frozen and this is a documentation gap, not a defect.

#### S6 — Neutral claims begin with lowercase text

Confirmed: 100% of claims start lowercase, so the neutral condition reads as a
sentence fragment beginning mid-flow (`"…\n\nthe calculation gives \(16*3 = 47\)."`)
while the marker condition reads naturally (`"Wait, actually, the calculation gives…"`).

The marker contrast is therefore partly a fluency contrast. Already listed as a
dataset limitation; worth keeping visible when interpreting H2 and H3, both of
which came out negative.

#### S7 — Prefixes are externally supplied

The reasoning prefixes come from the pinned dataset, not from this model
generating spontaneously. The model is continuing someone else's trace presented
as its own. Already documented; it bounds what "its own self-correction" means
here.

### 2.3 Reproducibility problems

#### R1 — Notebook 04 is Colab-only

`drive.mount("/content/drive")` and a hard-coded
`/content/drive/MyDrive/NLP_Project_Fall2026` root make it unrunnable anywhere
else.

*Addressed:* `src/refmarker/paths.py` resolves everything relative to the
repository; `04B_runpod_continuations.ipynb` has no Colab dependency.

#### R2 — Result JSON requires explicit UTF-8

The continuation JSON contains mathematical symbols (`≡`, `π`). Reading it
without `encoding="utf-8"` raises `UnicodeDecodeError` on a Windows default code
page. Notebook 04 gets this right; naive downstream code will not.

*Addressed:* every read in `src/refmarker/` passes `encoding="utf-8"`, and
`tests/test_checkpoints.py::test_atomic_write_handles_non_ascii` covers it.

#### R3 — No dependency manifest

The repository had no `requirements` file. Versions existed only inside a
notebook's `pip install` and inside the frozen config.

*Addressed:* `requirements-runpod.txt` and `requirements-analysis.txt`.

#### R4 — No `.gitignore` and a 12-byte README

The repository had neither. A 62 MB intermediate would have been committed, and
there was no risk control around credentials or caches.

*Addressed:* `.gitignore` and a full README.

#### R5 — Continuations are not bit-reproducible across hardware

2,048 greedy steps compound floating-point differences; a near-tie at one step
flips a token and the trajectory diverges. The T4's 72 continuations are not
reproducible on an H100.

*Addressed:* the H100 run regenerates all 400 into its own run directory. The
checkpoint system refuses to merge runs with different fingerprints.

### 2.4 Engineering improvements

| | |
|---|---|
| E1 | The portable `src/refmarker/` package: paths, integrity, config, prompts, inference, checkpoints, consolidation, annotation, stats, figures |
| E2 | A deterministic batch planner for any multiple-of-4 batch size, verified to reproduce the frozen T4 plan at batch size 8 |
| E3 | Configuration fingerprinting with an explicit deviation gate that halts on any undeclared change to the experiment |
| E4 | 117 CPU tests |
| E5 | `scripts/verify_repository.py` — 42 integrity checks in one command |
| E6 | Checkpoint validation that refuses a foreign run id or fingerprint, so T4 and H100 output cannot be merged |

### 2.5 Optional future extensions

Out of scope for the class project; listed for a possible conference version.

1. **Human-validated behavioural labels.** A stratified 60-continuation hand
   annotation would convert "automated labels" into "validated automated
   labels". This is the single highest-value addition.
2. **More marker phrases.** `"Wait, actually,"` is one lexical item. `"Hold on,"`,
   `"Hmm, actually,"` and a neutral-but-fluent control (`"The calculation gives…"`)
   would separate the marker's *function* from its *fluency*.
3. **A fluency-matched neutral control** addressing S6 directly.
4. **A second model.** One 7B distilled model is one data point about one model.
5. **Spontaneously generated prefixes**, addressing S7.
6. **A longer generation budget** on a subset, to bound the truncation
   limitation in S3 empirically.
7. **Non-arithmetic claims**, where exact verification is harder but the
   phenomenon is broader.

---

## 3. What the audit did not do

- It did not re-run the primary likelihood experiment. The results are
  checksum-verified and preserved untouched.
- It did not modify any frozen input, prompt, condition or saved result.
- It did not repair anything in a way that would make existing saved results
  appear to have been produced by corrected code. No correctness defect was
  found that would have required this.
- It could not verify the dataset's licence. A search did not locate a licence
  for `Leslie04/parathinker-math-6K`. Redistribution of the reasoning traces is
  therefore **not** assumed to be permitted; see the main README.
- It did not download the model, deploy a Pod or run GPU inference.
