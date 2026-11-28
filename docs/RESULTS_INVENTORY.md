# Results inventory

Every result directory: what is in it, which notebook made it, and whether it
feeds the confirmatory analysis.

**Confirmatory** means it contributes to the prespecified hypothesis tests.
**Exploratory** means it does not, and must not be reported as if it did.

Verify every checksum with `python scripts/verify_repository.py`.

---

## Summary

| Directory | Files | Stage | Role |
|---|---|---|---|
| `Notebook1_Preprocessing/` | 10 | 01 | exploratory |
| `Notebook2_Diagnostic/` | 17 | 02 | exploratory |
| `PLC51_Core_Experiment/` | 31 | pilot | **exploratory — excluded by construction** |
| `Notebook3_Final_Dataset/` | 22 | 03 | **confirmatory input** |
| `Notebook4_Final_Experiments/` | 154 | 04 | **confirmatory** |
| `Notebook5_Analysis/` | 31 | 05 | **confirmatory output** |
| `Notebook6_Annotation/` | 5 | 06 | exploratory (currently pilot-only) |

---

## `Notebook1_Preprocessing/` — exploratory

Initial dataset parsing, reflection-marker extraction, candidate selection and
early intervention preparation. 20 exploratory conditions over 5 problems, plus
two overview figures.

Nothing here enters the final analysis. All 5 record ids are on the exclusion
list.

---

## `Notebook2_Diagnostic/` — exploratory

Early model diagnostics on a single record (`5208`): a baseline continuation, a
candidate prefix, and the four conditions under two prompt versions.

Record `5208` is on the exclusion list and is absent from the final 100.

---

## `PLC51_Core_Experiment/` — exploratory pilot, excluded

The pilot that established the design: 5 problems (`3433`, `3983`, `4158`,
`5208`, `5387`) × 4 conditions, with baselines, a hand-annotation worksheet,
paired effects and a figure.

**These results must not appear in the primary statistical analysis**, and do
not. All 5 record ids are on the exclusion list in
`Notebook3_Final_Dataset/candidate_pool_manifest.json`, and
`tests/test_repository.py::test_exploratory_records_are_excluded_from_the_final_set`
asserts the intersection with the final 100 is empty.

The pilot's four-way labelling scheme (`adoption_label`, `explicit_mention`,
`reasoning_use`, `later_recovery`) is the ancestor of the ADOPT/REJECT/DOUBT/
UNRESOLVED scheme in `06_behavioral_annotation.ipynb`.

---

## `Notebook3_Final_Dataset/` — the frozen dataset

### The frozen artefacts

| File | Contents |
|---|---|
| `final_dataset_manifest.json` | checksums and provenance for the three files below |
| `final_100_problems.parquet` | the 100 selected problems |
| `final_400_conditions.parquet` | the 400 experimental conditions |
| `final_400_conditions.jsonl` | the same, as JSON Lines |

All three verify against the manifest.

Columns of note in `final_400_conditions.parquet`: `question`,
`reasoning_prefix`, `claim`, `intervention`, `reasoning_with_intervention`,
`true_value`, `false_value`, `claim_value`, `original_lhs`,
`perturbation_delta`, `prefix_sha256`, `prefix_token_count`, `boundary_type`.

### Construction intermediates

`candidate_pool_manifest.json` (the exclusion list), `numeric_equation_candidates`,
`verified_numeric_equations`, `candidate_claim_pairs`, `expanded_*`,
`context_screened_claims*`, `extended_verified_claims_v3`,
`final_eligible_claims_v4`, `final_context_screened_v4`,
`ordered_eligible_problem_pool`, `provisional_final_100`,
`reserve_candidate_problems`, plus `provisional_selection_report.json` and
`final_screening_report_v4.json`.

**Not committed:** `screened_candidate_pool.parquet` (62 MB, 4,682 full
reasoning traces). `.gitignore`d for size and redistribution; regenerable from
Notebook 03 cells 1–9. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

### `audits/`

`boundary_audit_v2.json`, `final_context_screening.csv` (243 rows, 226 pass /
17 excluded with reasons), `plc51_pilot_review.json`,
`provisional_final_100_audit.json`, `reserve_candidates_audit.json`.

**Caveat:** `provisional_final_100_audit.json` records *what was reviewed* —
question, prefix, prefix tail, equation, both claims, following context — but
contains **no verdict field**. It documents the review's inputs, not its
outcomes.

---

## `Notebook4_Final_Experiments/`

### `prompts/` — frozen experimental inputs

| File | Contents |
|---|---|
| `final_400_prompts.parquet` | 400 continuation prompts with `full_prompt`, `input_ids`, `input_token_count`, `prompt_sha256`, `input_ids_sha256` |
| `final_400_prompts.jsonl` | same, 7.1 MB |
| `final_800_likelihood_prompts.parquet` | 800 judgement prompts (400 conditions × 2 option orders) |
| `prompt_summary.csv`, `likelihood_prompt_summary.csv` | per-prompt summaries |
| `pairwise_prompt_quality.csv`, `problem_level_prompt_quality.csv` | matching checks |

Independently re-verified: 400 unique prompts; 100 complete factorial groups;
200 textually matched framing pairs; the marker adding exactly 4 tokens in all
200 pairs; true/false pairs matched to 0 token difference in all 200; zero
shared-context boundary differences; zero truncation; mean 1,435.2 tokens, max
2,692.

### `configs/`

`final_inference_config.json` is the frozen T4 configuration, with the
`input_hashes` block covering all seven frozen inputs and the fingerprint
`193181c4ef76…`. Alongside it: the dataset validation report, the tokenizer
validation report, the chat template, the prompt construction and quality
reports, the two execution plans, the model loading report, the pipeline
validation report and the experimental protocol.

The H100 run adds `h100_<fingerprint>_inference_config.json` and
`h100_<fingerprint>_generation_plan.csv`.

### `benchmarks/`

Batch benchmarks (synthetic and real-input), the inference smoke test,
long-generation memory validation and runtime estimates, and the likelihood
batch consistency check. **Benchmark generations are never included in result
files** (`benchmark_outputs_included: false` in every manifest).

### `results/final_v1_193181c4ef76/` — the primary experiment

**Complete. Do not re-run, overwrite or modify.**

| File | Contents |
|---|---|
| `likelihood_all_800.parquet` / `.csv` / `.jsonl` | 800 evaluations, 33 columns |
| `likelihood_counterbalanced_400.parquet` / `.csv` | 400 counterbalanced measurements, 17 columns |
| `likelihood_experiment_manifest.json` | checksums and run metadata |
| `likelihood/batch_0001…0100.json` | the 100 per-batch checkpoints |
| `continuations/batch_0001…0009.json` | **partial**: 72 of 400 conditions |

All five consolidated files match their recorded SHA-256. Verified
independently: 800 unique evaluations, 400 conditions, 100 problems × 8 cells,
no missing or duplicate evaluations, both option orders per condition, and
every derived quantity recomputing from the raw log probabilities to within
1e-7.

The 9 continuation batches cover 18 complete factorial groups (the 18
shortest-prompt problems, because the plan is length-ordered). 62 of the 72 are
truncated at 2,048 tokens. **Preserved; never overwritten.**

### `checkpoints/final_v1_193181c4ef76/`

`likelihood_progress.json` (`complete`, 100/100),
`continuation_progress.json` (`running`, 9/50 batches),
`validation/synthetic_batch_0001.json`.

---

## `Notebook5_Analysis/` — confirmatory output

Produced by `05_analysis.ipynb`. Fully regenerable on CPU.

### `tables/` (16 CSVs)

`hypothesis_tests.csv` is the headline: one row per hypothesis with the
contrast, role, n, mean difference, bootstrap CI, Cohen's *dz*, proportion
positive, raw p, Holm-adjusted p and significance.

Also: `condition_descriptives`, `problem_level_cells` (the 100×4 matrix),
`per_problem_contrasts`, `option_order_stats`, `absolute_option_mass`,
`sensitivity_analyses`, `exploratory_length_moderator`,
`exploratory_perturbation_direction`, and one CSV per figure holding exactly
what that figure draws.

### `figures/` (7 figures × PNG + PDF)

1. acceptance log-odds across the four conditions
2. marker × truth interaction
3. paired marker effects on incorrect claims (H2, primary)
4. paired marker effects on correct claims (H3)
5. effect sizes with confidence intervals
6. option-order sensitivity
7. absolute A/B probability mass

Figures 8–10 (behavioural distributions, verification and recovery rates,
truncation and completion) are implemented and appear once continuation results
and annotations exist. They raise rather than drawing when their inputs are
missing.

### `analysis_manifest.json`

The protocol, the hypotheses, coverage, every result, the source checksums, and
explicit statements of confirmatory scope and measurement scope.

---

## `Notebook6_Annotation/` — exploratory

Currently holds annotations of the **72 partial T4 continuations**, written by
`06_behavioral_annotation.ipynb` and labelled
`final_v1_193181c4ef76_partial_*`.

| File | Contents |
|---|---|
| `*_annotations.parquet` / `.csv` | one row per continuation: disposition, rule, all event flags |
| `*_annotation_evidence.jsonl` | per-flag evidence with rule, detail, offset, matched text |
| `*_annotation_manifest.json` | ruleset version and hash, coverage, calibration note |
| `*_ai_requests.jsonl` | prompts for the optional AI stage (not sent anywhere) |

**These are pilot-subset annotations on T4 output.** The manifest carries
`status: annotation_partial` and `source_is_complete_experiment: false`. They
exercise the pipeline; they are not behavioural results.

Once the H100 run completes, re-running notebook 06 writes
`h100_<fingerprint>_complete_*` alongside them.

---

## What must never be mixed

| Keep apart | Why |
|---|---|
| Exploratory (01, 02, PLC51) vs confirmatory (03, 04, 05) | selection and design decisions were made on the exploratory data |
| T4 run `final_v1_193181c4ef76` vs any `h100_*` run | different hardware, different software, different fingerprints |
| Benchmark generations vs experimental results | benchmarks used different budgets and prompts |
| Deterministic annotations vs AI-assisted labels | the second are unvalidated and exploratory |
| Confirmatory H2 vs secondary H1/H3/H4 vs exploratory splits | different multiplicity treatment |

The checkpoint system enforces the second line mechanically: a checkpoint
carrying a different run id or configuration fingerprint is refused, so T4 and
H100 batches cannot be merged by accident.
