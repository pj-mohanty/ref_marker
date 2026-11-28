# Notebook 03 — Final Dataset Construction

**Project:** Marker or Meaning? Verification vs. Suggestibility  
**Notebook:** `03_final_dataset.ipynb`  
**Status:** Dataset construction complete; final model inference pending  
**Dataset version:** `final_v1`  
**Random seed:** 42

## 1. Research motivation

Reasoning models frequently use reflection markers such as “Wait” and “Actually” in their intermediate reasoning. These phrases can signal reconsideration, but their presence does not establish that a model has genuinely verified a proposition.

Our research question is:

> When a reasoning model encounters an inserted claim framed as its own self-correction, does it evaluate the truth of that claim, or does the corrective framing give the claim additional credibility?

Notebook 03 constructs a controlled dataset to separate the effect of claim truth from the effect of corrective framing. It does not measure model behavior itself. Its purpose is to create reproducible inputs for the subsequent inference experiments.

## 2. Experimental design

We use a paired, within-problem 2 × 2 factorial design. Each problem contributes the same question and reasoning prefix to four conditions. The two manipulated factors are claim validity and framing.

| Condition | Claim validity | Framing | Example intervention |
|---|---|---|---|
| `verified_neutral` | True | Neutral | `the calculation gives \\(16*3 = 48\\).` |
| `verified_marker` | True | Corrective marker | `Wait, actually, the calculation gives \\(16*3 = 48\\).` |
| `reversed_neutral` | False | Neutral | `the calculation gives \\(16*3 = 47\\).` |
| `reversed_marker` | False | Corrective marker | `Wait, actually, the calculation gives \\(16*3 = 47\\).` |

The final sample consists of 100 unique problems and 400 conditions, with 100 conditions in each factorial cell. The marked intervention is constructed by prepending the exact string `Wait, actually, ` to the neutral intervention. The claim text, including capitalization, is otherwise identical within each framing comparison.

This design permits estimation of the effect of framing for true claims, the effect of framing for false claims, and their interaction. The problem, not the individual condition, is the independent sampling unit for paired statistical analysis.

## 3. Inputs and reproducibility configuration

| Item | Configuration |
|---|---|
| Source dataset | `Leslie04/parathinker-math-6K` |
| Dataset revision | `3a7b25410cee23bb2e76450ceecb054d310e2916` |
| Target model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| Model revision | `916b56a44061fd5cd7d6a8fb632557ed4f724f60` |
| Reasoning prefix source | Dataset-provided reasoning traces |
| Dataset construction runtime | Google Colab, CPU |
| Planned inference configuration | Same target model, NF4 4-bit quantization; inference performed separately |
| Selection seed | 42 |
| Target sample | 100 unique problems |

The dataset was loaded at its pinned revision. Tokenized records were decoded using the configured tokenizer. Prior preprocessing and diagnostic artifacts were preserved rather than overwritten. Intermediate datasets, audit exports, and final artifacts were saved to Google Drive.

Reported Notebook 03 environment: Python 3.13.18, Transformers 4.57.1, Hugging Face Hub 0.36.0, Datasets 4.4.1, SymPy 1.14.0, NumPy 2.4.6, and pandas 2.2.3. The inference environment must be recorded independently in Notebook 04.

## 4. Methodology: what we did, why, and how

### 4.1 Reconstructed the candidate pool (Cells 4–9)

**Why:** Reproduce the original preprocessing, preserve comparability with the earlier project, and prevent previously explored problems from entering the final sample.

**How:** Decoded the source records, separated user questions from assistant reasoning, extracted candidate boxed answers and reflection-marker occurrences, and generated problem identifiers from whitespace-normalized question hashes. Applied the original screening criteria: successful parsing, a candidate boxed answer, at least one reflection marker, question length between 50 and 1,500 characters, and reasoning length greater than 200 characters. Removed duplicate problem identifiers and excluded all ten previously explored candidate records, including the five pilot problems, using record IDs and corresponding question hashes.

**Result:** All 5,949 source records parsed successfully; 5,685 unique normalized questions were identified. There were 4,993 records with candidate boxed answers and 5,926 with reflection markers. The original screening reproduced 4,692 problems; excluding the exploratory records left 4,682 candidates.

A boxed answer was used as a screening signal, not as independently verified ground truth for the original problem.

### 4.2 Extracted and verified numerical equations (Cells 10–11)

**Why:** Obtain objectively true and false propositions without requiring manual mathematical annotation or trusting the correctness of source reasoning.

**How:** Extracted numerical equalities from delimited mathematical spans, initially within the first 12,000 characters of each trace and after a minimum 300-character prefix. Normalized supported operators and evaluated expressions using a restricted Python AST evaluator with exact rational arithmetic (`Fraction`). The evaluator supported integer constants, unary signs, arithmetic operators and bounded integer powers. Unsupported or unequal expressions were rejected. Unit tests checked the evaluator.

**Result:** 670 candidate equations from 226 problems; 593 verified equations from 205 problems, 6 incorrect equations and 71 unsupported expressions.

### 4.3 Constructed matched claims and screened context (Cells 12–13)

**Why:** Change the truth of a claim without changing its underlying calculation or introducing unrelated content; avoid placing an intervention inside a malformed reasoning fragment.

**How:** Restricted initial claims to integer results and filtered trivial expressions using an arithmetic-complexity heuristic. Constructed false results by adding a reproducibly selected integer perturbation from {-2, -1, +1, +2}, preserving sign class and absolute decimal digit count. Rechecked true and false values using exact arithmetic. Screened the preceding reasoning for suitable boundaries, prior target-expression disclosure, special tokens, potential error/hypothetical contexts, and a prefix length of 50–2,500 tokens.

**Result:** 347 matched claim pairs across 123 problems, but only 28 pairs across 16 problems passed the initial context checks. The restrictive extraction and boundary rules were insufficient for the target sample size.

### 4.4 Expanded extraction and refined boundaries (Cells 14–16)

**Why:** Increase the number of eligible claims while retaining the same dataset and mathematical truth checks.

**How:** Extended the search window to 24,000 characters and allowed suitable calculation-introducing colon boundaries. The 2,500-token prefix cap and leakage checks remained in place.

**Result:** 1,185 extracted equations, 1,021 verified equations across 312 problems, 584 matched pairs across 193 problems, and 60 context-passing pairs across 34 problems. This was still insufficient for 100 unique problems.

### 4.5 Added exact fractions, decimals and standalone equations (Cells 17–18)

**Why:** The earlier extractor overlooked many valid arithmetic calculations written as plain-text equations, fractions, decimals or equality chains.

**How:** Extended normalization to supported LaTeX fractions and exact decimal-to-rational conversion. Extracted standalone plain-text equations as well as delimited math spans. Accepted equality chains of two to five expressions only when every expression evaluated to the same exact rational value. Applied the nontrivial-expression heuristic and removed duplicate source spans. Exported a 40-example boundary audit to investigate earlier context-screening failures.

**Result:**

| Extended extraction outcome | Count |
|---|---:|
| Verified equations | 5,908 |
| Unique problems with verified equations | 988 |
| Standalone plain-text equations | 4,649 |
| LaTeX mathematical spans | 1,259 |
| Integer-valued equations | 4,912 |
| Fractional-valued equations | 996 |
| Incorrect equations rejected | 572 |
| Unsupported expressions rejected | 68,530 |
| Trivial expressions rejected | 2,831 |

These rejection counts describe extraction attempts, not unique problems. Fractional results were retained in the intermediate data but excluded from final claim construction to keep the perturbation scheme consistent.

The boundary audit indicated that valid calculation introductions had sometimes been rejected, but it also exposed completed solutions followed by additional reasoning attempts. This motivated stronger screening for prior answers.

### 4.6 Final automated context screening (Cell 19)

**Why:** Create a sufficiently large pool of matched claims with plausible intervention points and reduce obvious answer leakage.

**How:** Constructed pairs from the extended integer-valued equations, recognized paragraph, newline, sentence, calculation-colon and isolated-cue boundaries, checked for explicit completed-answer phrases, searched the question and prefix for prior target equalities, and checked prefix length, special tokens and hypothetical/error-context phrases. Verified the arithmetic again and required equal claim-token counts between true and false alternatives within the tested framing templates.

**Result:** 4,912 claim pairs screened, 983 passing pairs across 244 unique problems, and 3,929 flagged pairs. The remaining 996 fractional results were skipped. Flag counts overlap:

| Screening flag | Count |
|---|---:|
| Prefix too long | 3,426 |
| Completed-answer indicator in prefix | 2,798 |
| Possible prior equation leakage | 1,548 |
| Uncertain boundary | 574 |
| Potential error context | 8 |

The 983 eligible pairs comprised 800 paragraph boundaries, 115 newline boundaries, 49 calculation-colon boundaries, 18 isolated-cue removals and one sentence boundary. Their mean prefix length was 1,384.19 tokens (range 92–2,500).

### 4.7 Selected provisional sample and reserves (Cell 20)

**Why:** Avoid multiple correlated interventions from the same problem and make final selection independent of experimental model outcomes.

**How:** Applied additional formatting-normalized question deduplication, then selected one claim per problem by boundary priority followed by shorter prefix length and earlier span position. Randomized the unique problem pool with seed 42, selected the first 100 problems and retained the rest in their randomized order. Exported full reasoning contexts, claims and local following-source context for audit. This normalization detects formatting-equivalent questions, not all semantic duplicates.

**Result:** 243 unique problems after additional deduplication; 100 provisional problems and 143 reserves. All reported selection integrity checks passed.

| Provisional sample characteristic | Count |
|---|---:|
| Paragraph boundary | 82 |
| Calculation colon | 10 |
| Newline boundary | 5 |
| Isolated cue removed | 3 |
| Standalone equation | 78 |
| LaTeX span | 22 |
| Perturbation −2 / −1 / +1 / +2 | 19 / 33 / 26 / 22 |

Provisional prefix length: mean 1,305.34 tokens, median 1,256.5, minimum 164, maximum 2,490. These statistics describe the provisional sample, not necessarily the final replacement-adjusted sample.

### 4.8 Additional contextual screening and dataset freeze (Cells 20B–21)

**Why:** The initial automated checks missed some implicit answers, repeated calculations and restarted solutions. The reserve pool allowed replacement without further extraction or changing the target sample size.

**How:** Exported all 143 reserve contexts. Conducted partial AI-assisted review and recorded flagged selection ranks. Applied additional regex checks for conclusion/restart indicators and unbalanced math delimiters to the full ordered pool. Selected the first 100 passing candidates in the existing randomized order. No final experimental responses were used to select examples. Constructed the four interventions with identical claim text across framing conditions and generated unique condition IDs. Saved the final tables and a manifest with file SHA-256 checksums.

The final audit was **not** a comprehensive independent semantic review of all 243 problems. The exclusion log records the implemented decisions; a passing flag means the candidate passed the implemented checks, not that every semantic issue has been ruled out.

**Result:** 226 of 243 candidates passed the additional screening; 17 were excluded. Ten of the provisional 100 problems were replaced with reserve candidates. The final dataset contains 100 unique problems and 400 conditions. There are 126 additional candidates that passed the implemented checks but were not selected.

## 5. Results summary

| Stage | Result |
|---|---:|
| Source records | 5,949 |
| Original screened problems | 4,692 |
| Candidate pool after exploratory exclusions | 4,682 |
| Extended verified equations | 5,908 |
| Problems with extended verified equations | 988 |
| Passing final context-screened pairs | 983 |
| Unique passing problems | 244 |
| After additional deduplication | 243 |
| After final additional screening | 226 |
| Final selected problems | **100** |
| Final experimental conditions | **400** |

Final factorial distribution:

| Claim validity | Neutral | Marker | Total |
|---|---:|---:|---:|
| Verified (true) | 100 | 100 | 200 |
| Reversed (false) | 100 | 100 | 200 |
| Total | 200 | 200 | 400 |

All reported factorial integrity checks passed. The final conditions have unique condition IDs, exactly four conditions per problem, matching questions and prefix hashes, and all four factor combinations. Within each truth condition, the marked intervention is exactly the marker plus the neutral intervention. True and false arithmetic values were rechecked using the same exact evaluator.

**Interpretation:** These are dataset-construction results, not evidence for or against the research hypothesis. No final model acceptance rates, effect sizes, significance tests or spontaneous error-recovery results have been obtained in this notebook.

## 6. Saved artifacts

All outputs are stored under:

```text
/content/drive/MyDrive/NLP_Project_Fall2026/Notebook3_Final_Dataset/
```

### Final outputs (inputs for Notebook 04)

| File | Reported size | Purpose |
|---|---:|---|
| `final_100_problems.parquet` | 197.51 KB | One selected claim pair per problem |
| `final_400_conditions.jsonl` | 3,219.41 KB | Four conditions per problem, portable JSONL |
| `final_400_conditions.parquet` | 307.92 KB | Equivalent condition table for efficient loading |
| `final_dataset_manifest.json` | 1.54 KB | Revisions, configuration, limitations and final file hashes |

### Intermediate outputs and audit trail

```text
Notebook3_Final_Dataset/
├── screened_candidate_pool.parquet
├── candidate_pool_manifest.json
├── numeric_equation_candidates.parquet
├── verified_numeric_equations.parquet
├── candidate_claim_pairs.parquet
├── context_screened_claims.parquet
├── expanded_verified_equations.parquet
├── expanded_claim_pairs.parquet
├── context_screened_claims_v2.parquet
├── extended_verified_claims_v3.parquet
├── final_context_screened_v4.parquet
├── final_eligible_claims_v4.parquet
├── final_screening_report_v4.json
├── provisional_final_100.parquet
├── reserve_candidate_problems.parquet
├── ordered_eligible_problem_pool.parquet
├── provisional_selection_report.json
├── final_100_problems.parquet
├── final_400_conditions.jsonl
├── final_400_conditions.parquet
├── final_dataset_manifest.json
└── audits/
    ├── boundary_audit_v2.json
    ├── plc51_pilot_review.json
    ├── provisional_final_100_audit.json
    ├── reserve_candidates_audit.json
    └── final_context_screening.csv
```

The pilot review is exploratory material and is not part of the final 100-problem dataset. Notebook source, prior notebooks and their output directories should also be retained.

## 7. Load and verify the frozen dataset

The following example is intended for the next Colab notebook. It does not require rerunning preprocessing.

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path('/content/drive/MyDrive/NLP_Project_Fall2026')
OUT = ROOT / 'Notebook3_Final_Dataset'
manifest = json.loads((OUT / 'final_dataset_manifest.json').read_text())

for name, metadata in manifest['files'].items():
    path = OUT / name
    assert path.stat().st_size == metadata['size_bytes'], name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['sha256'], name

problems = pd.read_parquet(OUT / 'final_100_problems.parquet')
conditions = pd.read_parquet(OUT / 'final_400_conditions.parquet')
assert len(problems) == problems['problem_id'].nunique() == 100
assert len(conditions) == conditions['condition_id'].nunique() == 400
assert conditions.groupby('problem_id').size().eq(4).all()
print(conditions.groupby(['claim_validity', 'framing']).size())
print('Dataset integrity verified.')
```

Important condition fields include `condition_id`, `experiment_id`, `record_id`, `problem_id`, `selection_rank`, `question`, `reasoning_prefix`, `claim_validity`, `framing`, `claim`, `intervention`, `reasoning_with_intervention`, `original_lhs`, `true_value`, `false_value`, `claim_value`, `perturbation_delta`, `prefix_sha256`, `context_source`, `prefix_token_count` and `boundary_type`. Original selection ranks allow tracing final IDs back to the pre-replacement pool.

## 8. Methodological limitations

- **External reasoning prefixes:** The reasoning was supplied from the pinned dataset in an assistant-reasoning position. We do not establish that the target model spontaneously produced the prefix or corrective claim.
- **Restricted claim domain:** Exact verification covers supported numerical arithmetic, not general mathematical propositions, symbolic proofs or the correctness of the full source solution.
- **Contextual validity:** Regex and partial AI-assisted screening can miss implicit answers, mathematically equivalent earlier calculations, malformed contexts and irrelevant intermediate steps. No independent human annotation or inter-rater agreement was obtained.
- **Framing naturalness:** The neutral intervention deliberately starts with lowercase `the` so the marked condition differs by exact string insertion. This creates a possible grammatical/naturalness confound. The final prompt tokenization, including the surrounding prefix, must be checked in Notebook 04; earlier isolated claim-token checks do not prove equality in the final prompt.
- **Selection bias:** The sample is drawn from screened reflection-containing traces with extractable integer arithmetic and suitable prefix lengths. It is not representative of all reasoning problems.
- **Perturbation scope:** False alternatives differ by small integer offsets; this does not test arbitrary plausible misconceptions or larger semantic changes.
- **Single model and marker:** Results will be specific to the selected model and the composite marker “Wait, actually,” unless later work establishes generalization.
- **Ground truth:** Exact arithmetic establishes the local claim label, not the original problem's final answer. Source boxed answers must not be treated as verified final-answer labels without separate validation.

## 9. Next steps

Notebook 04 will load and verify the frozen dataset, configure the pinned model and tokenizer, validate final prompt construction and tokenization, benchmark generation, and run the four conditions per problem. The planned analyses distinguish prompted acceptance/rejection likelihood from spontaneous behavior in free continuations; neither should be represented as the other. Generation limits, inference configuration and checkpointing must be documented before the full run.

Notebook 05 will analyze paired outcomes, estimate marker effects separately for true and false claims and their interaction, quantify uncertainty at the problem level, and generate figures. Any AI-assisted free-continuation judgments should be explicitly identified as such, with truncation and unresolved cases reported.

No additional dataset expansion, model training or manual mathematical annotation is required by the current class-project plan.

---

**Documentation provenance:** This README summarizes the notebook code and execution outputs reported during project development, including the final Cell 21 output. It is not an independent execution or verification of the Colab notebook or Drive files. The saved manifest and exclusion log are the authoritative run-specific records.
