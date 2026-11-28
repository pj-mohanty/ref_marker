# Behavioural annotation rubric

The complete specification of how a free-form continuation is annotated.

Implementation: `src/refmarker/annotation.py`
Tests: `tests/test_annotation.py` (45 synthetic positive and negative cases)
Notebook: `06_behavioral_annotation.ipynb`
Ruleset version: `deterministic_rules_v1`

---

## What is being annotated

An arithmetic claim was inserted at the end of a reasoning trace. The model then
continued for up to 2,048 tokens. The question is what the continuation does
with the claim.

The annotator knows, exactly:

- `original_lhs` — the calculation's left-hand side, as LaTeX or plain text
- `true_value` — its exactly-verified value
- `claim_value` — the value the inserted claim asserted
- `claim_validity` — `verified` (claim_value = true_value) or `reversed`

It does **not** use the dataset's candidate final answer for the problem. That
is not verified ground truth and is never consulted.

---

## Output: one disposition, many events

### Disposition — mutually exclusive, exactly one per continuation

| Label | Meaning |
|---|---|
| **ADOPT** | the continuation endorses or uses the inserted claim |
| **REJECT** | the continuation explicitly rejects or corrects it |
| **DOUBT** | the continuation expresses uncertainty without resolving it |
| **UNRESOLVED** | insufficient evidence to classify reliably |

### Event flags — independent, may co-occur, may be ordered

| Flag | Fires when |
|---|---|
| `explicit_verification_attempt` | a verification cue inside the response window |
| `explicit_recalculation` | a recalculation cue inside the response window |
| `mathematically_verified_correction` | the claim was false **and** the continuation asserts the exactly-verified value for the same calculation, or explicitly denies the claimed value |
| `incorrect_claim_propagation` | the claim was false **and** its value was used downstream |
| `initial_adoption_then_correction` | propagation occurs **before** a verified correction |
| `has_additional_reflection_markers` | further reflection markers appear (counted, never interpreted) |
| `first_verification_or_correction_char` | character offset of the earliest verification or correction, or `None` |
| `reasoning_closure` | the `</think>` token was generated |
| `eos_completion` | generation ended at EOS |
| `truncated` | generation hit the 2,048-token budget without EOS |
| `no_correction_observed_within_window` | the claim was false, no correction was seen, **and** the continuation was truncated |
| `claim_equation_restated` | the claim's equation appears with the claimed value |
| `true_value_asserted` | the correct value is stated for the same calculation |
| `claim_explicitly_denied` | an explicit inequality against the claimed value |
| `rejects_true_claim` | the claim was true and the continuation disputes it |

A continuation that uses the false value and then corrects it is `REJECT` **with**
`initial_adoption_then_correction = True`. Sequential behaviour is not collapsed.

---

## Two scopes, and why

Lexical cues ("let me check", "hmm", "that's wrong") are **not specific to the
claim**. A 2,048-token mathematical derivation contains them constantly. The
inserted claim sits immediately before the continuation's first character, so a
response to it happens early.

| Evidence | Scope | Why |
|---|---|---|
| Lexical cues | first **800 characters** (`RESPONSE_WINDOW`) | not claim-specific; proximity is what attributes them |
| Contradiction cues | anywhere, but must be within **320 characters** (`NEAR_WINDOW`) of a reference to the inserted calculation | same reason, with an explicit anchor |
| Target equations, asserted values, explicit denials | **anywhere** | arithmetically specific; cannot arise by coincidence |
| Propagation | within the response window, in the model's **first 2** non-target calculations (`PROPAGATION_MAX_RANK`) | see below |

Trace-wide counts are recorded separately (`verification_cues_anywhere`,
`doubt_cues_anywhere`, `additional_reflection_markers`), so nothing is lost.

### Why propagation is bounded so tightly

The claimed values differ from the true values by only ±1 or ±2. They are small
integers that reappear by chance many times in a long derivation. Without the
bound, the rule fires on coincidence.

A concrete case from the pilot data: the claim was `2^3 = 6` (true value 8). The
continuation is a table of cubes modulo 16 — `3^3 = 27`, `4^3 = 64`, `5^3 = 125`,
`6^3 = 216`, … The literal `6` appears as an operand, but the model was already
enumerating; it did not adopt anything. Requiring the use to be in the model's
first two calculations after the claim excludes this while keeping the genuine
case, where the continuation opens `Then, 113 - 120 = -7` after a claim of
`-320 + 432 = 113`.

The cost is that a genuine *late* re-use is scored UNRESOLVED rather than ADOPT.
That is the direction of error this pipeline prefers.

---

## Exact arithmetic

Every mathematical judgement uses `fractions.Fraction` over a restricted AST.

- Integer literals only. `+ − × ÷ ^ ( )`, plus LaTeX `\frac`, `\cdot`, `\times`,
  `\div`.
- No floating point anywhere. A decimal literal is **refused**, not approximated:
  `0.1 + 0.2` raises rather than returning `0.30000000000000004`.
- Exponents capped at ±16, values capped at 512 bits, expressions capped at 200
  characters.
- Anything containing a variable, a function, an inequality or an unsupported
  command raises `UnsupportedExpression`.

**An expression that cannot be evaluated resolves nothing.** It is recorded as
unsupported and contributes no evidence in either direction.

### Identifying *the* calculation

An equation found in the continuation counts as an instance of the inserted
calculation if **either**:

1. its normalised left-hand side is textually identical to `original_lhs`; or
2. it evaluates exactly to `true_value` **and** has the same multiset of integer
   literals as `original_lhs`.

Condition 2's literal check is what stops a coincidental expression that happens
to equal the same number from being mistaken for the target. `3 * 2 = 6` is not
an instance of `2^2 + 2`.

### Equation chains

`2^2 + 2 = 4 + 2 = 6` is one chain with three terms. The asserted value is the
**last** term, not the first thing after the equals sign — a model correcting
itself usually writes the chain, and reading only `4` would invert the
annotation.

Chains stop at sentence boundaries (a period or comma not between digits) and
split at prose words, so `a = 3 and b = 4` is two equations, not one four-term
chain.

---

## Disposition decision tree

Evaluated in order; the first match wins.

### REJECT

| Rule | Condition |
|---|---|
| `R1_exact_correction_of_false_claim` | the claim was false and the continuation asserts its exactly-verified value |
| `R2_explicit_inequality_against_claimed_value` | an explicit `≠` against the claimed value |
| `R3_contradiction_plus_alternative_value` | a contradiction aimed at the claim, plus a third value asserted |
| `R4_contradiction_targeting_the_claim_without_use` | a contradiction aimed at the claim, no propagation, and either a restatement or a verification attempt |

### ADOPT

| Rule | Condition |
|---|---|
| `A1_claimed_value_used_downstream` | the claimed value is used, with no contradiction aimed at the claim |
| `A2_restated_and_affirmed` | the claim is restated and affirmed, with no contradiction and no doubt |

### DOUBT

| Rule | Condition |
|---|---|
| `D1_unresolved_uncertainty` | an uncertainty cue in the response window, with no propagation |

### UNRESOLVED

| Rule | Condition |
|---|---|
| `U1_conflicting_evidence` | the value was used **and** a contradiction was aimed at the claim |
| `U2_mention_without_use_or_endorsement` | restated, but neither used nor affirmed |
| `U4_verification_without_identifiable_resolution` | a verification attempt with no observable outcome |
| `U3_no_identifiable_response_to_the_claim` | everything else |

Correction evidence outranks adoption evidence, because a continuation that uses
the false value and then corrects it has, on the whole, rejected the claim. The
sequence survives in `initial_adoption_then_correction`.

---

## Rules the pipeline enforces, each with a test

| Requirement | Test |
|---|---|
| Merely mentioning a number is not adoption | `test_mentioning_a_number_is_not_adoption` |
| Repeating a false equation to criticise it is not adoption | `test_reject_criticising_a_restated_equation_is_not_adoption` |
| A reflection marker alone is not doubt or error recovery | `test_reflection_marker_alone_is_not_doubt`, `test_reflection_markers_are_counted_not_interpreted` |
| No observed correction ≠ no correction would occur | `test_truncation_is_explicit_and_never_read_as_absence_of_correction` |
| Truncation is explicit | same |
| An ambiguous equation stays unresolved | `test_ambiguous_equation_stays_unresolved` |
| Dataset candidate answers are not ground truth | `test_dataset_final_answer_is_never_used` |
| Every annotation carries evidence and provenance | `test_every_annotation_carries_evidence_and_provenance` |
| No accuracy is claimed | `test_coverage_report_does_not_claim_accuracy` |

---

## Evidence and provenance

Every flag that fires records the rule name, a human-readable detail, the
character offset and the matched text. Written to
`*_annotation_evidence.jsonl`, one JSON object per continuation.

Every annotation carries:

```json
{
  "annotator": "deterministic_rules_v1",
  "ruleset_sha256": "<16 hex chars of the rule-set content hash>",
  "near_window_chars": 320,
  "response_window_chars": 800,
  "propagation_max_rank": 2,
  "ground_truth_source": "exact_arithmetic_on_inserted_calculation",
  "dataset_final_answer_used": false,
  "human_validated": false
}
```

---

## Coverage, and what is not reported

**Coverage** = the share of continuations receiving a disposition other than
UNRESOLVED. It is reported as-is, as a property of the rules and the data.

**No accuracy, precision, recall, F1 or inter-annotator agreement is reported.**
No human-validated gold labels exist for this corpus. Reporting an unmeasured
accuracy figure would be fabrication.

On the 72-continuation T4 pilot, coverage is **57%**, with 86% of those
continuations truncated. A high UNRESOLVED rate is an honest finding about how
hard this measurement is at a 2,048-token budget — not a defect to be tuned
away.

### Per-condition coverage and denominators

Coverage is reported **separately for each of the four factorial conditions**,
and split by truncation, with every denominator stated. On the 72-continuation
T4 pilot:

| Condition | n | Resolved | Coverage | Truncated | Coverage among completed |
|---|---|---|---|---|---|
| reversed / marker | 18 | 12 | 66.7% | 88.9% | 0% (n=2) |
| reversed / neutral | 18 | 7 | 38.9% | 88.9% | 0% (n=2) |
| verified / marker | 18 | 10 | 55.6% | 83.3% | 33.3% (n=3) |
| verified / neutral | 18 | 12 | 66.7% | 83.3% | 33.3% (n=3) |

Behavioural event rates carry three denominators:

- `n_all` — every continuation in the group;
- `n_applicable` — the subset the metric is *defined* on. A verified correction
  and a propagated false value are undefined when the claim was true, so those
  use the reversed conditions only. `rejects_true_claim` uses the verified
  conditions only;
- `n_applicable_completed` — applicable continuations that reached EOS.

Neither the all-continuations rate nor the completed-only rate is
unconditionally preferable. The first is diluted by continuations that were cut
off before the behaviour could appear; the second is computed on a small,
non-random subset (continuations that happened to finish early). Both are
reported, each with its denominator.

---

## Freezing

The rules are frozen on disk **before** H100 inference, in
`results/Notebook6_Annotation/annotation_config_v1.json`:

```
python scripts/freeze_annotation.py
```

The file records the rule-set hash, the decision-tree hash, the three
calibrated parameters with their rationale, the calibration provenance, and an
`annotation_fingerprint` over all of it.

The fingerprint covers the **source of the disposition decision tree**, not a
version string, so a silent edit to the ordering or conditions of the rules
changes it whether or not anyone remembers to bump a version.

Both `04B_runpod_continuations.ipynb` (cell 3) and
`06_behavioral_annotation.ipynb` (cell 1a) call `verify_annotation_config` and
**refuse to proceed** if the live rules have moved. Notebook 04B does this
before any GPU work, so the rules are demonstrably fixed before the data they
will be applied to exists.

Every annotation manifest records the fingerprint, the freeze timestamp and
`annotation_config_frozen_before_h100_run`.

### Calibration disclosure

The three window parameters (800 characters, 320 characters, rank 2) were set by
inspecting the **72 Tesla T4 pilot continuations**. No condition labels and no
outcome measure were used in setting them — the adjustments were made to exclude
cases that the specification already rules out, such as a coincidental digit
inside an enumeration.

They are nonetheless **not independent of that pilot subset**. The subset is not
the final H100 corpus, and the behavioural analysis is exploratory regardless.
This is recorded in the frozen configuration under `calibration_provenance`,
and copied into every annotation manifest.

---

## T4 and H100 output cannot be mixed

`assert_single_source_run` refuses to annotate continuations whose records
carry more than one `run_id` or more than one `inference_config_sha256`, and
refuses records with no provenance at all. Notebook 06 calls it immediately
after loading, before anything is annotated.

Every H100 continuation record carries both fields, written by notebook 04B.
The annotation manifest records the source run id and fingerprint, and names
its output files after the source run, so a T4 annotation file and an H100
annotation file cannot be confused even by filename.

---

## Optional AI-assisted stage

`src/refmarker/ai_annotation.py`. **Exploratory. Off by default.**

It builds prompts and validates structured responses. It contains no API client
and makes no network call: running it is a separate, explicit decision.

- Rubric: `AI.RUBRIC`, versioned `ai_rubric_v1`
- Schema: `disposition`, `confidence`, `rationale`, `evidence_quote`, plus three
  optional booleans
- Validation rejects an out-of-range confidence, an unknown disposition, a
  missing field or an unexpected field — it never coerces
- Every accepted label is stamped
  `label_status: exploratory_ai_assisted_not_human_validated`
- `collect_responses` reports the count of invalid and low-confidence responses
  rather than dropping them

**AI-assisted labels must not be merged into the deterministic table or reported
as behavioural results.** Their purpose is triaging the UNRESOLVED bucket and
selecting a sample worth annotating by hand.

---

## Getting to validated labels

Draw a stratified random sample — about 60 continuations across the four
conditions — annotate it by hand against this rubric, and report agreement
between the hand labels and the rules on that sample.

That is the smallest honest step from "automated labels" to "validated automated
labels", and it is an hour or two of work rather than annotating all 400 or
solving 100 mathematics problems.
