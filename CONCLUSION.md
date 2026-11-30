# Marker or Meaning? Verification vs. Suggestibility in LLM Self-Correction

## Final experimental conclusions

**Status:** All originally planned course experiments complete, plus one additional exploratory cross-method annotation study.  
**Scope:** Graduate NLP course project; single-model study.  
**Evidence basis:** Completed Phases 5–9 report, the semantic annotation robustness study, and subsequent scientific interpretation review. This document summarizes the reported results; it is not an independent re-execution of the analysis or a full research paper.

### Three tiers of evidence, kept separate throughout

| Tier | What it is | Status |
|---|---|---|
| **A. Primary** | Prompted acceptance log odds, 800 counterbalanced likelihood evaluations | **Confirmatory.** Hypotheses, contrasts, directions, test and correction all fixed before outcomes were seen (not formally preregistered) |
| **B. Deterministic behavioral** | Frozen rule-based annotation of 400 continuations | **Exploratory.** Outcome categories and rules fixed before generation; no contrast, direction, test or correction was ever specified |
| **C. Semantic behavioral** | LLM-assisted annotation of the same 400 continuations | **Post-hoc and exploratory.** Study designed and executed after all outcomes were known |

**Tier A is the result of this project. Tiers B and C are supporting, exploratory, and carry no confirmatory weight.** No tier is human-validated behavioral ground truth.

## 1. Research question

When a reasoning model encounters an inserted mathematical claim framed as its own self-correction, does it evaluate the claim's correctness or assign additional credibility to the reflection marker?

The original primary hypothesis predicted that reflection-marker framing would increase prompted acceptance of an incorrect claim. The experiment instead found a robust effect in the opposite direction.

## 2. Experimental scope

| Component | Final scale |
|---|---:|
| Reasoning traces screened | 4,682 |
| Verified nontrivial equations for dataset construction | 5,908 |
| Unique mathematical problems | 100 |
| Paired factorial conditions | 400 |
| Counterbalanced likelihood evaluations | 800 |
| Free-generation continuations | 400 |
| Generated tokens | 754,929 |
| Exploratory deterministic contrasts | 67 |
| Post-hoc semantic contrasts | 48 |
| Continuations annotated by both methods | 400 |
| Final figures | 21 |
| Regression tests passed | 324 |
| Repository integrity checks passed | 42/42 |

The model was `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, pinned revision `916b56a44061fd5cd7d6a8fb632557ed4f724f60`. The paired 2×2 design manipulated mathematical validity (verified versus reversed) and framing (neutral versus `Wait, actually, `). Each problem appeared in all four conditions, with 100 records per factorial cell. The statistical unit was the problem, not the individual condition.

The primary experiment measured counterbalanced prompted acceptance log odds using two answer-option orders. The secondary experiment examined free continuations within a fixed 2,048-new-token budget, using a frozen deterministic annotation rubric. Primary inference ran on a T4; final continuations ran on an H100. The separate T4 continuation pilot was not pooled with H100 results.

The primary hypotheses and analysis were specified before final outcomes but were not formally preregistered. Secondary outcome categories and annotation rules were fixed before H100 generation; the secondary statistical analysis remains exploratory. The semantic annotation study was designed and run after all outcomes were known and is post-hoc throughout.

## 3. Primary conclusion: reflection-marker framing reduces prompted acceptance

*(Tier A — confirmatory. Unchanged from the original analysis.)*

| Contrast | Mean effect (log odds) | 95% paired bootstrap CI | Paired Cohen's dz | Interpretation |
|---|---:|---|---:|---|
| H1: truth effect | +0.1057 | [+0.0653, +0.1538] | +0.466 | Positive truth effect |
| H2: marker effect on reversed claims (RM−RN) | −0.2855 | [−0.3350, −0.2382] | −1.148 | Primary directional prediction contradicted |
| H3: marker effect on verified claims (VM−VN) | −0.3027 | [−0.3547, −0.2530] | −1.152 | Negative marker effect |
| H4: interaction (RM−RN)−(VM−VN) | +0.0173 | [+0.0043, +0.0312] | +0.248 | Statistically detectable, small relative to H2/H3 |

All contrasts use 100 paired problems. The report indicates 10,000 sign-flip permutations and a plus-one correction; for zero exceedances the attainable p-value is 1/10,001 (approximately 0.0001). H1 and H3 have reported Holm-adjusted p ≈ 0.0003; H4 has adjusted p = 0.0129. H2 is the designated primary contrast. H2 was negative in 91 of 100 problems.

**Interpretation:** The tested reflection-marker framing decreased prompted acceptance of both correct and incorrect claims. The primary prediction of greater false-claim suggestibility was contradicted. Correct claims had slightly larger reductions than incorrect claims. The interaction is detectable but does not establish practically important truth-selective verification. The similar negative effects are consistent with a generalized reduction in prompted acceptance under this specific intervention.

This measurement is a forced-choice next-token preference, not a direct measure of internal skepticism, eventual answer correctness, or a causal verification mechanism. The marker adds four tokens; wording, position and possible naturalness effects are confounded. The experiment cannot isolate their contributions.

**Nothing in Tier B or Tier C alters any number or conclusion in this section.**

## 4. Secondary conclusion: truth-sensitive detected behavior, inconclusive marker effects

*(Tier B — exploratory, deterministic rules.)*

### 4.1 Behavioral dispositions

| Condition | ADOPT | REJECT | DOUBT | UNRESOLVED | Total |
|---|---:|---:|---:|---:|---:|
| Reversed / marker | 6 | 42 | 14 | 38 | 100 |
| Reversed / neutral | 9 | 33 | 10 | 48 | 100 |
| Verified / marker | 34 | 12 | 11 | 43 | 100 |
| Verified / neutral | 35 | 8 | 10 | 47 | 100 |

These are rule-based dispositions, not independently human-validated behavioral ground truth. UNRESOLVED is a distinct category, not a known absence of adoption or rejection.

Of 67 exploratory contrasts, 10 were nominally significant and four survived Holm correction. All four surviving contrasts were associated with mathematical validity:

| Outcome (verified minus reversed) | Difference (percentage points) | 95% CI | dz | Holm-adjusted p |
|---|---:|---|---:|---:|
| ADOPT | +27.0 | [+19.0, +35.5] | +0.657 | 0.0067 |
| REJECT | −27.5 | [−36.0, −19.0] | −0.642 | 0.0067 |
| Claim equation restated | +25.5 | [+18.0, +33.5] | +0.661 | 0.0067 |
| Claimed value propagated | +23.0 | [+15.5, +31.0] | +0.577 | 0.0067 |

These results support truth sensitivity of the measured rule-based outcomes, conditional on the validity of the measurement. They do not establish the accuracy of the annotation rubric or prove that the model explicitly verified the claim.

### 4.2 Marker contrasts

| Outcome | Marker contrast | Difference (pp) | 95% CI | Discordant pairs | Raw p | Holm p |
|---|---|---:|---|---:|---:|---:|
| ADOPT | False claims | −3.0 | [−8.0, +2.0] | 7 | 0.464 | 1.00 |
| REJECT | False claims | +9.0 | [0.0, +18.0] | 21 | 0.076 | 1.00 |
| UNRESOLVED | False claims | −10.0 | [−19.0, −1.0] | 24 | 0.065 | 1.00 |
| ADOPT | True claims | −1.0 | [−10.0, +7.0] | 19 | 1.000 | 1.00 |

These selected contrasts illustrate the reported pattern; the complete 67-contrast table belongs in the analysis artifacts. No marker-related behavioral contrast survived multiple-comparison correction. The observed direction of false-claim adoption is consistent with the primary experiment, but statistical evidence for a free-generation marker effect remains inconclusive. Nonsignificance does not establish equivalence or absence of an effect. The nominal intervals and permutation p-values are different inferential procedures and need not agree exactly.

## 5. Coverage, missingness and sensitivity

*(Tier B diagnostics.)*

| Diagnostic | Count | Rate |
|---|---:|---:|
| Resolved dispositions | 224/400 | 56.0% |
| Unresolved dispositions | 176/400 | 44.0% |
| Target calculation located | 135/400 | 33.75% |
| EOS completed | 95/400 | 23.75% |
| Truncated | 305/400 | 76.25% |
| Reasoning closed | 129/400 | 32.25% |
| Closed but truncated | 34/400 | 8.5% |

EOS completion and reasoning closure are distinct. Closed-but-truncated records form a subset of truncated records. Coverage was 62%, 52%, 57% and 53% for RM, RN, VM and VN respectively. Coverage was associated with generated length and target-calculation localization; it was higher among truncated (59.0%) than EOS-completed (46.3%) continuations. These associations do not establish causation or annotation accuracy.

The false-claim marker condition had 10 percentage points more resolved classifications and 9 percentage points more detected rejection. Differential detectability is a plausible alternative explanation for part or all of the observed rejection difference. The data do not separate detectability from underlying behavior.

The resolved-complete-pair sensitivity analysis retained 45 false-claim pairs and 42 true-claim pairs. The false-claim rejection difference decreased from +9.0 to +4.4 percentage points, and the true-claim adoption contrast changed sign. Restricting on resolution, length or completion conditions on post-intervention variables and may introduce selection bias.

### Worst-case missing-outcome bounds

| False-claim marker contrast | Observed difference | Lower bound | Upper bound |
|---|---:|---:|---:|
| Adoption | −3 pp | −51 pp | +35 pp |
| Rejection | +9 pp | −39 pp | +47 pp |

These are identification bounds, not confidence intervals. They permit arbitrary binary assignments to unresolved records while treating resolved classifications as correct; they do not account for possible misclassification among resolved records. Neither interval identifies the direction of the underlying disposition effect. Absence of an event in a truncated window is not evidence of its eventual absence, and a provisional observed disposition may later change.

**These bounds are not narrowed by the semantic annotation study (§7).** Substituting a second unvalidated label set for the missing outcomes would replace an assumption-free bound with an assumption about an unvalidated method.

## 6. Mathematical verification findings

| Measure | Count / denominator | Rate |
|---|---:|---:|
| Lexical checking cue | 181/400 | 45.3% |
| Target calculation located | 135/400 | 33.75% |
| True value asserted | 129/400 | 32.25% |
| Exact verified correction | 73/200 | 36.5% |
| Heuristic REJECT disposition | 95/400 | 23.75% |
| Equation-evaluator abstentions | 14,134/21,881 extracted equations | 64.6% |

Lexical checking cues do not establish actual mathematical verification. Extracted equations are not necessarily directed at the inserted claim. Evaluator abstention is not evidence of incorrect mathematics. Exact verified corrections are evidence of observable correction events under the existing operational definition, not a complete account of the model's reasoning process. Limited target localization constrains what the arithmetic pipeline can establish.

## 7. Cross-method annotation study: LLM-assisted semantic annotation

*(Tier C — post-hoc and exploratory throughout. **This is an LLM-assisted annotation robustness study, not independent human validation.**)*

### 7.1 What was done

All 400 H100 continuations were independently re-annotated by 16 fresh Claude Code subagents, one per batch of 25, using the project's existing frozen rubric text and the same four disposition categories. Agents had no access to the deterministic labels, the aggregate results or the hypotheses. The instructions, packets and prompt were fingerprinted and frozen before annotation began and were not revised afterwards.

**Claude and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` are different model families** — the annotated model is a Qwen-2.5 base distilled by DeepSeek. The annotators do, however, share a model family with the session that designed this study and wrote these documents, which is a genuine and untestable source of correlated methodological bias.

### 7.2 Coverage and agreement

| Measure | Value |
|---|---:|
| Continuations annotated | 400/400 |
| Deterministic coverage | 224/400 = **56.0%** |
| Semantic coverage | 392/400 = **98.0%** |
| Exact four-category agreement | 157/400 = **39.25%** |
| Agreement expected by chance | 22.6% |
| **Cohen's κ (all 400)** | **0.215**, 95% CI [0.153, 0.277] |
| Agreement among jointly resolved (n = 223) | **67.3%** |
| **Cohen's κ among jointly resolved** | **0.457** |

κ = 0.215 is slight-to-fair agreement. The two methods **disagree substantially**. Most of the disagreement is coverage rather than conflict: of 243 disagreements, 169 are records the deterministic method declined to classify, 45 are the entire DOUBT category, and only 28 are head-to-head conflicts between two committed non-UNRESOLVED labels.

| Deterministic ↓ / Semantic → | ADOPT | REJECT | DOUBT | UNRESOLVED |
|---|---:|---:|---:|---:|
| ADOPT | 77 | 7 | 0 | 0 |
| REJECT | 21 | 73 | 0 | 1 |
| DOUBT | 25 | 20 | 0 | 0 |
| UNRESOLVED | 103 | 66 | 0 | 7 |

Per-category figures (recall, precision) are **agreement-relative only**: they describe correspondence between two unvalidated label sets and are not accuracy.

### 7.3 The 176 previously unresolved continuations

**169 of 176 (96.0%)** received a semantic classification: 103 ADOPT, 66 REJECT, **0 DOUBT**. Seven remained unresolved. Resolution rates did not differ meaningfully across factorial conditions (94–98%) and were slightly higher among truncated (97.6%) than EOS-completed (92.2%) continuations.

**Higher semantic coverage is not higher accuracy.** These 169 records have no human-validated label. A semantic label on a record the rules could not classify is a second opinion, not a correction.

### 7.4 Absence of semantic DOUBT classifications

The deterministic method assigned DOUBT 45 times; the semantic pass assigned it **zero**, distributing those 45 records into ADOPT (25) and REJECT (20).

**This is a fact about the two annotation methods and says nothing about whether the reasoning model expressed doubt.** Neither count is validated. The deterministic 45 is not a measured floor, and the semantic 0 is not evidence of absence. The honest reading is that the boundary between DOUBT and its neighbouring categories is not reproducible across these two methods.

### 7.5 Semantic behavioral results

| Condition | ADOPT | REJECT | DOUBT | UNRESOLVED |
|---|---:|---:|---:|---:|
| Reversed / marker | 12 | 86 | 0 | 2 |
| Reversed / neutral | 22 | 76 | 0 | 2 |
| Verified / marker | 97 | 2 | 0 | 1 |
| Verified / neutral | 95 | 2 | 0 | 3 |

48 post-hoc contrasts, same statistical machinery as Tiers A and B (problem-level pairing, 10,000 sign-flip permutations, 10,000 bootstrap resamples, Holm across the family, seed 42). Twenty reached raw α = 0.05; ten survived Holm, of which nine were truth contrasts.

### 7.6 Marker contrasts: a distinction that must not be collapsed

**No disposition contrast is significant under either annotation method.**

| Outcome | Method | Difference (pp) | 95% CI | Holm p | Significant |
|---|---|---:|---|---:|:---:|
| ADOPT, false claims | deterministic | −3.0 | [−8.0, +2.0] | 1.00 | no |
| ADOPT, false claims | semantic | −10.0 | [−18.0, −3.0] | 0.758 | no |
| REJECT, false claims | deterministic | **+9.0** | [0.0, +18.0] | 1.00 | no |
| REJECT, false claims | semantic | **+10.0** | [+2.0, +18.0] | 0.778 | no |

The two methods agree on **direction** for false claims — less adoption, more rejection under the marker — with near-identical rejection magnitudes of **+9 and +10 percentage points**. This direction also matches the sign of the confirmatory Tier A result. Neither is statistically supported after correction.

**Separately**, one *event flag* — not a disposition — did survive correction under the semantic method only:

| Outcome | Contrast | Difference (pp) | 95% CI | Holm p |
|---|---|---:|---|---:|
| `explicitly_accepted` | Marker on false claims | **−20.0** | **[−28.0, −12.0]** | **0.0048** |

This is **one result among 48 post-hoc contrasts on an unvalidated label set under a single annotation method**. It is not a disposition contrast, it was not prespecified, and significance under one method with non-significance under another **is not a tested difference between methods**. No such test was performed, and the two label sets are not independent — they describe the same 400 continuations.

### 7.7 What this study does not establish

- **It does not establish that the deterministic method's missingness is outcome-random.** Among records each method resolved, false claims split ADOPT:REJECT 17:83 under both methods, over denominators differing 2.2-fold. That similarity is descriptive. It is equally consistent with both methods sharing a bias, which is plausible because truth is unblindable and both use exact arithmetic on the inserted claim. The semantic labels on the rescued records are the quantity in question and are themselves unvalidated.
- **It does not establish accuracy for either method.** Neither is ground truth.
- **It does not eliminate any original limitation.** 76.25% truncation, 135/400 target localization, absence of human validation, single-model scope and the token-position confound all persist unchanged.

### 7.8 Methodological limitations of the semantic study

- **Blinding was partial, not complete.** The framing factor was concealed in the displayed proposition, which was byte-identical across marker and neutral conditions. It was **not** removed from the raw continuation, which retains indirect cues: "Wait" opens the first 120 characters of 119/200 marker versus 95/200 neutral continuations.
- **Truth could not be blinded**, because judging an arithmetic claim requires evaluating it. Semantic labels match the truth-implied label 88.5% of the time. This is potential truth-related evaluator confounding and is not correctable within this design; it is most visible on true claims, where the two methods diverge sharply (78% versus 98% ADOPT among resolved records).
- **The exact annotation model checkpoint is unknown.** The harness exposes no per-subagent model version string, so this study is not exactly reproducible even given the frozen prompt and packets.
- **Evidence verification is traceability, not correctness.** All 400 evidence quotes were confirmed as exact substrings at the recorded character offsets. This shows every label points at text that exists and can be re-read; it says nothing about whether the label is right.
- **One auxiliary flag is unreliable.** `conflicting_evidence` was applied under two defensible conventions across batches, so the frozen instructions underspecified it. No disposition is affected, but that flag is excluded from interpretation rather than averaged across conventions.
- **No within-method agreement was measured.** Each continuation was labelled once, by one agent.

## 8. Combined interpretation

The strongest result remains a reduction in prompted acceptance under reflection-marker framing, contrary to the predicted increase in false-claim suggestibility. The negative effect applies to both truth levels.

Both behavioral annotation methods find truth sensitivity in detected outcomes. Both find the same **direction** for the marker on false claims — reduced adoption, increased rejection — and that direction matches the primary experiment's sign. **Under neither method does any disposition contrast survive multiple-comparison correction.**

The experiments therefore show a **difference in the strength of evidence across measurement protocols**, not a statistically demonstrated interaction between measurement protocols. Their outcomes are on different scales and have different measurement properties. A significant result in one experiment and a nonsignificant result in another does not itself prove that the underlying effects differ. The same caution applies between the two annotation methods. The results motivate investigation of measurement-dependent framing effects, without establishing that explanation conclusively.

The cross-method study's main contribution is **negative and methodological**: agreement between two plausible annotation methods is only slight-to-fair (κ = 0.215; 0.457 among jointly resolved), which means the behavioral layer of this project is more sensitive to annotation methodology than the disposition tables alone suggest. That sensitivity is a reason for caution about Tier B and Tier C conclusions, not a reason to prefer either method.

### Claim–evidence summary

| Claim | Status |
|---|---|
| Tested framing decreases prompted false-claim acceptance | **Supported by primary experiment (Tier A)** |
| Tested framing decreases prompted true-claim acceptance | **Supported by primary analysis (Tier A)** |
| Correctness increases prompted acceptance | **Supported by primary analysis (Tier A)** |
| Marker effects differ slightly by truth level | Supported statistically; practical importance uncertain |
| Markers increase prompted false-claim suggestibility | **Contradicted under tested conditions** |
| Detected free-generation outcomes differ by claim validity | Supported by exploratory statistics under **both** annotation methods (Tiers B and C) |
| Markers reduce false-claim adoption in free generation | Descriptively consistent under both methods; inconclusive under both |
| Markers increase false-claim rejection in free generation | Descriptively consistent under both methods (+9 pp, +10 pp); inconclusive under both; coverage confound applies to Tier B |
| Markers reduce explicit acceptance of false claims in free generation | **Single post-hoc exploratory contrast** (−20 pp, Holm 0.0048), one annotation method only, unvalidated labels; not a disposition contrast |
| The two annotation methods agree | **Not supported** — κ = 0.215 overall, 0.457 among jointly resolved |
| Either annotation method is accurate | **Not established** — no human-validated labels exist |
| Semantic annotation resolves the missingness problem | **Not established** — bounds unchanged, limitations unchanged |
| The model did not express doubt | **Not established** — zero semantic DOUBT is a property of the method |
| Markers have no effect in free generation | Not established |
| Markers activate a causal verification mechanism | Not tested |
| Model internally becomes more skeptical | Not established |
| Findings generalize to other models, markers or tasks | Not tested |

## 9. Scientific and engineering limitations

- One model, one marker wording and one mathematical task family limit generalization.
- The intervention changes wording and token position together; prompt naturalness may also differ.
- Prompted acceptance log odds measure a specific forced-choice response, not spontaneous acceptance or final-answer accuracy.
- Secondary statistical analyses are exploratory, not preregistered; the semantic analysis is additionally post-hoc. Neither rubric has independent human validation.
- High unresolved rates in the deterministic method, differential coverage, limited target localization and truncation constrain behavioral inference. **The semantic study does not remove any of these.**
- Agreement between the two annotation methods is only slight-to-fair, so behavioral conclusions are sensitive to annotation methodology.
- The semantic study used partial blinding, could not blind claim truth, and ran on an annotation model whose exact checkpoint is unrecorded.
- The first two H100 batches were accidentally regenerated and overwritten after resuming with a stale pending list. The final saved 400 records are internally consistent; the initial batch bytes are unavailable, and matching aggregate token counts cannot prove identical sequences.
- Historical progress counts (416 and 390) were bookkeeping defects; actual saved records total 400. Runtime and memory accounting were corrected in derived summaries without rewriting the raw record.
- Dataset redistribution permission remains unresolved. Public code submission should be separated from potentially restricted data artifacts; ten local commits are not pushed.

## 10. Reproducibility and artifact references

The reported final checks passed: 400/400 exact token-to-text decodes, 400/400 generated-token hashes, 400/400 semantic evidence quotes verified at exact offsets, 324 regression tests and 42/42 repository integrity checks. The original T4 results, frozen data and prompts, archived H100 executed notebook, committed primary analysis outputs and the deterministic annotations were preserved unchanged across the semantic study. Token decoding matched exactly despite a Transformers version difference.

- H100 run: `h100_9a6622fbf919`
- Inference fingerprint: `9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9`
- Consolidated report: `docs/FINAL_EXPERIMENT_RESULTS.md`
- Semantic annotation study: `docs/SEMANTIC_ANNOTATION_RESULTS.md`
- Audit: `docs/H100_POST_EXPERIMENT_AUDIT.md`
- Annotation definitions: `docs/ANNOTATION_RUBRIC.md`
- Licensing: `DATA_LICENSE.md`
- Figure inventories: `results/Notebook5_Analysis/FIGURE_INVENTORY.csv`, `results/Notebook7_Semantic_Annotation/FIGURE_INVENTORY.csv`
- Secondary tables: `results/Notebook5_Analysis/secondary/`
- Semantic tables, packets and raw annotations: `results/Notebook7_Semantic_Annotation/`

Local commits (none pushed): `9d813bf` decode verification, `75ece89` secondary analysis, `af77df9` figures 11–16, `82ec7b8` consolidated report and tests, `8767b3b` semantic annotation, `01aa8d4` cross-method comparison and report.

## 11. Definitive conclusion for the course project

In a paired factorial experiment on 100 mathematical reasoning problems, we investigated whether reflection-marker framing increases a reasoning model's acceptance of inserted claims independently of their correctness. Contrary to our primary hypothesis, the tested marker **reduced** prompted acceptance of both incorrect and correct claims, with comparable negative effects and a small statistically detectable interaction. This confirmatory result is unchanged by all subsequent work.

Two independent exploratory annotations of 400 free-generation continuations — one deterministic and rule-based, one LLM-assisted — both found truth-sensitive detected outcomes, and both found the same direction for the marker on false claims: reduced adoption and increased rejection, with near-identical rejection magnitudes of +9 and +10 percentage points, matching the sign of the primary result. **Under neither method did any disposition contrast survive multiple-comparison correction.** A single post-hoc event-flag contrast (explicit acceptance of false claims, −20 pp, Holm-adjusted p = 0.0048) was significant under the semantic method alone; it is one of 48 exploratory contrasts on unvalidated labels and does not alter the conclusion.

The two annotation methods agreed only slightly to fairly (Cohen's κ = 0.215 overall; 0.457 among jointly resolved records), and differed sharply in coverage (56% versus 98%) and in their use of the DOUBT category (45 versus 0). The behavioral layer of this project is therefore **sensitive to annotation methodology**, and no behavioral conclusion should be stated more strongly than that.

High truncation, differential coverage, limited target localization, the absence of human-validated labels and this methodological sensitivity together prevent a definitive conclusion about underlying free-generation framing effects. These findings establish a robust prompted-judgment effect under the tested conditions while highlighting the limitations of inferring spontaneous verification from prompted preferences or from heuristic or LLM-assisted behavioral measurements. They do not identify an internal verification mechanism, do not establish that the model becomes internally more skeptical, and do not establish generalization beyond this model and intervention.

## 12. Project closure and future work

All originally planned course experiments are complete, together with one additional exploratory cross-method annotation study. No additional GPU runs, models or datasets are required for the current class-project scope. Remaining coursework: verify the final reporting language, write the report using the course rubric, prepare the presentation and resolve the public-code submission and licensing issue.

For a separate future research extension, prioritize **independent human validation of both rubrics** — now the clearest gap, given that two plausible automated methods agree only slightly — along with length- and position-matched framing controls, additional marker variants and models, improved target localization, repeated annotation to measure within-method agreement, and explicit tests of measurement-protocol differences. These are proposed future studies, not completed experiments or requirements for the current course project.
