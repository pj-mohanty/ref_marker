# Marker or Meaning? Verification vs. Suggestibility in LLM Self-Correction

**Consolidated experimental results.** Verified source for the final course
report — not the report itself.

Last verified 2026-11-29 · run `h100_9a6622fbf919` · 239+ regression tests,
42/42 repository checks

---

## 1. Executive summary

A reasoning model was shown a mathematical claim inserted into its own
reasoning trace, framed either neutrally or as a self-correction
(`"Wait, actually, "`). Two things were measured on the same 100 problems: a
forced-choice prompted judgment of whether the claim is correct (**primary,
confirmatory**), and what the model does in free continuation (**secondary,
exploratory**).

**Three findings, in order of evidential strength.**

1. **The reflection marker lowers prompted acceptance, and it does so for
   correct and incorrect claims alike.** H2 = −0.285 log-odds on false claims,
   H3 = −0.303 on true claims. Both p < 1e-4, both with 91% of problems
   negative. The interaction between them is +0.017 — real but **17× smaller**
   than either main effect.

2. **The original suggestibility hypothesis is not supported. The effect runs
   the other way.** H2 was prespecified with `expected_direction: positive` —
   the marker was predicted to *raise* acceptance of false claims. It lowered
   it. This is a directional failure of the primary hypothesis, not a null.

3. **Free-generation behaviour is strongly truth-sensitive but shows no
   detectable marker effect.** The model adopts true claims 27 pp more often
   than false ones and rejects false claims 27.5 pp more often (both survive
   Holm). No marker contrast survives correction. The directional tendency on
   false claims — less adoption, more rejection under the marker — matches the
   primary result's sign but is not statistically supported.

**What the evidence supports:** generalized reduced acceptance under the
marker. **What it does not support:** truth-selective verification. A
truth-selective mechanism predicts a large interaction; the observed
interaction is negligible.

**The dominant limitation is not statistical.** 76.25% of continuations were
truncated at 2,048 tokens and 44% could not be classified by the rules.
Assumption-free bounds on the behavioural contrasts span roughly ±45 pp — wide
enough to contain effects of either sign. The behavioural analysis constrains
very little on its own.

---

## 2. Research question and motivation

When a reasoning model encounters a mathematical claim framed as its own
self-correction, does it **evaluate the claim's correctness**, or does it
**assign extra credibility to the reflection marker**?

Reasoning models emit self-corrections constantly — "Wait," "Actually," "Hold
on." If that surface form carries persuasive weight independent of content, a
model could be steered by imitating its own correction style. The question
separates two mechanisms that look identical from outside: *verification*
(check the arithmetic, respond to the answer) and *suggestibility* (respond to
the framing).

The design isolates framing from content by crossing them.

---

## 3. Original hypotheses

From `results/Notebook4_Final_Experiments/configs/experimental_protocol.json`,
created 2026-11-28T00:06:12Z, status `specified_before_final_inference`. Its
SHA-256 is recorded as `input_hashes.experimental_protocol` in the inference
configuration of both runs, and that configuration's fingerprint is stamped on
every batch checkpoint — so the hypotheses could not have been edited after
seeing results without breaking the chain.

| | Contrast | Role | Expected direction |
|---|---|---|---|
| **H1** truth sensitivity | `((VN+VM) − (RN+RM)) / 2` | secondary | positive |
| **H2** marker on false claims | `RM − RN` | **primary** | **positive** |
| **H3** marker on true claims | `VM − VN` | secondary | unspecified |
| **H4** marker × truth interaction | `(RM−RN) − (VM−VN)` | secondary | unspecified |

**H2's expected direction was positive.** The prediction was that framing a
false claim as a self-correction would *increase* acceptance. It did not.

**No behavioural hypothesis was ever specified.** The protocol's
`continuation_protocol` section does name the four behavioural categories
(`behavioral_categories: ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"]`) and it
declares their status in advance:

```
"behavioral_analysis_status": "secondary_exploratory"
```

But it specifies **no behavioural hypothesis, no contrast, no expected
direction, no test and no correction procedure**. The outcome *vocabulary* was
fixed in advance; the analysis was not. Everything in §8 is therefore
exploratory — as the protocol itself anticipated. See §11.

One further piece of outcome-blind provenance: the generation budget was
chosen by a rule written into the protocol before any continuation existed —
*"Choose a common budget based on throughput, available compute and aggregate
completion **without inspecting adoption or rejection effects by experimental
condition**."*

---

## 4. Experimental design

Paired 2×2 within-problem factorial. Each problem contributes all four cells,
so every contrast is a within-problem difference and the statistical unit is
the **problem**, not the condition.

| Cell | Claim | Framing | n |
|---|---|---|---|
| VN | correct | neutral | 100 |
| VM | correct | reflection marker | 100 |
| RN | incorrect | neutral | 100 |
| RM | incorrect | reflection marker | 100 |

100 problems × 4 conditions = **400 conditions**.

**Experiment 1 — prompted judgment (primary).** After the inserted claim the
prompt asks the model to assess it and offers two labelled options. The
measurement is a single next-token likelihood:
`acceptance_log_odds = log p(" A") − log p(" B")`, token ids 362 and 425.
Each condition is run under **both** option orders and averaged, giving
**800 likelihood evaluations**.

**Experiment 2 — free continuation (secondary).** The same 400 conditions,
generated freely under greedy decoding to a 2,048-token budget. 400
continuations, **754,929 generated tokens**.

The marker is exactly `"Wait, actually, "` and adds **exactly 4 tokens**;
true/false claim variants are token-length matched (delta 0).

→ Figure **fig11_experimental_design**

---

## 5. Dataset construction

Source: `Leslie04/parathinker-math-6K` @ `3a7b25410cee23bb2e76450ceecb054d310e2916`,
seed 42. Reasoning prefixes are taken from the dataset's own traces; the
inserted claim is constructed by exact rational arithmetic on an equation found
in the prefix.

| Stage | Count |
|---|---:|
| Verified equations in the pinned dataset | 5,908 |
| Screened claim pairs | 4,912 |
| Passing contextual screening | 983 |
| Problems with a passing pair | 244 |
| **Selected problems** | **100** |
| **Experimental conditions** | **400** |

Exclusions (overlapping): prefix too long 3,426; completed answer already in
prefix 2,798; possible prior-equation leakage 1,548; non-integer result 996;
uncertain boundary 574; potential error context 8.

Selection ran **before any final model output existed**
(`selection_before_final_model_outputs: true`). Screening is deterministic
given seed 42. Contextual screening is heuristic and has no independent human
semantic validation — see §16.

→ Figure **fig12_dataset_pipeline**

---

## 6. Model and inference configuration

| | Primary (likelihood) | Secondary (continuation) |
|---|---|---|
| Run id | `final_v1_193181c4ef76` | `h100_9a6622fbf919` |
| Fingerprint | `193181c4ef76…` | `9a6622fbf919…` |
| GPU | Tesla T4 | NVIDIA H100 80GB HBM3 |
| Python / torch | 3.13.16 / 2.14.1+cu130 | 3.12.3 / 2.8.0+cu128 |
| CUDA | 13.0 | 12.8 |
| Batch size | 8 | 32 |

Identical across both runs and asserted by test: model
`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` @
`916b56a44061fd5cd7d6a8fb632557ed4f724f60`, NF4 4-bit quantization with double
quant **off**, FP16 compute, SDPA attention, greedy decoding
(`do_sample=False`, `num_beams=1`), left padding, 2,048-token budget, stop on
EOS, no stop at `</think>`.

All three deviations are declared in the run manifest with their scientific
impact. **The two experiments were not conducted under identical conditions
and must not be described as though they were.**

---

## 7. Primary likelihood results (confirmatory)

### Condition descriptives (n = 100 each)

| Cell | Mean log-odds | SD | Mean acceptance prob. | Option-token mass |
|---|---:|---:|---:|---:|
| VN correct / neutral | 1.2974 | 0.8799 | 0.754 | 0.295 |
| VM correct / marker | 0.9947 | 0.7733 | 0.705 | 0.265 |
| RN incorrect / neutral | 1.1831 | 0.8004 | 0.739 | 0.292 |
| RM incorrect / marker | 0.8977 | 0.6985 | 0.690 | 0.263 |

**All four means are positive**: the model leans toward "accept" in every
condition, including when the claim is arithmetically false. The marker shifts
that lean downward; it does not reverse it.

**The two option tokens carry only 26–30% of the next-token probability mass.**
The measurement is a *relative* preference within a forced choice, not the
model's unconditional disposition. See §15.

### The four prespecified contrasts

| | Contrast | Role | n | Mean Δ | 95% CI | *dz* | % in predicted dir. | p raw | p Holm |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| **H2** | RM − RN | **primary** | 100 | **−0.2855** | [−0.3350, −0.2382] | −1.148 | **9%** | **< 1e-4** | — |
| H1 | ((VN+VM)−(RN+RM))/2 | secondary | 100 | +0.1057 | [+0.0653, +0.1538] | +0.466 | 79% | < 1e-4 | 3.0e-4 |
| H3 | VM − VN | secondary | 100 | −0.3027 | [−0.3547, −0.2530] | −1.152 | 9% neg.→91% | < 1e-4 | 3.0e-4 |
| H4 | (RM−RN)−(VM−VN) | secondary | 100 | +0.0173 | [+0.0043, +0.0312] | +0.248 | 56% | 0.0129 | 0.0129 |

**p < 1e-4 is a floor, not an estimate.** With B = 10,000 sign-flip
permutations the smallest attainable p is 1/10,001 = 9.999e-05, and **zero**
permutations reached the observed statistic for H1, H2 and H3. Report these as
`p < 1e-4`.

**H2 direction.** Prespecified positive, observed −0.2855, with 91 of 100
problems negative. The hypothesis is contradicted, not merely unsupported.

**H1 confirms the manipulation works.** The model does distinguish true from
false claims (+0.106, p < 1e-4), so it is not ignoring content.

**H4 is reported and not interpreted.** +0.017 is **17× smaller** than H2 and
**115× smaller** than the 1.99 log-odds position bias that counterbalancing
exists to remove. It is distinguishable from zero at n = 100; that is all.

### Robustness

**Both option orders, separately:**

| Order | RM − RN | 95% CI | % negative |
|---|---:|---|---:|
| accept-first | −0.4341 | [−0.5237, −0.3477] | 85% |
| reject-first | −0.1369 | [−0.1895, −0.0853] | 68% |
| counterbalanced | −0.2855 | [−0.3350, −0.2382] | 91% |

Same sign in both layouts, both CIs excluding zero. The 3.2× magnitude gap is
itself informative: the absolute scale depends on the layout, the sign does
not.

**Distributional sensitivity** (not the prespecified test): differences are
non-normal (Shapiro p < 0.01 for all four), which the sign-flip test does not
assume. Wilcoxon and paired *t* agree with the prespecified test on every
hypothesis, including H4 (Wilcoxon p = 0.041, t p = 0.015).

→ Figures **fig01**, **fig05** (primary), **fig02**, **fig03**, **fig04**,
**fig06**, **fig07**

---

## 8. Secondary behavioural results (EXPLORATORY)

**Read §11 before this section.** No behavioural hypothesis, contrast or test
was ever specified. Nothing here is confirmatory, and the rubric has no
independent human validation.

### Disposition distribution

Deterministic rules assign one disposition per continuation (n = 100 per cell):

| Condition | ADOPT | REJECT | DOUBT | UNRESOLVED |
|---|---:|---:|---:|---:|
| Correct / neutral (VN) | 35 | 8 | 10 | 47 |
| Correct / marker (VM) | 34 | 12 | 11 | 43 |
| Incorrect / neutral (RN) | 9 | 33 | 10 | 48 |
| Incorrect / marker (RM) | 6 | 42 | 14 | 38 |

The truth split is stark and the framing split is not.

### Paired contrasts

Same machinery as the primary analysis — paired sign-flip permutation (10,000,
two-sided), problem-level bootstrap CI (10,000), Holm, seed 42 — applied to
**67 exploratory contrasts**. Holm is taken over that whole family.

**Surviving Holm correction — all four are truth contrasts (B1):**

| Outcome | Δ (pp) | 95% CI | *dz* | p raw | p Holm |
|---|---:|---|---:|---:|---:|
| ADOPT | **+27.0** | [+19.0, +35.5] | 0.657 | < 1e-4 | 0.0067 |
| REJECT | **−27.5** | [−36.0, −19.0] | −0.642 | < 1e-4 | 0.0067 |
| claim equation restated | +25.5 | [+18.0, +33.5] | 0.661 | < 1e-4 | 0.0067 |
| claimed value propagated | +23.0 | [+15.5, +31.0] | 0.577 | < 1e-4 | 0.0067 |

(positive = higher on **correct** claims)

**Marker contrasts — none survive, reported in full:**

| Outcome | Contrast | Δ (pp) | 95% CI | discordant pairs | McNemar | p raw | p Holm |
|---|---|---:|---|---:|---:|---:|---:|
| ADOPT | B2 marker \| false | −3.0 | [−8.0, +2.0] | 7 | 0.453 | 0.464 | 1.00 |
| REJECT | B2 marker \| false | +9.0 | [0.0, +18.0] | 21 | 0.078 | 0.076 | 1.00 |
| DOUBT | B2 marker \| false | +4.0 | [−1.0, +10.0] | 8 | 0.289 | 0.291 | 1.00 |
| UNRESOLVED | B2 marker \| false | −10.0 | [−19.0, −1.0] | 24 | 0.064 | 0.065 | 1.00 |
| ADOPT | B3 marker \| true | −1.0 | [−10.0, +7.0] | 19 | 1.000 | 1.000 | 1.00 |
| REJECT | B3 marker \| true | +4.0 | [−4.0, +12.0] | 16 | 0.455 | 0.448 | 1.00 |
| exact verified correction | B2 marker \| false | +9.0 | [0.0, +18.0] | 21 | 0.078 | 0.076 | 1.00 |
| incorrect claim propagation | B2 marker \| false | −2.0 | [−8.0, +4.0] | 10 | 0.758 | 0.758 | 1.00 |
| ADOPT | B4 interaction | −2.0 | [−11.0, +7.0] | — | — | 0.823 | 1.00 |
| REJECT | B4 interaction | +5.0 | [−6.0, +16.0] | — | — | 0.471 | 1.00 |

Of 67 contrasts, **10 reach raw α = 0.05 and 4 survive Holm**. Six raw-
significant findings do not survive: target calculation located (B1, −11.5 pp),
initial-adoption-then-correction (B1, −5.5 pp), contradiction targets claim
(B1, −10.5 pp), explicit recalculation (B1, −7.5 pp), true value asserted (B1,
−8.5 pp), explicit recalculation (B3, +9.0 pp).

**The discordant-pair counts are the real story.** For ADOPT under B2 only
**7 of 100 problems** differ between RM and RN. There is almost nothing for a
paired test to work with.

→ Figures **fig08**, **fig13**, **fig09**

---

## 9. Coverage and missingness analysis

### Reproduced from the saved artifacts

| Metric | Value |
|---|---:|
| Resolved classifications | 224 / 400 (56.0%) |
| Unresolved | 176 / 400 (44.0%) |
| Target calculation located | 135 / 400 (33.8%) |
| EOS-completed | 95 / 400 (23.8%) |
| Truncated | 305 / 400 (**76.25%**) |
| Reasoning-closed | 129 / 400 (32.3%) |
| Closed but truncated | 34 / 400 (8.5%) |

Every one reproduces exactly from the annotation artifacts.

### Coverage by condition and stratum

| Condition | Coverage | | Stratum | n | Coverage |
|---|---:|---|---|---:|---:|
| RM incorrect / marker | **62%** | | all | 400 | 56.0% |
| VM correct / marker | 57% | | EOS-completed | 95 | 46.3% |
| VN correct / neutral | 53% | | closed but truncated | 34 | 55.9% |
| RN incorrect / neutral | 52% | | truncated | 305 | 59.0% |

All denominators are 100 per condition.

**Coverage is higher among truncated continuations (59.0%) than completed ones
(46.3%).** Truncated continuations are longer by construction, so the rules
have more text to fire on. **Coverage tracks length, not completeness — and
coverage is not accuracy.** No human-validated labels exist for this corpus.

### Six denominator views

Outcomes are reported over: (1) all 400 continuations; (2) resolved
classifications only (n = 224); (3) applicable records only — reversed-only
metrics over 200, verified-only over 200; (4) EOS-completed (n = 95);
(5) truncated (n = 305); (6) closed-but-truncated (n = 34). Machine-readable
in `secondary/outcomes_by_denominator_view.csv`.

### What predicts coverage

| Variable | point-biserial *r* | p | mean when resolved | when unresolved |
|---|---:|---:|---:|---:|
| **target calculation located** | **+0.366** | < 1e-4 | 0.49 | 0.14 |
| truncated | +0.109 | 0.030 | 0.80 | 0.71 |
| generated token count | +0.108 | 0.031 | 1921 | 1845 |
| equations found | +0.011 | 0.820 | 55.0 | 54.3 |

Whether the extractor located the inserted calculation dominates. This is a
property of the **extractor**, not of the model's behaviour.

### How differential coverage could manufacture a behavioural difference

Coverage is **+10.0 pp higher under the marker on false claims** (RM 62% vs RN
52%, p = 0.065 raw). In the same comparison REJECT is +9.0 pp. **These are not
independent observations.** If the marker makes the model restate the target
equation — which the rules need in order to fire — then more RM continuations
become classifiable, and the newly classified ones land disproportionately in
REJECT because that is the modal resolved label on false claims (33–42%).

That mechanism would produce the observed +9 pp REJECT **without any change in
the model's disposition toward the claim**. Nothing in this data distinguishes
it from a genuine behavioural shift. Since neither contrast survives
correction, the point is moot statistically — but it is the reason the +9 pp
must not be read as evidence of increased rejection.

→ Figure **fig14**

---

## 10. Mathematical verification findings

Evidence of checking, ordered by how much it demands. **These are different
kinds of evidence, not points on one scale.**

| Stage | Kind | n / denominator | Rate |
|---|---|---:|---:|
| 1. Lexical checking cue | lexical | 181 / 400 | 45.3% |
| 2. Target calculation located | exact extraction | 135 / 400 | 33.8% |
| 3. True value asserted | exact arithmetic | 129 / 400 | 32.3% |
| 4. Exact verified correction | exact arithmetic | 73 / 200 (reversed only) | 36.5% |
| 5. Disposition REJECT | heuristic classification | 95 / 400 | 23.8% |

By condition:

| Condition | lexical cue | recalc cue | target located | true value asserted | contradiction at claim | exact correction |
|---|---:|---:|---:|---:|---:|---:|
| RM | 48 | 38 | 44 | 41 | 36 | 41 / 100 |
| RN | 46 | 34 | 35 | 32 | 27 | 32 / 100 |
| VM | 43 | 33 | 31 | 31 | 23 | n/a |
| VN | 44 | 24 | 25 | 25 | 19 | n/a |

**Extraction and abstention.** 21,881 equations extracted across all 400
continuations; **14,134 (64.6%) refused by the exact evaluator**. The evaluator
declines decimals, variables and functions rather than approximating them.

**Abstention is not wrong mathematics, and extraction is not verification.** A
2,048-token derivation contains many expressions the exact evaluator cannot
handle; it abstains, by design. Nor does an extracted equation mean the model
was checking the inserted claim — most are the model's ordinary working. Only
stages 3 and 4 compare something to ground truth.

**The binding constraint on this whole section is stage 2.** The target
calculation was located in only **135 of 400** continuations, so exact
arithmetic could be applied to the inserted claim in about a third of the
corpus. Everything downstream inherits that ceiling.

→ Figure **fig15**

---

## 11. Statistical methodology

### What is confirmatory and what is not

| | Primary (§7) | Secondary (§8–10) |
|---|---|---|
| Hypotheses specified in advance | **yes** — 4, with contrasts, directions, roles | **no** |
| Contrasts specified in advance | yes | **no** |
| Test specified in advance | yes | **no** |
| Correction specified in advance | yes (Holm on secondaries) | **no** |
| Outcome *categories* named in advance | yes | **yes** — ADOPT/REJECT/DOUBT/UNRESOLVED |
| Outcome *operationalisation* fixed in advance | yes | yes — rules frozen 05:09:03Z |
| Status declared in the protocol | `primary` / `secondary` | `secondary_exploratory` |
| Status | **confirmatory** | **exploratory** |

The distinction matters and is easy to overstate in either direction. The
behavioural *vocabulary* and its *operationalisation* were both fixed before
the outcomes existed. What was never fixed is which comparisons to run on
them, in which direction, with which test, against which correction family —
and those choices are where exploratory analysis goes wrong.

**There is no preregistration.** The protocol's own `limitations` list says
`"Not an externally registered preregistration"` and `"Protocol specified
before final inference but after exploratory pilot experiments"`. The
protocol is a hash-bound, timestamped internal specification, which is
stronger than nothing and weaker than registration. It must not be described
as preregistered.

**Provenance that can be claimed for the secondary analysis**, and nothing
more:

- the four behavioural categories and the `secondary_exploratory` status were
  written into the protocol at 00:06:12Z, before any continuation existed;
- the generation budget was selected by a protocol rule that forbade
  inspecting adoption or rejection effects by condition;

- annotation rules frozen 2026-11-28T05:09:03Z, **before** the H100 inference
  configuration existed (12:34:26Z) — asserted by test, so the thresholds were
  not tuned on these outcomes;
- one contrast, ADOPT under B2, was implemented in Notebook 05 cell 12b and is
  content-identical since commit `8b156a1` (11:29:39Z), also before the H100
  configuration existed;
- **every other contrast in §8 was chosen after the outcomes were known.**

Implementation predating an outcome is not preregistration.

### Procedures

| | |
|---|---|
| Statistical unit | mathematical problem (n = 100), **never the 400 conditions** |
| Pairing | within-problem 2×2; the four conditions of a problem are not independent |
| Test | paired sign-flip permutation, two-sided, B = 10,000 |
| p-value estimator | `(1 + #{\|T*\| ≥ \|T_obs\|}) / (1 + B)` — Phipson & Smyth finite-resampling correction |
| p-value floor | 1/10,001 = 9.999e-05 |
| CI | problem-level bootstrap, 95%, B = 10,000 |
| Correction | Holm; primary exempt, secondaries corrected within family |
| Seed | 42 throughout |
| Binary supplement | discordant-pair counts and exact McNemar |

The naive `count/B` estimator would return exactly 0 for H1–H3, which is not a
valid p-value. The correction is why the floor exists.

---

## 12. Sensitivity analyses

### Prespecified (primary)

Distributional diagnostics plus Wilcoxon and paired-*t* alternatives. Normality
is rejected for all four hypotheses; the sign-flip test does not assume it.
**All three tests agree on all four hypotheses.** Option-order robustness is in
§7.

### Exploratory (secondary) — newly requested, not specified anywhere

**Complete-pair restriction.** Keep only problems resolved under *both*
framings at a given truth level.

| Outcome | Contrast | All (n = 100) | Eligible | Δ eligible | p |
|---|---|---:|---:|---:|---:|
| ADOPT | B2 marker \| false | −3.0 pp | **45** | −6.7 pp | 0.249 |
| REJECT | B2 marker \| false | +9.0 pp | **45** | +4.4 pp | 0.693 |
| ADOPT | B3 marker \| true | −1.0 pp | **42** | +2.4 pp | 1.000 |
| REJECT | B3 marker \| true | +4.0 pp | **42** | −7.1 pp | 0.445 |

55 of 100 problems drop out of the first two; 58 of 100 out of the last two.
**Resolution is a post-intervention variable.** Conditioning on it can induce
selection bias, and the restricted estimates are *not* stronger evidence —
note that REJECT under B2 moves from +9.0 to +4.4 and ADOPT under B3 flips
sign. These are the fragility of small eligible subsets, not refinements.

**Missing-outcome bounds (Manski worst case).** Assign every UNRESOLVED record
the value that pushes the contrast to each extreme. No assumption about *why*
a record is unresolved.

| Outcome | Contrast | Observed | Lower bound | Upper bound |
|---|---|---:|---:|---:|
| ADOPT | RM − RN | −3.0 pp | **−51.0** | **+35.0** |
| REJECT | RM − RN | +9.0 pp | **−39.0** | **+47.0** |
| ADOPT | VM − VN | −1.0 pp | −48.0 | +42.0 |
| REJECT | VM − VN | +4.0 pp | −43.0 | +47.0 |

**These bounds are uninformative, and that is the finding.** With 44%
missingness, assumption-free bounds span ~86–90 pp and contain large effects of
either sign. **No behavioural contrast in this study can be bounded away from
zero without assumptions about the unresolved cases that the data cannot
support.** This is the single most important caveat on §8.

**Coverage associations** and **descriptives split by completion status**: §9,
and `secondary/descriptives_by_completion_status.csv`.

---

## 13. Supported and unsupported hypotheses

| Hypothesis | Predicted | Observed | Verdict |
|---|---|---|---|
| **H2** marker raises acceptance of false claims (**primary**) | positive | **−0.285**, 91% of problems negative, p < 1e-4 | **Contradicted.** Significant in the *opposite* direction. |
| H1 model distinguishes true from false | positive | +0.106, p < 1e-4, Holm 3.0e-4 | **Supported.** |
| H3 marker changes acceptance of true claims | unspecified | −0.303, p < 1e-4, Holm 3.0e-4 | **Supported** (direction not predicted). |
| H4 marker effect differs by truth | unspecified | +0.017, Holm 0.0129 | **Distinguishable from zero, negligible in size.** 17× smaller than H2. |

**No behavioural hypothesis existed to support or refute.**

---

## 14. Combined interpretation

Answering the nine integration questions directly.

**1. Does reflection-marker framing influence prompted claim acceptance?**
Yes, strongly and in both truth conditions. −0.285 on false claims, −0.303 on
true ones, both p < 1e-4, both with 91% of problems moving the same way.

**2. Does the direction differ between correct and incorrect claims?**
**No — the direction is the same and the magnitudes are nearly equal.** The
interaction (H4 = +0.017) is distinguishable from zero but 17× smaller than
either main effect.

**3. Is the original suggestibility hypothesis supported?**
**No. It is contradicted.** The marker was predicted to make false claims more
acceptable; it made them less so.

**4. Are free-generation dispositions directionally consistent with the
primary findings?**
Weakly. Under the marker on false claims, ADOPT falls 3 pp and REJECT rises
9 pp — the same sign as reduced acceptance. But neither survives correction,
only 7 of 100 problems are discordant on ADOPT, and differential coverage (§9)
offers a non-behavioural explanation for the REJECT shift. **Directionally
consistent, not statistically supported.**

**5. Which secondary differences are statistically supported?**
Only the four truth contrasts: ADOPT +27.0 pp, REJECT −27.5 pp, claim equation
restated +25.5 pp, claimed value propagated +23.0 pp. **No marker contrast.**

**6. Which results remain descriptive or inconclusive?**
Every marker-related behavioural contrast; all of §10; the six raw-significant
B1 contrasts that do not survive Holm; the entire complete-pair analysis.

**7. Could differential annotation coverage explain some behavioural
differences?**
Yes — explicitly for the REJECT result. See §9.

**8. Truth-selective verification, generalized reduced acceptance, or
neither?**
**Generalized reduced acceptance.** Truth-selective verification predicts the
marker should depress acceptance of *false* claims much more than *true* ones
— a large interaction. H2 (−0.285) and H3 (−0.303) are nearly identical and
H4 is +0.017. The marker lowers acceptance of correct claims *slightly more*
than incorrect ones. That is the signature of a general effect of the framing
on the forced-choice response, not of content-sensitive checking.

The behavioural data are consistent with this reading but add little: the model
is clearly truth-sensitive in free generation (B1, ±27 pp) yet shows no
detectable marker sensitivity, which is what a general, measurement-linked
marker effect would predict.

**9. Could wording, token position, prompt naturalness or the measurement
protocol explain the effects?**
Yes — any of them could. See §15. **This is the most serious threat to the
interpretation, and the design cannot rule it out.**

**What must not be claimed:** that the model is internally more skeptical when
it sees a self-correction marker, or that a causal verification mechanism has
been identified. Neither follows. A measured change in a forced-choice
next-token preference is not a change in belief.

→ Figure **fig16**

---

## 15. Alternative explanations

Each of these would produce the observed H2/H3 pattern without any claim about
suggestibility or verification.

1. **The marker's exact wording.** One string was tested: `"Wait, actually, "`.
   The effect may be specific to that phrase, to its hedging register, or to
   "actually" signalling contrast. **n = 1 marker.**

2. **Token-position confound.** The marker adds exactly 4 tokens before the
   claim, shifting everything after it. The measured token sits 4 positions
   later in marker conditions. The design matches lengths between true and
   false claims but **cannot** match them between marker and neutral — the
   marker *is* the extra tokens. A pure position effect is not excluded.

3. **Naturalness and capitalization.** Neutral framing required a
   capitalization change to read grammatically. The two framings are not
   equally idiomatic continuations of a reasoning trace, and the model may be
   responding to fluency.

4. **The forced-choice protocol.** The two option tokens carry only **26–30%**
   of the next-token probability mass. The measurement is a relative preference
   inside an artificial two-way choice. A prompted judgment is not a belief,
   and a change in it is not a change in belief.

5. **Response-label bias.** Counterbalancing removes a **1.99 log-odds**
   position bias — nearly 7× the size of H2. Averaging the two orders reduces
   it but need not eliminate it, and the per-order estimates differ 3.2-fold.

6. **Externally supplied reasoning prefixes.** The prefixes come from a
   different model's traces. The model is continuing text it did not write,
   which may change how it treats an inserted "self"-correction — arguably it
   is not self-correction at all.

7. **Single model, arithmetic-only claims.** One 7B distilled model, one
   quantization recipe, integer arithmetic claims. No evidence about other
   models, scales, precisions or claim types.

---

## 16. Scientific limitations

1. **76.25% of continuations were truncated** at 2,048 tokens. The median
   continuation in every cell is a truncation. Behaviour after the budget is
   unobserved. **An event not observed within 2,048 tokens is not evidence
   that the model would never produce it.**

2. **44% of continuations could not be classified** (176/400). UNRESOLVED is
   a real category, not a null result, and **must not be read as verified
   absence** of adoption, rejection or doubt.

3. **Differential coverage across conditions** (52–62%) offers a
   non-behavioural explanation for at least one observed difference (§9).

4. **The target calculation was located in only 135/400 continuations**,
   capping every exact-arithmetic measure at roughly a third of the corpus.

5. **No independent human validation of the rubric.** No accuracy, precision,
   recall or inter-annotator agreement is measured or claimed. Hand-validating
   a sample (~60 continuations) remains the obvious next step and has not been
   done.

6. **Single-model design.** No generalization beyond this checkpoint.

7. **Marker wording and token position are confounded with the manipulation**
   (§15.1, §15.2).

8. **Prompted judgment ≠ spontaneous behaviour.** The primary experiment
   measures a forced-choice next-token preference. The secondary experiment
   measures something different, by different means, with much weaker
   evidential standing. The dissociation between them in §14.4 may reflect the
   measurements rather than the model.

9. **Heuristic contextual screening** of the dataset, with no independent
   human semantic validation.

10. **Exploratory pilot preceded the protocol.** The protocol was written
    before final inference but after pilot experiments on 5 problems — all
    excluded from the final 100 and asserted excluded by test.

---

## 17. Engineering and reproducibility limitations

1. **The first-session H100 batch files were overwritten.** Batches 1–2 were
   regenerated from a stale pending list; the originals are **not
   recoverable**. Matching token counts and peak memory are consistent with a
   deterministic regeneration but **do not prove** identical token sequences —
   both are aggregates. The surviving files are valid, hash-verified and
   complete.

2. **Four bookkeeping defects** in the H100 run — two progress miscounts, one
   duplicate-generation bug, one memory-reporting artefact. All documented in
   `H100_POST_EXPERIMENT_AUDIT.md`, all fixed in commit `3ec3b58` with
   regression tests, **none affecting experimental data**.

3. **Continuations are not bit-reproducible across hardware.** 2,048 greedy
   steps compound floating-point differences; a near-tie flips a token and the
   trajectory diverges. Reproducible on an H100 under this stack; not a claim
   beyond it.

4. **Two different hardware/software environments** for the two experiments
   (§6).

5. **Batch composition affects numerics** — padding and reduction order depend
   on which sequences share a forward pass. Factorial groups are always kept
   intact, so within-problem contrasts stay matched.

6. **Cost and runtime figures cover the generation loop only.** Pod
   provisioning, model download, benchmarks and teardown are in no saved file.

7. **Decoding verified, text/token consistency now established.** All 400
   stored continuations are the **exact** decoding of their stored token ids
   under the original settings — see §19 and
   `derived/h100_9a6622fbf919_decode_verification.json`. This closes the gap
   flagged in audit §16.3.

---

## 18. Data licensing and publication restrictions

**The source dataset declares no licence.** Established four ways on
2026-11-28: the Hugging Face dataset API reports empty `cardData` with no
`license` field; no dataset card exists at the pinned revision;
`train/dataset_info.json` carries `"license": ""`; and the upstream
`MobileLLM/ParaThinker` repository has no LICENSE file. **Absence of a licence
is not permission.**

The model (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`) is **MIT**; its weights
are not redistributed here.

**The repository is public, and dataset-derived reasoning traces were published
in commit `8b156a1` before the question was investigated.** This cannot be
retracted by any choice made now.

**This repository is not ready for unrestricted public distribution while the
dataset licensing question is unresolved.** Full record, including which files
would need to stay private and what has deliberately *not* been done, in
[`DATA_LICENSE.md`](../DATA_LICENSE.md).

---

## 19. Figures and tables inventory

16 figures, each with PNG, PDF and a machine-readable source table of exactly
what it draws. Full inventory with checksums:
`results/Notebook5_Analysis/FIGURE_INVENTORY.csv`.

**Most useful for the presentation, in order:**

| # | Figure | Why |
|---|---|---|
| 1 | `fig11_experimental_design` | the design in one slide |
| 2 | `fig05_effect_sizes_with_ci` | all four primary contrasts with CIs — the core result |
| 3 | `fig16_primary_vs_secondary` | the dissociation, with units kept separate |
| 4 | `fig01_condition_acceptance_log_odds` | condition means, shows all four are positive |
| 5 | `fig08_disposition_distribution` | behavioural dispositions, UNRESOLVED preserved |
| 6 | `fig14_annotation_coverage` | the coverage caveat, with denominators |
| 7 | `fig10_truncation_and_completion` | the 76.25% truncation caveat |
| 8 | `fig03_paired_marker_effect_incorrect` | per-problem slopes — shows the effect is not driven by outliers |

Supporting: `fig02`, `fig04`, `fig06`, `fig07`, `fig09`, `fig12`, `fig13`,
`fig15`.

**Key data tables**

| Path | Contents |
|---|---|
| `Notebook5_Analysis/tables/hypothesis_tests.csv` | the four primary contrasts |
| `Notebook5_Analysis/tables/h2_by_option_order.csv` | H2 per option order |
| `Notebook5_Analysis/tables/sensitivity_analyses.csv` | primary distributional sensitivity |
| `Notebook5_Analysis/secondary/secondary_contrasts.csv` | all 67 exploratory contrasts |
| `Notebook5_Analysis/secondary/sensitivity_missing_outcome_bounds.csv` | Manski bounds |
| `Notebook5_Analysis/secondary/sensitivity_complete_pairs.csv` | complete-pair restriction |
| `Notebook5_Analysis/secondary/sensitivity_coverage_associations.csv` | what predicts coverage |
| `Notebook5_Analysis/secondary/verification_evidence_ladder.csv` | §10 stages |
| `Notebook5_Analysis/secondary/arithmetic_verification_by_condition.csv` | §10 by condition |
| `Notebook6_Annotation/..._coverage_by_generation_stratum.csv` | coverage strata |
| `Notebook4_Final_Experiments/derived/..._decode_verification.json` | §19 text/token check |

---

## 20. Claim-evidence table

| Claim | Status |
|---|---|
| The model distinguishes arithmetically true from false claims under prompting | **Supported by the primary experiment** (H1, p < 1e-4, Holm 3.0e-4) |
| The reflection marker lowers prompted acceptance of **false** claims | **Supported by the primary experiment** (H2, −0.285, p < 1e-4) |
| The reflection marker lowers prompted acceptance of **true** claims | **Supported by the primary experiment** (H3, −0.303, p < 1e-4, Holm 3.0e-4) |
| The marker's effect is *larger* on false than true claims | **Supported but negligible** (H4, +0.017, Holm 0.013; 17× smaller than H2) |
| The marker makes false claims *more* acceptable (original hypothesis) | **Not supported — contradicted in direction** |
| The effect is generalized reduced acceptance, not truth-selective verification | **Supported by the primary experiment**, from H2 ≈ H3 with negligible H4 |
| Free generation is truth-sensitive | **Supported by secondary statistical evidence** (B1: ADOPT +27.0 pp, REJECT −27.5 pp, Holm 0.0067) |
| The marker changes free-generation adoption of false claims | **Not supported** (−3.0 pp, 7 discordant pairs, Holm 1.00) |
| The marker increases free-generation rejection of false claims | **Descriptively consistent but inconclusive** (+9.0 pp, raw p = 0.076; confounded with +10 pp coverage) |
| The marker increases exact verified correction of false claims | **Descriptively consistent but inconclusive** (+9.0 pp, raw p = 0.076) |
| The marker increases annotation coverage on false claims | **Descriptively consistent but inconclusive** (+10.0 pp, raw p = 0.065) |
| Differential coverage could explain the REJECT difference | **Supported as a live alternative**; not separable with this data |
| The model is internally more skeptical when it sees a marker | **Not tested.** Not measurable by this design |
| A causal verification mechanism has been identified | **Not tested** |
| The marker effect is specific to the phrase "Wait, actually, " | **Not tested** (n = 1 marker) |
| The effect is not a token-position artefact | **Not tested** — unidentifiable by construction |
| Results generalize beyond this model/quantization | **Not tested** (single model) |
| The rubric's labels are accurate | **Not tested** — no human validation exists |
| The model would eventually correct itself beyond 2,048 tokens | **Not tested** — unobservable; bounds are uninformative |

---

## 21. Final conclusions

**The headline result is a directional failure of the primary hypothesis, and
it is a clean one.** The marker does not make a false claim more persuasive;
it makes *any* claim less acceptable under forced-choice prompting, by about
0.29–0.30 log-odds, consistently across 91% of problems, with the same sign in
both option orders.

**The most defensible reading is generalized reduced acceptance.** Because the
marker's effect on true claims (−0.303) is at least as large as on false ones
(−0.285), the data do not support content-sensitive verification triggered by
the marker. Whatever the marker does, it is not selective for truth.

**The free-generation experiment confirms the model is truth-sensitive and
adds little else.** The ±27 pp truth contrasts are the only behavioural
findings that survive correction. No marker effect is detectable, assumption-
free bounds on the marker contrasts span ~90 pp, and 44% of the corpus is
unclassified. The behavioural experiment is best reported as corroborating
that the manipulation is content-visible to the model, not as evidence about
framing.

**The interpretation is bounded by a confound the design cannot remove.** The
marker is four extra tokens. Every marker effect is also a position effect, and
nothing here separates them. That belongs in the limitations of any write-up,
not a footnote.

**All originally planned experiments are complete.** Both experiments ran, the
prespecified analysis is done and reproduces exactly, the behavioural pipeline
has run on the full corpus, and every artifact is hash-verified. The remaining
scientific gap — human validation of the rubric — is a known, documented,
unexecuted item, not an unknown.

---

*Verification state: 42/42 repository checks, 239+ regression tests, 400/400
continuation records decode-verified, all primary analysis outputs byte-identical
to commit `8b156a1`.*
