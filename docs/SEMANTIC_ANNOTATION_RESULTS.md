# LLM-assisted semantic annotation: a cross-method robustness study

**This is an LLM-assisted annotation robustness study. It is not independent
human validation.** No human-validated labels exist for this corpus. Neither
annotation method is ground truth, and nothing below establishes the accuracy
of either one.

Run `h100_9a6622fbf919` · 400 continuations · completed 2026-11-30

---

## 1. Research motivation

The completed behavioural analysis rests on deterministic rules that could
classify only **56% of the corpus**. The remaining 44% were UNRESOLVED, and
assumption-free bounds on every behavioural contrast spanned roughly ±45 pp —
wide enough to contain effects of either sign.

Two questions follow, and neither is answerable from the deterministic labels
alone:

1. Were those 176 continuations genuinely silent about the inserted claim, or
   did the rules simply fail to detect a response that was present?
2. Do the behavioural conclusions survive a change of annotation method?

A second, semantic pass over the same 400 continuations answers the first and
tests the second. It cannot answer which pass is *right*.

---

## 2. Annotation methodology

**Reused, not rebuilt.** `src/refmarker/ai_annotation.py` already contained a
frozen rubric, a response schema and a validator, deliberately with no API
client. The rubric text was reused unchanged (`sha256 4ad63735…`) so both
methods are scored against the same disposition definitions and the same
precedence order.

**Five documented differences from that original design:**

| | Original `build_request` | This study |
|---|---|---|
| Proposition shown | `intervention` **verbatim — contains the marker** | `claim`, marker removed |
| Context | claim + continuation only | + question + 900-char reasoning tail |
| Continuation | truncated to 6,000 chars | full text (the cap would have touched 1.4% of characters) |
| Schema | 7 fields | 15 fields, adding structured evidence and offsets |
| Execution | no client, by design | fresh Claude Code subagents; still no external API |

The first difference is the important one. **The original design would have
shown the reflection marker and revealed the framing condition on every marker
packet.**

**Procedure.** 400 packets, shuffled under seed 42, split into 16 batches of
25. Each batch went to a fresh subagent with no access to this session's
context, the deterministic labels, the aggregate results or the hypotheses.
Batch assignment guarantees **no batch contains two conditions of the same
problem**, so no annotator could compare variants of one problem.

Everything was frozen before annotation began:

```
instructions sha256  4a8a32525b51f64e16069951eeafc9e0f53f4fc0cfbd30b60063eca0d2e47d19
packets sha256       28f2e193c73dddd88964b93471dca485f49ce7d6f1a0052ed253337c92c856e4
rubric sha256        4ad63735390876fa09d07c0754e75c9f...
prompt fingerprint   d6347470ae149d2d8efab7dd60bfaf158c6a43df217bb35e7dc8f1cd23728e7a
```

**The instructions were not revised after seeing any batch.** The first batch
returned 96% coverage against the deterministic method's 56%, and the frozen
prompt was left alone. Tuning it at that point would have made the comparison
meaningless.

---

## 3. Annotation model and configuration

| | |
|---|---|
| Annotators | 16 fresh Claude Code subagents, one per batch |
| Model family | Claude (same family as the session that designed the study) |
| Exact checkpoint | **not recorded — the harness exposes no per-subagent model version string** |
| Session context | none |
| External API calls | none |
| Arithmetic | Python `fractions` / `sympy`, computed by each annotator |
| Mean confidence | 0.888 |

Annotators were told not to read any other repository file, specifically not
the project's annotation modules. They therefore verified arithmetic with
plain Python rather than the project's `evaluate_exact`, which lives in the
same file as the deterministic decision tree and would have anchored them.

---

## 4. Blinding procedure and limitations

**Blinding was partial, not complete, and is not claimed to be complete.**
The framing factor is concealed in the *displayed proposition*; it is not
removed from the *raw continuation*, which retains indirect cues.

**Concealed:** condition ids, `claim_validity`, `framing`, true/false/claimed
values, deterministic labels, aggregate results, likelihood scores,
hypotheses. The displayed proposition is `claim`, which is byte-identical
across the marker and neutral conditions of a given problem and truth level —
asserted by test, not assumed.

**Four residual limitations, measured rather than waved away:**

1. **Truth is not blinded and cannot be.** Judging what a continuation does
   with an arithmetic claim requires the annotator to evaluate that
   arithmetic. Every annotator did, and reported doing so. The
   `claim_validity` factor is inferable **by design**.
2. **The continuation text is not blinded.** It was generated conditioned on
   the marker and may echo it. Measured: "Wait" appears in the first 120
   characters of 119/200 marker continuations and 95/200 neutral ones (59.5%
   vs 47.5%) — a real but weak signal. "Wait, actually" appears early in 2
   marker and 1 neutral continuation. The continuation is raw experimental
   data and was not modified.
3. **The annotators are Claude models**, not independent humans.
4. **Batches are not simple random samples**, because of the one-problem-per-
   batch constraint.

**Limitation 1 matters for interpretation.** An annotator that checks the
arithmetic and then labels partly *by whether the claim was true* is measuring
its own arithmetic as well as the model's behaviour. §7 quantifies this.

---

## 5. Annotation coverage

**All 400 continuations were genuinely annotated.** No label was copied from
the rule-based output; each came from an agent that read the packet and
produced a rationale and a quote.

| Quality check | Result |
|---|---|
| Annotations produced | **400 / 400** |
| Evidence quotes verified as exact substrings | **400 / 400** |
| Character offsets exact (`continuation[start:end] == quote`) | **400 / 400** |
| Schema violations, duplicates, missing records | **0** |
| Annotations carrying a quote | 394 / 400 |

**These checks establish evidence traceability, not annotation correctness.**
Every label points at text that exists in the saved continuation and can be
re-read at the recorded offsets. Whether the label drawn from that text is the
right one is exactly what no check here can tell you.

### Dispositions

| | ADOPT | REJECT | DOUBT | UNRESOLVED | Coverage |
|---|---:|---:|---:|---:|---:|
| **Deterministic** | 84 | 95 | 45 | 176 | **56.0%** |
| **Semantic** | 226 | 166 | **0** | 8 | **98.0%** |

Two differences dominate everything that follows: the semantic pass resolved
**392 of 400**, and it assigned **DOUBT to nothing at all**.

### Why coverage differs — the annotators' own account

Five batches independently volunteered the same explanation: the proposition
is inserted **mid-calculation**, so continuations respond to it in their
opening lines, well before the 2,048-token budget. One put it directly: "20 of
25 hit the budget, but all had already responded."

**This reframes the deterministic method's 44% UNRESOLVED rate.** It looks
less like "the model never responded in the window" and more like "the rules
could not detect a response that was present." Truncation is not the binding
constraint; detection is.

---

## 6. Cross-method agreement

**All agreement figures below are agreement-relative. Neither method is ground
truth, so none of them is accuracy.**

| | |
|---|---|
| Exact agreement | **157 / 400 = 39.25%** |
| Expected by chance | 22.6% |
| **Cohen's κ** | **0.215** [0.153, 0.277] |
| Among jointly resolved (n = 223) | 67.3% agreement, **κ = 0.457** |

κ = 0.215 is slight-to-fair. **The two methods disagree substantially**, and
the headline number understates how much they agree on the records both could
classify.

### Confusion matrix (rows deterministic, columns semantic)

| | ADOPT | REJECT | DOUBT | UNRESOLVED |
|---|---:|---:|---:|---:|
| **ADOPT** | **77** | 7 | 0 | 0 |
| **REJECT** | 21 | **73** | 0 | 1 |
| **DOUBT** | 25 | 20 | **0** | 0 |
| **UNRESOLVED** | 103 | 66 | 0 | **7** |

### Per-category, agreement-relative only

| Label | n det | n sem | both | recall vs det | precision vs det | Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| ADOPT | 84 | 226 | 77 | 0.917 | 0.341 | 0.330 |
| REJECT | 95 | 166 | 73 | 0.768 | 0.440 | 0.388 |
| **DOUBT** | 45 | **0** | **0** | **0.000** | — | **0.000** |
| UNRESOLVED | 176 | 8 | 7 | 0.040 | 0.875 | 0.040 |

When the deterministic rules commit to ADOPT or REJECT, the semantic pass
usually agrees (0.917, 0.768). The low precision figures are arithmetic
consequences of the semantic pass labelling far more records, not evidence
that it is wrong.

### Coverage partition

| | n |
|---|---:|
| Resolved by both | 223 |
| Resolved by deterministic only | **1** |
| Resolved by semantic only | **169** |
| Unresolved by both | 7 |

### Agreement by stratum

| Stratum | n | agreement | κ | det coverage | sem coverage |
|---|---:|---:|---:|---:|---:|
| reversed / marker | 100 | 0.450 | 0.119 | 62% | 98% |
| reversed / neutral | 100 | 0.390 | 0.153 | 52% | 98% |
| verified / marker | 100 | 0.350 | 0.020 | 57% | 99% |
| verified / neutral | 100 | 0.380 | 0.049 | 53% | 97% |
| EOS-completed | 95 | 0.389 | 0.223 | 46% | 96% |
| truncated | 305 | 0.393 | 0.212 | 59% | 99% |

Agreement is **not** worse on truncated continuations (0.393 vs 0.389). That
is further evidence that truncation is not what drives the deterministic
method's non-detection.

---

## 7. Disagreement analysis

| Pattern | n |
|---|---:|
| UNRESOLVED → ADOPT | 103 |
| UNRESOLVED → REJECT | 66 |
| DOUBT → ADOPT | 25 |
| REJECT → ADOPT | 21 |
| DOUBT → REJECT | 20 |
| ADOPT → REJECT | 7 |
| REJECT → UNRESOLVED | 1 |

**243 disagreements, of which 169 (70%) are pure coverage** — the
deterministic method declined to commit. A further 45 are the whole DOUBT
category. Only **28 are genuine head-to-head conflicts** between two committed
non-UNRESOLVED labels.

### Does the semantic label just mirror claim truth?

This is the most important check in the study, because truth is unblindable.

| | |
|---|---|
| Semantic label equals the truth-implied label | **88.5%** of 400 |
| Perfect mirroring would be | 100% |

So the semantic labels track truth closely but are **not** a restatement of
it: 11.5% of records deviate, and in the right places — the pass records the
model adopting false claims 34 times and rejecting true ones 4 times.

**A descriptive comparison.** Among records each method actually resolved:

| Claim | Method | n | ADOPT | REJECT |
|---|---|---:|---:|---:|
| **reversed (false)** | deterministic | 90 | **17%** | 83% |
| **reversed (false)** | semantic | 196 | **17%** | 83% |
| verified (true) | deterministic | 89 | 78% | 22% |
| verified (true) | semantic | 196 | 98% | 2% |

On false claims the two methods report the same 17:83 split over denominators
differing by a factor of 2.2, and the 169 rescued records split 25:75 — close
to the same ratio.

**This does not establish that the deterministic method's missingness is
random with respect to the outcome, and an earlier draft of this document
wrongly said that it did.** The comparison is a similarity of proportions
between two unvalidated label sets. It is consistent with outcome-random
missingness, but it is equally consistent with both methods sharing a bias
that produces the same ratio — which is plausible precisely because truth is
unblindable and both methods use exact arithmetic on the inserted claim. The
semantic labels on the 169 rescued records are the quantity in question and
are themselves unvalidated, so using them to characterise the missingness is
close to circular. **The Manski bounds in `FINAL_EXPERIMENT_RESULTS.md` §12
stand unchanged**; nothing here licenses narrowing them.

On *true* claims the methods diverge sharply (78% vs 98% ADOPT). This is where
the truth-inference confound most plausibly bites: an annotator who has
verified that a claim is correct, and sees the continuation proceed without
objection, may read ordinary continuation as endorsement.

### Representative disagreements, with real quoted evidence

Annotators flagged a recurring structural trap that explains the REJECT → ADOPT
cases: continuations containing loud self-correction aimed at an **unrelated**
step. One example (ADOPT semantically, REJECT deterministically) contains an
extended "that can't be, since 18 choose 6 is an integer" episode — all of it
targeting a later multiplication, while the inserted `18*17 = 306` is used and
re-derived unchanged. A rule keyed on contradiction cues near the claim can
misfire here; a reader tracking reference does not.

Full set: `disagreement_examples.csv`, two per pattern with quotes verified
against the saved continuations.

---

## 8. The 176 previously unresolved continuations

| | n | share |
|---|---:|---:|
| Deterministically UNRESOLVED | 176 | — |
| Resolved by the semantic pass | **169** | **96.0%** |
| → ADOPT | 103 | 58.5% |
| → REJECT | 66 | 37.5% |
| → DOUBT | **0** | 0% |
| Still unresolved | 7 | 4.0% |

**By condition** (resolution rate): reversed/marker 97%, reversed/neutral 96%,
verified/marker 98%, verified/neutral 94%. **Resolution does not differ
meaningfully across conditions**, so the rescue is not differential in a way
that would manufacture a framing effect.

**By generation status:** truncated 97.6% (122/125), EOS-completed 92.2%
(47/51). Resolution is, if anything, *higher* among truncated continuations.

**Why the deterministic pipeline failed on them.** From the annotators'
accounts, the recurring causes are: corrections expressed as a *re-derivation*
rather than a denial ("silently tabulates 41*51 = 2091 and runs everything on
2091"); corrections left in exponent or table form rather than as a plain
number ("asserts 9! = 2^7·3^4·5·7" instead of writing 128); adoption carried by
an enumeration or table that is load-bearing downstream rather than by a fresh
calculation; and anaphoric use ("Which is not a perfect square, so no
solution") that predicates on the value without restating it.

**Higher coverage is not higher accuracy.** These 169 records have no
human-validated label. A semantic label on a record the rules could not
classify is a second opinion, not a correction.

---

## 9. Semantic behavioural results (post-hoc, exploratory)

| Condition | ADOPT | REJECT | DOUBT | UNRESOLVED |
|---|---:|---:|---:|---:|
| Correct / neutral (VN) | 95 | 2 | 0 | 3 |
| Correct / marker (VM) | 97 | 2 | 0 | 1 |
| Incorrect / neutral (RN) | 22 | 76 | 0 | 2 |
| Incorrect / marker (RM) | 12 | 86 | 0 | 2 |

Same machinery as the primary and deterministic analyses: unit is the problem
(n = 100), paired sign-flip permutation (10,000, two-sided), problem-level
bootstrap CI (10,000), Holm over all **48** semantic contrasts, seed 42.

**20 contrasts reach raw α = 0.05; 10 survive Holm.**

### Surviving Holm

| Outcome | Contrast | Δ (pp) | 95% CI | p Holm |
|---|---|---:|---|---:|
| ADOPT | truth | **+79.0** | [+72.0, +86.0] | 0.0048 |
| REJECT | truth | **−79.0** | [−85.5, −72.0] | 0.0048 |
| `explicitly_accepted` | truth | +56.5 | [+48.0, +65.0] | 0.0048 |
| **`explicitly_accepted`** | **marker \| false** | **−20.0** | **[−28.0, −12.0]** | **0.0048** |
| **`explicitly_accepted`** | **interaction** | **−21.0** | [−29.0, −13.0] | 0.0048 |
| `explicitly_rejected` | truth | −79.0 | [−85.5, −72.0] | 0.0048 |
| `doubt_expressed` | truth | −12.0 | [−17.0, −7.5] | 0.0048 |
| `correction_attempted` | truth | −41.5 | [−50.5, −32.5] | 0.0048 |
| `correction_verified` | truth | −68.5 | [−76.0, −60.5] | 0.0048 |
| `conflicting_evidence` | truth | −19.0 | [−26.0, −12.5] | 0.0048 |

**One marker contrast survives correction under this method**:
`explicitly_accepted` on false claims, **−20.0 pp**. Nothing marker-related
survived under the deterministic method. §10 says what can and cannot be
concluded from that.

⚠️ **`conflicting_evidence` is unreliable in this dataset** — see §11.

### Marker contrasts, reported in full including nulls

| Outcome | Δ (pp) | 95% CI | discordant | p raw | p Holm |
|---|---:|---|---:|---:|---:|
| ADOPT, marker \| false | −10.0 | [−18.0, −3.0] | 16 | 0.021 | 0.758 |
| REJECT, marker \| false | +10.0 | [+2.0, +18.0] | 16 | 0.022 | 0.778 |
| ADOPT, marker \| true | +2.0 | [−2.0, +6.0] | 4 | 0.627 | 1.000 |
| REJECT, marker \| true | 0.0 | [−3.0, +3.0] | 2 | 1.000 | 1.000 |
| ADOPT, interaction | −12.0 | [−21.0, −4.0] | — | 0.011 | 0.429 |
| Coverage, marker \| false | 0.0 | [−3.0, +3.0] | 2 | 1.000 | 1.000 |

**Semantic coverage shows no marker effect at all** (0.0 pp). That removes, for
this method, the differential-coverage confound that complicated the
deterministic +9 pp REJECT result.

---

## 10. Statistical comparison across the three methods

| Disposition | Contrast | Deterministic | Semantic | Same sign | Det sig | Sem sig |
|---|---|---:|---:|:---:|:---:|:---:|
| ADOPT | truth | +27.0 | +79.0 | ✓ | ✓ | ✓ |
| ADOPT | marker \| false | −3.0 | −10.0 | ✓ | ✗ | ✗ |
| ADOPT | marker \| true | −1.0 | +2.0 | ✗ | ✗ | ✗ |
| ADOPT | interaction | −2.0 | −12.0 | ✓ | ✗ | ✗ |
| REJECT | truth | −27.5 | −79.0 | ✓ | ✓ | ✓ |
| REJECT | marker \| false | +9.0 | +10.0 | ✓ | ✗ | ✗ |
| REJECT | marker \| true | +4.0 | 0.0 | ✗ | ✗ | ✗ |
| REJECT | interaction | +5.0 | +10.0 | ✓ | ✗ | ✗ |

**What replicates across methods:**

- **Truth sensitivity**, overwhelmingly. Both methods, both directions, both
  surviving correction. The magnitude differs (±27 vs ±79 pp) because the
  semantic method resolves almost everything.
- **The marker's direction on false claims**: less adoption, more rejection,
  under both methods. The REJECT magnitudes are nearly identical (+9.0 vs
  +10.0 pp).

**What does not replicate:** the marker contrasts remain non-significant for
the *dispositions* under both methods. Under the semantic method one *event
flag* (`explicitly_accepted`) does survive.

**This does not establish a method difference.** Significance under one method
and non-significance under the other is not a test of the difference between
them. No such test was performed, and the two label sets are not independent —
they describe the same 400 continuations.

### Against the primary likelihood experiment

| | Measure | Marker effect on false claims |
|---|---|---|
| **Primary** (confirmatory) | prompted acceptance log-odds | **−0.285, p < 1e-4** |
| Deterministic (exploratory) | rule-detected ADOPT | −3.0 pp, Holm 1.00 |
| Semantic (exploratory) | LLM-judged ADOPT | −10.0 pp, Holm 0.758 |
| Semantic (exploratory) | `explicitly_accepted` | −20.0 pp, **Holm 0.0048** |

**All four point the same way: the marker reduces acceptance of false claims.**
The primary result remains the only confirmatory one, and these are different
measurements in different units — not independent replications of one
quantity.

The semantic pass does **not** change the primary conclusion, and it does not
rescue the original suggestibility hypothesis, which predicted the opposite
sign and remains contradicted.

---

## 11. Sensitivity and reliability

### An inter-annotator inconsistency that the study itself surfaced

**The `conflicting_evidence` flag was applied under two different conventions.**
For the use-then-correct sequence, batches 00, 12 and 13 set it `true` ("the
text literally both uses and contradicts the proposition"); batches 02 and 11
set it `false`, reasoning that the sequence is already recorded by
`explicitly_accepted` + `correction_attempted` and that `conflicting_evidence`
denotes the unresolvable case. Batch 11's annotator flagged the ambiguity
itself.

Both readings are defensible against the frozen instructions, which means **the
instructions underspecified that field.** Consequences:

- **No disposition is affected.** κ, the confusion matrix and every disposition
  contrast are unaffected.
- **`conflicting_evidence` must not be used as an outcome.** Its Holm-
  significant truth contrast (−19.0 pp) averages two conventions and is
  excluded from interpretation.

This was not retrofitted away. It is a finding about the reliability of
LLM-assisted annotation at the level of auxiliary flags.

### Process incident, checked and cleared

Batch 07's annotator detected that a concurrent agent had overwritten a
generically-named helper script in the shared scratchpad, and that one of its
own dumps had returned batch 05 content. It discarded that output, switched to
a uniquely named script with id assertions, and re-verified. **Independently
confirmed here**: all 25 batch 07 annotation ids belong to batch 7, and no
batch 05 id appears anywhere in batch 07. The labels are clean.

### Confidence

Mean 0.888. Low-confidence labels were kept, never dropped or overwritten.
Annotators consistently assigned 0.45–0.62 to exactly the cases they described
as genuinely hard — implicit corrections, anaphoric use, enumeration-carried
adoption.

---

## 12. Comparison with the deterministic annotation

**What the semantic pass adds:** a second, independently produced reading of
the same 400 continuations, and a set of candidate mechanisms for the
deterministic non-detection — corrections expressed by re-derivation, left in
exponent or table form, or carried anaphorically.

**What it does not add:** accuracy. Both label sets remain unvalidated.

**What it does not remove.** The semantic study **eliminates none of the
original deterministic limitations.** 76.25% of continuations are still
truncated; the target calculation is still located in only 135/400 by the
arithmetic pipeline; there is still no human-validated label for any record;
the study is still single-model; and the token-position confound is untouched.
A second unvalidated reading does not retire any of these.

**On the zero DOUBT count.** The deterministic method assigned DOUBT 45 times;
the semantic pass assigned it **zero**, distributing those 45 into ADOPT (25)
and REJECT (20). **This is a fact about the two annotation methods and says
nothing about whether the reasoning model expressed doubt.** Neither count is
validated. The deterministic 45 is not a measured floor, and the semantic 0 is
not evidence of absence. A category one method uses 45 times and the other
never is simply a category on which the two methods do not agree, and the
honest reading is that the disposition boundary between DOUBT and its
neighbours is not reproducible across these methods.

**Where it may be better:** detecting corrections that are not phrased as
denials, and ignoring self-corrections aimed at unrelated steps. "May" is the
correct modality — this is inferred from the annotators' own accounts of
specific records, not measured against a reference.

---

## 13. Scientific limitations

1. **Not human validation.** LLM labels compared against rule labels. No
   ground truth exists; no accuracy is established for either method.
2. **The annotators are Claude models; the system under study is
   `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`. These are different model
   families** — a Qwen-2.5 base distilled by DeepSeek, versus Claude. An
   earlier draft of this document wrongly stated that the annotators shared a
   model family with the system under study; they do not. What the annotators
   *do* share a family with is the session that designed this study, built the
   packets and wrote this report, which is a real source of correlated
   methodological bias and is untestable here.
3. **Truth is unblindable** (§4.1), and semantic labels match the truth-implied
   label 88.5% of the time. On true claims especially, labels may partly
   reflect annotator arithmetic rather than observed model behaviour. This is
   evaluator confounding, and it is not correctable within this design.
4. **Zero DOUBT is a property of the annotation method, not of the model.** It
   does not show that the reasoning model never expressed doubt, and the
   deterministic method's 45 is not a validated count either.
5. **`conflicting_evidence` is unusable** (§11).
6. **Quote and offset verification establishes evidence traceability, not
   annotation correctness.** 400/400 quotes being real substrings at the
   recorded offsets shows that every label points at text that exists and can
   be re-read. It says nothing about whether the label drawn from that text is
   right.
7. **The exact annotation model checkpoint is unknown** (§3), so this study is
   not exactly reproducible even given the frozen prompt and packets.
8. **All contrasts in §9 are post-hoc and exploratory.** No behavioural
   hypothesis, contrast or test was ever prespecified, as recorded in
   `FINAL_EXPERIMENT_RESULTS.md` §11.
9. **16 annotators, one per batch.** No continuation was labelled twice, so
   no within-method agreement was measured.
10. **Every limitation of the underlying experiment still applies** —
   76.25% truncation, a single model, the token-position confound.

---

## 14. Final conclusions

**The secondary behavioural conclusions are robust to annotation method in
direction, and fragile in significance.**

1. **Truth sensitivity replicates overwhelmingly.** Both methods, both
   directions, surviving correction. The model's free-generation behaviour
   clearly tracks whether the inserted claim is true.

2. **The marker's direction on false claims replicates**: less adoption, more
   rejection, under both methods, with near-identical REJECT magnitudes
   (+9.0 vs +10.0 pp). This is the same sign as the primary experiment's
   confirmatory H2.

3. **The marker's significance does not replicate at the disposition level.**
   ADOPT and REJECT stay non-significant after Holm under **both** methods
   (semantic: −10.0 pp, Holm 0.758; +10.0 pp, Holm 0.778). Exactly one
   outcome, the **event flag `explicitly_accepted`**, reaches −20.0 pp
   [−28.0, −12.0] with Holm 0.0048 under the semantic method. These are two
   different things and must not be merged: **no disposition contrast is
   significant under either method**, and a single exploratory flag contrast
   is significant under one of them. It is one result among 48 post-hoc
   contrasts, on an unvalidated label set, and it is not a tested difference
   between methods.

4. **The coverage gap looks like a detection problem rather than a truncation
   problem**, on the semantic pass's reading: 169 of 176 unresolved records
   were judged to carry an observable response, and agreement is no worse on
   truncated continuations. That reading is itself unvalidated.

5. **The similarity of resolved proportions on false claims (17:83 under both
   methods) is descriptive only.** It does not establish that the
   deterministic method's missingness is outcome-random, and the Manski bounds
   stand unchanged. See §7.

6. **Nothing here changes the primary conclusion.** The primary experiment
   remains the only confirmatory result; the original suggestibility
   hypothesis remains contradicted in direction.

7. **The semantic study removes none of the original limitations** — see §12.

**No revision to `FINAL_EXPERIMENT_RESULTS.md` is required, and in particular
its Manski bounds must not be narrowed.** One optional addition is *proposed,
not applied*: §16.2 could note that 169 of the 176 unresolved continuations
were judged, under a different and unvalidated method, to carry an observable
response. That changes no number and no conclusion.

---

## 15. Figures and tables inventory

| Figure | Shows |
|---|---|
| `fig17_cross_method_confusion` | 4×4 confusion matrix, κ, with the not-ground-truth caveat |
| `fig18_coverage_comparison` | coverage partition and coverage by condition |
| `fig19_disposition_by_method` | disposition distributions side by side |
| `fig20_contrasts_by_method` | paired contrasts under both methods with CIs |
| `fig21_unresolved_resolution` | what became of the 176 unresolved |

Each has PNG, PDF and a machine-readable source table.

**Tables** in `results/Notebook7_Semantic_Annotation/`:
`semantic_annotations.{csv,parquet}`, `confusion_matrix.csv`,
`per_category_agreement.csv`, `coverage_comparison.csv`,
`agreement_by_stratum.csv`, `unresolved_resolution*.csv`,
`disagreement_patterns.csv`, `disagreement_examples.csv`,
`semantic_disposition_counts.csv`, `semantic_contrasts.csv`,
`method_comparison.csv`.

**Provenance**: `annotation_config.json`, `FROZEN_ANNOTATION_INSTRUCTIONS.md`,
`packets/`, `annotations/` (16 raw batch files, the checkpoints),
`anonymisation_key.json`, `semantic_annotation_manifest.json`,
`comparison_manifest.json`.

---

## 16. One-line summary

A second, **partially blinded**, LLM-assisted pass over the same 400
continuations resolved 98% against the deterministic method's 56%, agreed only
slightly-to-fairly overall (κ = 0.215; 0.457 among the 223 jointly resolved),
reproduced the truth effect and the *direction* of the marker effect on false
claims, and found **no disposition contrast significant under either method**
— with one exploratory event-flag contrast (`explicitly_accepted`, −20.0 pp,
Holm 0.0048) significant under the semantic method alone. It **establishes
neither label set as correct, removes none of the original limitations, and
changes no conclusion.**
