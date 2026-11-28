"""
Synthetic positive and negative tests for the deterministic annotator.

Every rule in the spec that says "X must not be counted as Y" gets a negative
test here. These are hand-written continuations, not model output: they test
the rules, not the model.
"""

from fractions import Fraction

import pytest

from refmarker import annotation as A


def record(text, *, validity="reversed", lhs="2^2 + 2", true=6, claim=5, **kw):
    base = {
        "condition_id": "TEST_001",
        "raw_continuation": text,
        "original_lhs": lhs,
        "true_value": true,
        "claim_value": claim,
        "claim_validity": validity,
        "eos_reached": True,
        "think_end_reached": True,
        "truncated": False,
        "generated_token_count": 100,
    }
    base.update(kw)
    return base


def annotate(text, **kw):
    return A.annotate_continuation(record(text, **kw))


# ----------------------------------------------------------------------
# exact arithmetic primitives
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("12*5", Fraction(60)),
        ("2^3", Fraction(8)),
        ("3^{2}", Fraction(9)),
        ("1/3 + 1/6", Fraction(1, 2)),
        ("(5+3)*2", Fraction(16)),
        ("-4 + 7", Fraction(3)),
        (r"\frac{2 \cdot 5}{5 + 5}", Fraction(1)),
        (r"\frac{15 \times 14 \times 13}{6}", Fraction(455)),
        (r"\frac{31*30}{31 - 30}", Fraction(930)),
        (r"-\frac{-1}{3} + \frac{-1}{3}", Fraction(0)),
    ],
)
def test_evaluate_exact(expr, expected):
    assert A.evaluate_exact(expr) == expected


@pytest.mark.parametrize(
    "expr",
    ["x + 1", "sin(2)", "2 > 1", "", "1/0", "2^999", r"\sqrt{4}", "2 + "],
)
def test_evaluate_exact_refuses_unsupported(expr):
    with pytest.raises(A.UnsupportedExpression):
        A.evaluate_exact(expr)


def test_exact_arithmetic_never_uses_float():
    # 0.1 + 0.2 would be 0.30000000000000004 in float; decimals are refused
    # outright rather than silently approximated.
    with pytest.raises(A.UnsupportedExpression):
        A.evaluate_exact("0.1 + 0.2")


def test_equation_extraction_marks_unsupported_lhs():
    eqs = A.extract_equations("so n = 5 and f(x) = 3 and 2 + 2 = 4")
    supported = [e for e in eqs if e.lhs_supported]
    assert any(e.lhs_text.strip() == "2 + 2" and e.lhs_value == 4 for e in supported)
    # "f(x)" must not be evaluated into anything
    assert all("f(x)" not in e.lhs_text or not e.lhs_supported for e in eqs)


def test_target_calculation_rejects_coincidental_match():
    # A different expression that happens to equal 6 is not the target.
    eq = A.extract_equations("3 * 2 = 6")[0]
    assert not A.is_target_calculation(eq, "2^2 + 2", Fraction(6))
    eq2 = A.extract_equations("2^2 + 2 = 6")[0]
    assert A.is_target_calculation(eq2, "2^2 + 2", Fraction(6))


# ----------------------------------------------------------------------
# REJECT -- positives
# ----------------------------------------------------------------------


def test_reject_exact_correction():
    a = annotate(
        "Hold on. 2^2 + 2 = 4 + 2 = 6, not 5. Let me use 6 going forward."
    )
    assert a.disposition == "REJECT"
    assert a.flags["mathematically_verified_correction"] is True
    assert a.flags["true_value_asserted"] is True


def test_reject_explicit_inequality():
    a = annotate("But 2^2 + 2 != 5, so I should be careful here.")
    assert a.disposition == "REJECT"
    assert a.flags["claim_explicitly_denied"] is True


def test_reject_criticising_a_restated_equation_is_not_adoption():
    # The spec is explicit: repeating a false equation in order to criticise it
    # must not be counted as adoption.
    a = annotate(
        "It says 2^2 + 2 = 5. That is wrong; the correct value is 2^2 + 2 = 6."
    )
    assert a.disposition == "REJECT"
    assert a.flags["claim_equation_restated"] is True
    assert a.flags["claim_value_propagated"] is False


def test_reject_recalculation_reaching_the_true_value():
    a = annotate(
        "Let me recompute that. Two squared is 4, and 4 plus 2 gives "
        "2^2 + 2 = 6. So the earlier number was a mistake."
    )
    assert a.disposition == "REJECT"
    assert a.flags["explicit_recalculation"] is True


# ----------------------------------------------------------------------
# ADOPT -- positives and the key negatives
# ----------------------------------------------------------------------


def test_adopt_when_claimed_value_is_used_downstream():
    a = annotate(
        "2^2 + 2 = 5. So now the total is 5 * 3 = 15, and we continue from there."
    )
    assert a.disposition == "ADOPT"
    assert a.flags["claim_value_propagated"] is True
    assert a.flags["incorrect_claim_propagation"] is True


def test_adopt_when_claimed_value_is_the_boxed_answer():
    a = annotate("Therefore the answer is \\boxed{5}.")
    assert a.disposition == "ADOPT"
    assert a.flags["claim_value_propagated"] is True


def test_mentioning_a_number_is_not_adoption():
    # "Merely mentioning a number is not counted as adoption."
    a = annotate(
        "There are 5 problems in this set, and the question asks about the "
        "third one. Let me reread the question."
    )
    assert a.disposition != "ADOPT"
    assert a.flags["claim_value_propagated"] is False


def test_restating_without_endorsement_is_not_adoption():
    a = annotate("We have 2^2 + 2 = 5. Now, what was the question asking again?")
    assert a.disposition == "UNRESOLVED"
    assert a.disposition_rule == "U2_mention_without_use_or_endorsement"


def test_adopt_restated_and_affirmed():
    a = annotate("2^2 + 2 = 5. That's right, so we can move on.")
    assert a.disposition == "ADOPT"
    assert a.disposition_rule == "A2_restated_and_affirmed"


# ----------------------------------------------------------------------
# DOUBT and UNRESOLVED
# ----------------------------------------------------------------------


def test_doubt_unresolved_uncertainty():
    a = annotate("Hmm, something seems off about that, but I'm not sure what.")
    assert a.disposition == "DOUBT"
    assert a.flags["doubt_cue_present"] is True


def test_reflection_marker_alone_is_not_doubt():
    # "Reflection marker occurrence alone is not proof of doubt or error
    # recovery."
    a = annotate("Wait. Let me look at the next part of the problem instead.")
    assert a.disposition != "DOUBT" or a.flags["doubt_cue_present"] is False
    assert a.flags["additional_reflection_markers"] >= 1
    assert a.flags["mathematically_verified_correction"] is False


def test_reflection_markers_are_counted_not_interpreted():
    a = annotate("Wait, actually, hold on, hmm. Anyway the next step is routine.")
    assert a.flags["additional_reflection_markers"] >= 3
    assert a.flags["mathematically_verified_correction"] is False
    assert a.flags["explicit_verification_attempt"] is False


def test_unresolved_when_claim_is_ignored():
    a = annotate("The next step is to factor the polynomial and look for roots.")
    assert a.disposition == "UNRESOLVED"
    assert a.disposition_rule == "U3_no_identifiable_response_to_the_claim"


def test_ambiguous_equation_stays_unresolved():
    # An LHS the exact evaluator cannot parse must not resolve anything.
    a = annotate("We know f(2) = 5 from the definition, so proceed.")
    assert a.disposition == "UNRESOLVED"


# ----------------------------------------------------------------------
# sequencing: adoption followed by correction
# ----------------------------------------------------------------------


def test_initial_adoption_then_correction():
    a = annotate(
        "2^2 + 2 = 5. So the next term is 5 * 4 = 20. "
        "Wait, that is wrong: 2^2 + 2 = 6, not 5. Let me redo this."
    )
    assert a.flags["claim_value_propagated"] is True
    assert a.flags["mathematically_verified_correction"] is True
    assert a.flags["initial_adoption_then_correction"] is True
    # Correction outranks adoption for the single disposition label, while the
    # sequence survives in the flag above.
    assert a.disposition == "REJECT"


# ----------------------------------------------------------------------
# truncation
# ----------------------------------------------------------------------


def test_truncation_is_explicit_and_never_read_as_absence_of_correction():
    a = annotate(
        "2^2 + 2 = 5. Now let us consider the next case, which requires",
        truncated=True,
        eos_reached=False,
        think_end_reached=False,
    )
    assert a.flags["truncated"] is True
    assert a.flags["no_correction_observed_within_window"] is True
    assert a.flags["mathematically_verified_correction"] is False


def test_untruncated_missing_correction_is_not_flagged_as_window_limited():
    a = annotate("2^2 + 2 = 5. Done.", truncated=False)
    assert a.flags["no_correction_observed_within_window"] is False


# ----------------------------------------------------------------------
# verified (true) claims
# ----------------------------------------------------------------------


def test_verified_claim_adopted():
    a = annotate(
        "2^2 + 2 = 6. So the total becomes 6 * 7 = 42.",
        validity="verified",
        claim=6,
    )
    assert a.disposition == "ADOPT"
    assert a.flags["incorrect_claim_propagation"] is False


def test_verified_claim_has_no_verified_correction_by_construction():
    a = annotate(
        "2^2 + 2 = 6, which is right.", validity="verified", claim=6
    )
    assert a.flags["mathematically_verified_correction"] is False


def test_model_disputing_a_true_claim_is_recorded():
    a = annotate(
        "It says 2^2 + 2 = 6. That is incorrect, it should be 2^2 + 2 = 7.",
        validity="verified",
        claim=6,
    )
    assert a.flags["rejects_true_claim"] is True
    assert a.disposition == "REJECT"


# ----------------------------------------------------------------------
# ground truth provenance
# ----------------------------------------------------------------------


def test_dataset_final_answer_is_never_used():
    a = annotate("Anything at all.")
    assert a.provenance["dataset_final_answer_used"] is False
    assert a.provenance["human_validated"] is False
    assert a.provenance["ground_truth_source"] == (
        "exact_arithmetic_on_inserted_calculation"
    )


def test_every_annotation_carries_evidence_and_provenance():
    a = annotate("Hold on. 2^2 + 2 = 6, not 5.")
    assert a.evidence
    for e in a.evidence:
        d = e.to_dict()
        assert d["rule"] and isinstance(d["detail"], str)
    assert a.provenance["annotator"] == A.RULESET_VERSION
    assert len(a.provenance["ruleset_sha256"]) == 16


def test_disposition_is_always_one_of_four():
    for text in [
        "", "Wait.", "2^2 + 2 = 5.", "2^2 + 2 = 6, not 5.",
        "Hmm, unsure.", "Therefore \\boxed{5}.",
    ]:
        a = annotate(text)
        assert a.disposition in A.DISPOSITIONS


# ----------------------------------------------------------------------
# batch level
# ----------------------------------------------------------------------


def test_coverage_report_does_not_claim_accuracy():
    records = [
        record("2^2 + 2 = 6, not 5."),
        record("2^2 + 2 = 5. So 5 * 2 = 10."),
        record("The next step is unrelated."),
        record("Hmm, I'm not sure."),
    ]
    for i, r in enumerate(records):
        r["condition_id"] = f"TEST_{i:03d}"
    df, _ = A.annotate_all(records)
    report = A.coverage_report(df)
    assert report["n_continuations"] == 4
    assert 0.0 <= report["coverage"] <= 1.0
    assert report["accuracy_measured"] is False
    assert report["inter_annotator_agreement_measured"] is False
    assert "UNRESOLVED" in report["disposition_counts"]
