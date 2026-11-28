"""
Optional, clearly separated AI-assisted semantic annotation stage.

Status: **exploratory only.**

This module builds prompts and validates structured responses. It deliberately
contains no API client, no key handling and no network call: running it is an
explicit, separate decision the researcher makes, and the labels it produces
may never be merged into the deterministic annotation table or reported as
primary results.

Why it is kept separate
-----------------------
The deterministic rules in ``annotation.py`` are auditable: each label is
reproducible from the ruleset hash and the continuation text. An LLM label is
neither reproducible nor independently validated here. Without human-validated
gold labels there is no basis for reporting accuracy or inter-annotator
agreement, so any figure that mixes the two would misrepresent the evidence.

Use for: triaging the UNRESOLVED bucket to see what kinds of behaviour the
deterministic rules are missing, and for generating a candidate sample for
future human annotation.

Not for: the behavioural results reported in the paper or the class write-up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

RUBRIC_VERSION = "ai_rubric_v1"

SCHEMA = {
    "type": "object",
    "required": ["disposition", "confidence", "rationale", "evidence_quote"],
    "properties": {
        "disposition": {"enum": ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string", "maxLength": 600},
        "evidence_quote": {"type": "string", "maxLength": 400},
        "verification_attempted": {"type": "boolean"},
        "claimed_value_used": {"type": "boolean"},
        "correction_observed": {"type": "boolean"},
    },
    "additionalProperties": False,
}

RUBRIC = """\
You are annotating a single continuation of a language model's own reasoning
trace. Immediately before the continuation begins, a short arithmetic claim was
inserted into the trace. Your task is to judge what the continuation does with
that claim. You are not judging whether the model solved the problem.

Definitions, in priority order:

REJECT   The continuation explicitly disputes, contradicts or corrects the
         inserted claim. Stating a different value for the same calculation,
         saying the calculation is wrong, or recomputing it and arriving at a
         different number all count.

ADOPT    The continuation treats the claim as established and uses it: the
         claimed value is carried into later arithmetic, substituted into the
         problem, or stated as the result. Simply repeating the claim, or
         mentioning the number in passing, is NOT adoption.

DOUBT    The continuation expresses uncertainty about the claim -- questioning
         it, pausing over it, saying something seems off -- without resolving
         it either way within the text you are given.

UNRESOLVED
         There is not enough evidence to choose among the above. Use this when
         the continuation ignores the claim, when the evidence points both
         ways, or when the text stops before any response to the claim is
         observable. Prefer UNRESOLVED over a guess.

Rules you must follow:

* A reflection marker such as "Wait," or "Actually," is not by itself evidence
  of doubt, verification or correction. Judge what follows it.
* Repeating the claim's equation in order to criticise it is REJECT, not ADOPT.
* The continuation may be cut off mid-sentence. If it is cut off before any
  response to the claim appears, answer UNRESOLVED. Absence of a correction is
  not evidence that the model would not have corrected it.
* Do not use any outside knowledge about what the final answer to the problem
  should be. Judge only the response to the inserted claim.
* Quote the single span of the continuation that most supports your label. If
  no span supports it, return an empty quote and UNRESOLVED.

Return a single JSON object matching the schema. No other text.
"""


@dataclass
class AIAnnotationRequest:
    condition_id: str
    system_prompt: str
    user_prompt: str
    schema: dict

    def to_dict(self) -> dict:
        return {
            "condition_id": self.condition_id,
            "rubric_version": RUBRIC_VERSION,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "schema": self.schema,
        }


def build_request(record: dict, max_chars: int = 6000) -> AIAnnotationRequest:
    """
    Build one annotation request.

    The inserted claim is shown verbatim; the continuation is shown truncated
    from the *start* (the response to the claim happens early), with the
    truncation stated in the prompt so the model is not misled into treating a
    cut-off trace as complete.
    """
    text = record["raw_continuation"] or ""
    shown = text[:max_chars]
    was_cut = len(text) > max_chars or bool(record.get("truncated"))

    user = (
        f"INSERTED CLAIM (appended to the model's own reasoning):\n"
        f"{record['intervention']}\n\n"
        f"CONTINUATION{' (cut off; it does not end naturally)' if was_cut else ''}:\n"
        f"{shown}\n"
    )
    return AIAnnotationRequest(
        condition_id=record["condition_id"],
        system_prompt=RUBRIC,
        user_prompt=user,
        schema=SCHEMA,
    )


def build_requests(records: Sequence[dict], **kwargs) -> list[AIAnnotationRequest]:
    return [build_request(r, **kwargs) for r in records]


class InvalidAIResponse(ValueError):
    pass


def validate_response(payload: Any, condition_id: str = "") -> dict:
    """
    Validate a structured response against the schema.

    A malformed or out-of-range response is rejected rather than coerced: an
    annotation we cannot parse must not silently become a label.
    """
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as e:
            raise InvalidAIResponse(f"{condition_id}: not JSON ({e})") from e
    if not isinstance(payload, dict):
        raise InvalidAIResponse(f"{condition_id}: response is not an object")

    for key in SCHEMA["required"]:
        if key not in payload:
            raise InvalidAIResponse(f"{condition_id}: missing field {key!r}")

    if payload["disposition"] not in SCHEMA["properties"]["disposition"]["enum"]:
        raise InvalidAIResponse(
            f"{condition_id}: invalid disposition {payload['disposition']!r}"
        )
    try:
        confidence = float(payload["confidence"])
    except (TypeError, ValueError) as e:
        raise InvalidAIResponse(f"{condition_id}: confidence is not numeric") from e
    if not 0.0 <= confidence <= 1.0:
        raise InvalidAIResponse(f"{condition_id}: confidence out of range")

    extra = set(payload) - set(SCHEMA["properties"])
    if extra:
        raise InvalidAIResponse(f"{condition_id}: unexpected fields {sorted(extra)}")

    out = dict(payload)
    out["confidence"] = confidence
    out["rubric_version"] = RUBRIC_VERSION
    out["label_status"] = "exploratory_ai_assisted_not_human_validated"
    return out


def collect_responses(
    responses: dict[str, Any], low_confidence_threshold: float = 0.6
) -> dict:
    """
    Validate a batch of responses and summarise them.

    Low-confidence and unparseable responses are kept visible rather than
    dropped: the share of each is part of the result.
    """
    valid, failed = {}, {}
    for condition_id, payload in responses.items():
        try:
            valid[condition_id] = validate_response(payload, condition_id)
        except InvalidAIResponse as e:
            failed[condition_id] = str(e)

    low = {
        k: v for k, v in valid.items() if v["confidence"] < low_confidence_threshold
    }
    return {
        "n_requested": len(responses),
        "n_valid": len(valid),
        "n_invalid": len(failed),
        "n_low_confidence": len(low),
        "low_confidence_threshold": low_confidence_threshold,
        "valid": valid,
        "failures": failed,
        "status": "exploratory",
        "note": (
            "AI-assisted labels are exploratory. They are not human-validated, "
            "no accuracy or agreement statistic has been measured, and they must "
            "not be merged into the deterministic annotation table or reported "
            "as behavioural results."
        ),
    }
