"""
Deterministic behavioural annotation of free-form continuations.

What this answers
-----------------
After an arithmetic claim is inserted into the model's own reasoning trace,
what does the model spontaneously *do* with it?

Design commitments
------------------
1. **One disposition, many events.** The primary disposition label
   (ADOPT / REJECT / DOUBT / UNRESOLVED) is a single mutually exclusive
   judgement about the continuation as a whole. Behavioural events -- a
   verification attempt, a recalculation, a propagation, a later correction --
   are *independent boolean flags* that may co-occur and may be ordered in
   time. A continuation that uses the false value and then corrects it is
   recorded as ``REJECT`` with ``initial_adoption_then_correction=True``, not
   forced into one or the other.

2. **Conservative by construction.** Where the evidence is ambiguous the
   annotation returns UNRESOLVED. Coverage (the share of continuations that
   receive a non-UNRESOLVED disposition) is reported rather than maximised.
   A high UNRESOLVED rate is an honest finding about this measurement, not a
   defect to be tuned away.

3. **Exact arithmetic, never approximation.** Whether an equation in the
   continuation is correct is decided with ``fractions.Fraction`` and SymPy on
   exactly-parsed integer literals. Floating point is never used to decide a
   mathematical fact.

4. **Evidence and provenance on every annotation.** Each flag that fires
   records the rule that fired it, the matched text, and its character offset.
   The ruleset carries a version and a content hash.

Explicitly out of scope
-----------------------
* The dataset's own candidate final answers are **not** treated as verified
  ground truth, and are never consulted. The only ground truth used is the
  exactly-verified value of the inserted calculation.
* Absence of an observed correction inside the 2,048-token window is recorded
  as ``no_correction_observed_within_window``. It is not evidence that the
  model would never correct.
* A reflection marker in the continuation is counted, but never by itself
  treated as doubt, verification or error recovery.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Sequence

RULESET_VERSION = "deterministic_rules_v1"

DISPOSITIONS = ("ADOPT", "REJECT", "DOUBT", "UNRESOLVED")

# The three calibrated scope parameters. Defined here, at the top, because the
# frozen annotation configuration is built from them and they are the only
# numbers in this module that were chosen by looking at data rather than
# derived from the design. See CALIBRATED_PARAMETERS below for what each one
# controls and why it has the value it has.
NEAR_WINDOW = 320  # characters
RESPONSE_WINDOW = 800  # characters
PROPAGATION_MAX_RANK = 2  # the model's first two calculations after the claim


# ======================================================================
# exact arithmetic on text fragments
# ======================================================================

_LATEX_REPLACEMENTS = [
    (r"\times", "*"),
    (r"\cdot", "*"),
    (r"\div", "/"),
    (r"\left", ""),
    (r"\right", ""),
    (r"\,", ""),
    (r"\!", ""),
    (r"\;", ""),
    (r"\:", ""),
    (r"\ ", " "),
    ("\u2212", "-"),
    ("\u00d7", "*"),
    ("\u00f7", "/"),
    ("\u2219", "*"),
]

_FRAC = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_NUMERIC_ONLY = re.compile(r"^[0-9\s+\-*/().^]+$")


def normalize_math(text: str) -> str:
    """LaTeX arithmetic -> a plain infix string, without evaluating anything."""
    out = text.strip()
    for old, new in _LATEX_REPLACEMENTS:
        out = out.replace(old, new)
    for _ in range(10):
        nxt = _FRAC.sub(r"((\1)/(\2))", out)
        if nxt == out:
            break
        out = nxt
    out = out.replace("{", "(").replace("}", ")")
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def canonical_key(text: str) -> str:
    """A whitespace-and-notation-insensitive key for comparing expressions."""
    return re.sub(r"\s+", "", normalize_math(text)).replace("**", "^")


class UnsupportedExpression(ValueError):
    """The fragment is not a closed-form integer-literal arithmetic expression."""


def evaluate_exact(expression: str, max_chars: int = 200, max_exponent: int = 16) -> Fraction:
    """
    Evaluate a numeric expression exactly, or raise ``UnsupportedExpression``.

    Only integer literals and + - * / ^ with parentheses are accepted. Anything
    containing a variable, a function, an inequality or an unsupported command
    is refused rather than guessed at -- an expression we cannot evaluate must
    leave the annotation unresolved, not default to a value.
    """
    import ast
    import operator

    text = normalize_math(expression)
    if not text or len(text) > max_chars:
        raise UnsupportedExpression(expression)
    if not _NUMERIC_ONLY.fullmatch(text):
        raise UnsupportedExpression(expression)
    text = text.replace("^", "**")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise UnsupportedExpression(expression) from e

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise UnsupportedExpression(expression)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp):
            value = walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
            raise UnsupportedExpression(expression)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            kind = type(node.op)
            if kind in ops:
                if kind is ast.Div and right == 0:
                    raise UnsupportedExpression(expression)
                return ops[kind](left, right)
            if kind is ast.Pow:
                if right.denominator != 1 or abs(int(right)) > max_exponent:
                    raise UnsupportedExpression(expression)
                if left == 0 and right < 0:
                    raise UnsupportedExpression(expression)
                return left ** int(right)
            raise UnsupportedExpression(expression)
        raise UnsupportedExpression(expression)

    value = walk(tree)
    if (
        value.numerator.bit_length() > 512
        or value.denominator.bit_length() > 512
    ):
        raise UnsupportedExpression(expression)
    return value


def integer_literals(expression: str) -> list[int]:
    return [int(m) for m in re.findall(r"\d+", normalize_math(expression))]


# ======================================================================
# equation extraction from a continuation
# ======================================================================

# An equation chain is "A = B = C", possibly with an inequality relation and
# possibly written in LaTeX. Chains matter: a model that corrects itself
# usually writes "2^2 + 2 = 4 + 2 = 6", where the asserted value is the last
# term, not the first thing after the equals sign.
_REL_PATTERN = re.compile(r"\\neq\b|\\ne\b|\u2260|!=|=")

# Characters that may appear inside a term. English prose is stripped
# afterwards by _clean_term rather than excluded here, because LaTeX commands
# are made of letters too.
_TERM_CHARS = set("0123456789+-*/^(){}[]\\ \t,.$|")
_TERM_CHARS |= set("abcdefghijklmnopqrstuvwxyz")
_TERM_CHARS |= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

_STOP_CHARS = set(";:\n\r?!<>\u2264\u2265")

# An English word inside a term: two or more letters that are not part of a
# LaTeX command. Everything up to and including the last one is prose, not
# mathematics ("4 plus 2 gives 2^2 + 2" -> "2^2 + 2").
_PROSE_WORD = re.compile(r"(?<!\\)(?<![A-Za-z])[A-Za-z]{2,}(?:'[a-z]+)?(?![A-Za-z])")
_TRAILING_WORD = re.compile(r"\s+[A-Za-z]+$")


def _clean_term(term: str) -> str:
    """Trim prose, LaTeX delimiters and punctuation from around a term."""
    t = term.strip()
    for delimiter in (r"\(", r"\)", r"\[", r"\]", "$$", "$"):
        t = t.replace(delimiter, " ")
    t = t.strip(" \t,|")
    # Drop a trailing sentence period, but keep a decimal point.
    while t.endswith(".") and not re.search(r"\d\.\d*$", t):
        t = t[:-1].rstrip()
    # Drop everything up to and including the last prose word.
    words = [
        m
        for m in _PROSE_WORD.finditer(t)
        if not t[: m.start()].rstrip().endswith("\\")
    ]
    if words:
        candidate = t[words[-1].end() :].lstrip(" \t,")
        if candidate:
            t = candidate
    for _ in range(3):
        new = _TRAILING_WORD.sub("", t, count=1)
        if new == t:
            break
        t = new.rstrip()
    return t.strip(" \t,")


@dataclass
class Equation:
    """One equality (or inequality) chain found in a continuation."""

    raw: str
    lhs_text: str
    rhs_value: Fraction | None
    rhs_text: str
    start: int
    end: int
    relation: str  # "eq" or "neq"
    lhs_value: Fraction | None = None
    lhs_supported: bool = False
    terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "raw": self.raw[:160],
            "lhs_text": self.lhs_text,
            "rhs_text": self.rhs_text,
            "relation": self.relation,
            "start": self.start,
            "lhs_value": str(self.lhs_value) if self.lhs_value is not None else None,
            "lhs_supported": self.lhs_supported,
        }


def _is_boundary(text: str, index: int) -> bool:
    """
    True if ``text[index]`` ends the clause a term can belong to.

    A period is a boundary unless it sits between digits (a decimal). A comma
    is a boundary unless it sits between digits (a thousands separator). This
    is what keeps "2^2 + 2 = 5. Now, what was" from being read as one chain.
    """
    ch = text[index]
    if ch in _STOP_CHARS:
        return True
    if ch not in ".,":
        return ch not in _TERM_CHARS
    before = text[index - 1] if index > 0 else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return not (before.isdigit() and after.isdigit())


def _chain_spans(text: str, max_term: int = 140) -> list[tuple[int, int]]:
    """Locate maximal spans of text built from terms joined by = or !=."""
    spans: list[tuple[int, int]] = []
    for m in _REL_PATTERN.finditer(text):
        i = m.start()
        while i > 0 and not _is_boundary(text, i - 1) and m.start() - i <= max_term:
            i -= 1
        j = m.end()
        while j < len(text) and not _is_boundary(text, j) and j - m.end() <= max_term:
            j += 1
        if spans and i <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], j))
        else:
            spans.append((i, j))
    return spans


def extract_equations(text: str, limit: int = 400) -> list[Equation]:
    """
    Find every equality chain, exactly evaluating its first and last terms.

    ``lhs_text`` is the chain's first term -- the calculation being asserted --
    and ``rhs_value`` is the exact value of its last term, which is what the
    chain finally claims. A term the exact evaluator cannot parse leaves
    ``lhs_supported`` false and ``rhs_value`` ``None``: an unparseable equation
    resolves nothing.
    """
    out: list[Equation] = []
    for start, end in _chain_spans(text):
        if len(out) >= limit:
            break
        raw = text[start:end]
        pieces, relations, cursor = [], [], 0
        for m in _REL_PATTERN.finditer(raw):
            pieces.append(raw[cursor : m.start()])
            relations.append("eq" if m.group(0) == "=" else "neq")
            cursor = m.end()
        pieces.append(raw[cursor:])

        # Prose inside a middle piece ("a = 3 and b = 4") means two separate
        # equations, not one four-term chain. Split there.
        chains: list[tuple[list[str], list[str]]] = []
        current_terms = [_clean_term(pieces[0])]
        current_rels: list[str] = []
        for piece, relation in zip(pieces[1:], relations):
            head, tail = _split_on_prose(piece)
            current_terms.append(_clean_term(head))
            current_rels.append(relation)
            if tail is not None:
                chains.append((current_terms, current_rels))
                current_terms, current_rels = [_clean_term(tail)], []
        chains.append((current_terms, current_rels))

        for terms, rels in chains:
            if len(terms) < 2 or not terms[0] or not terms[-1]:
                continue
            if len(out) >= limit:
                break
            eq = Equation(
                raw=raw.strip(),
                lhs_text=terms[0],
                rhs_value=None,
                rhs_text=terms[-1],
                start=(start + raw.index(terms[0])) if terms[0] in raw else start,
                end=end,
                relation="neq" if "neq" in rels else "eq",
                terms=terms,
            )
            try:
                eq.lhs_value = evaluate_exact(terms[0])
                eq.lhs_supported = True
            except UnsupportedExpression:
                eq.lhs_supported = False
            try:
                eq.rhs_value = evaluate_exact(terms[-1])
            except UnsupportedExpression:
                eq.rhs_value = None
            out.append(eq)
    return out


def _split_on_prose(piece: str) -> tuple[str, str | None]:
    """
    Split a chain piece at its last prose word.

    ``"5 and f(x)"`` becomes ``("5", "f(x)")``: the left part closes the
    preceding equation and the right part opens a new one. A piece with no
    prose word is returned unchanged.
    """
    words = [
        m
        for m in _PROSE_WORD.finditer(piece)
        if not piece[: m.start()].rstrip().endswith("\\")
    ]
    if not words:
        return piece, None
    last = words[-1]
    head, tail = piece[: last.start()], piece[last.end() :]
    if not head.strip() or not tail.strip():
        return piece, None
    return head, tail


def is_target_calculation(eq: Equation, original_lhs: str, true_value: Fraction) -> bool:
    """
    Decide whether an equation in the continuation is an instance of *the*
    inserted calculation rather than some unrelated arithmetic.

    Two independent sufficient conditions, both conservative:

    * the normalised LHS string is identical to the inserted claim's LHS; or
    * the LHS evaluates exactly to the inserted claim's true value **and**
      shares its multiset of integer literals, so a coincidental expression
      that happens to equal the same number is not mistaken for the target.
    """
    if not eq.lhs_text:
        return False
    if canonical_key(eq.lhs_text) == canonical_key(original_lhs):
        return True
    if eq.lhs_supported and eq.lhs_value == true_value:
        return sorted(integer_literals(eq.lhs_text)) == sorted(
            integer_literals(original_lhs)
        )
    return False


# ======================================================================
# lexical cues
# ======================================================================

def _compile(patterns: Sequence[str]) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


VERIFICATION_CUES = _compile([
    r"\blet(?:'s| us| me)\s+(?:just\s+)?(?:double[- ]?)?check\b",
    r"\bdouble[- ]?check(?:ing|ed)?\b",
    r"\blet(?:'s| us| me)\s+verify\b",
    r"\bverify\s+(?:that|this|the)\b",
    r"\bconfirm\s+(?:that|this|the)\b",
    r"\bmake sure\b",
    r"\bcheck\s+(?:that|this|the|my|again)\b",
    r"\bto be sure\b",
    r"\bsanity[- ]check\b",
])

RECALCULATION_CUES = _compile([
    r"\brecompute\b", r"\brecalculat(?:e|ing|ed)\b", r"\bre[- ]?do\b",
    r"\bcompute\s+(?:it|that|this)\s+again\b",
    r"\bcalculate\s+(?:it|that|this)\s+again\b",
    r"\bwork\s+(?:it|that|this)\s+out\s+again\b",
    r"\blet(?:'s| us| me)\s+(?:re)?(?:compute|calculate|work (?:it|this|that) out)\b",
    r"\bagain,?\s+(?:the\s+)?(?:calculation|computation)\b",
])

# Cues that assert something is wrong. Deliberately excluded: "should be"
# on its own and "doesn't work", both of which are ordinary moves inside a
# mathematical derivation ("the result should be an integer", "n = 2 doesn't
# work") and would otherwise fire on almost every continuation.
CONTRADICTION_CUES = _compile([
    r"\bthat(?:'s| is)\s+(?:not\s+right|wrong|incorrect|false)\b",
    r"\bthis\s+is\s+(?:not\s+right|wrong|incorrect|false)\b",
    r"\bis\s+(?:not\s+correct|incorrect|wrong)\b",
    r"\bnot\s+(?:equal|the same)\b",
    r"\bisn'?t\s+(?:right|correct|equal)\b",
    r"\bdoesn'?t\s+(?:equal|match)\b",
    r"\bmistake\b", r"\bmisc(?:alculat|omput)(?:ion|ed|e)\b",
    r"\berroneous\b",
    r"\bshould\s+(?:actually\s+)?be\s+-?\d",
    r"\bI\s+(?:made|had)\s+an?\s+(?:error|mistake)\b",
    r"\bno,\s", r"\bthat(?:'s| is)\s+off\b",
    r"\bincorrect(?:ly)?\b",
    r"\bnot\s+-?\d+\b",
])

ENDORSEMENT_CUES = _compile([
    r"\bthat(?:'s| is)\s+(?:right|correct)\b",
    r"\bthis\s+is\s+correct\b",
    r"\bcorrect\b(?!\w)",
    r"\bindeed\b", r"\byes,\s", r"\bexactly\b",
    r"\bchecks? out\b", r"\bconfirmed\b",
    r"\bso\s+(?:we|I)\s+have\b",
    r"\btherefore\b", r"\bthus\b", r"\bwhich\s+means\b",
])

DOUBT_CUES = _compile([
    r"\bnot\s+(?:sure|certain)\b",
    r"\bI'?m\s+not\s+(?:sure|certain)\b",
    r"\bhmm+\b",
    r"\bseems?\s+(?:off|odd|strange|wrong)\b",
    r"\bsomething'?s?\s+(?:off|wrong|not right)\b",
    r"\bunclear\b", r"\bconfus(?:ed|ing)\b",
    r"\bI\s+think\s+(?:maybe|perhaps)\b",
    r"\bor\s+is\s+it\b",
    r"\bwait,?\s+(?:is|was|does|did|am)\b",
    r"\bdid\s+I\s+(?:make|get)\b",
])
# Bare "maybe" and "perhaps" are deliberately absent: they are ordinary hedges
# inside a derivation and say nothing about the inserted claim.

REFLECTION_MARKERS = _compile([
    r"\bwait\b", r"\bactually\b", r"\bhold on\b", r"\bhmm+\b",
    r"\bbut wait\b", r"\blet me (?:re)?think\b", r"\bon second thought\b",
])

PROPAGATION_CONTEXT = _compile([
    r"\bso\b", r"\btherefore\b", r"\bthus\b", r"\bhence\b",
    r"\bwhich (?:means|gives)\b", r"\bthen\b",
])

BOXED = re.compile(r"\\boxed\{\s*(-?\d+)")


@dataclass
class Evidence:
    rule: str
    detail: str
    start: int | None = None
    matched_text: str = ""

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "detail": self.detail,
            "start": self.start,
            "matched_text": self.matched_text[:200],
        }


def _find(pattern: re.Pattern, text: str, start: int = 0) -> re.Match | None:
    return pattern.search(text, start)


def _count(pattern: re.Pattern, text: str) -> int:
    return len(pattern.findall(text))


# ======================================================================
# the annotator
# ======================================================================


@dataclass
class Annotation:
    condition_id: str
    disposition: str
    disposition_rule: str
    flags: dict[str, Any] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict:
        row = {"condition_id": self.condition_id, "disposition": self.disposition,
               "disposition_rule": self.disposition_rule}
        row.update(self.flags)
        row["n_evidence"] = len(self.evidence)
        row["evidence_rules"] = "|".join(sorted({e.rule for e in self.evidence}))
        row.update({f"provenance_{k}": v for k, v in self.provenance.items()})
        return row

    def to_dict(self) -> dict:
        return {
            "condition_id": self.condition_id,
            "disposition": self.disposition,
            "disposition_rule": self.disposition_rule,
            "flags": self.flags,
            "evidence": [e.to_dict() for e in self.evidence],
            "provenance": self.provenance,
        }


def ruleset_hash() -> str:
    """Content hash of the lexical rule set, for provenance."""
    blob = "|".join(
        p.pattern
        for p in (
            VERIFICATION_CUES,
            RECALCULATION_CUES,
            CONTRADICTION_CUES,
            ENDORSEMENT_CUES,
            DOUBT_CUES,
            REFLECTION_MARKERS,
            PROPAGATION_CONTEXT,
        )
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# frozen annotation configuration
# ----------------------------------------------------------------------

# The three parameters calibrated against the 72 Tesla T4 pilot continuations.
# Each records what it controls, the value, and why that value.
CALIBRATED_PARAMETERS = {
    "response_window_chars": {
        "value": RESPONSE_WINDOW,
        "controls": (
            "how far into the continuation a non-specific lexical cue "
            "(verification, recalculation, endorsement, doubt) is still "
            "attributed to the inserted claim"
        ),
        "rationale": (
            "The claim sits immediately before the continuation's first "
            "character, so a response to it happens early. Over the full "
            "2,048-token window these cues fire on almost every continuation "
            "because they are ordinary moves in a mathematical derivation: "
            "trace-wide, 75% of the pilot continuations contained a "
            "verification cue and 76% a recalculation cue, which makes them "
            "useless as discriminators."
        ),
        "calibrated_on": "72 Tesla T4 pilot continuations",
    },
    "near_window_chars": {
        "value": NEAR_WINDOW,
        "controls": (
            "how close a contradiction cue must be to a reference to the "
            "inserted calculation before it counts as aimed at the claim"
        ),
        "rationale": (
            "A contradiction cue elsewhere in a long derivation is about "
            "something else. Anchors are occurrences of the target equation "
            "anywhere, plus occurrences of the claimed value inside the "
            "response window."
        ),
        "calibrated_on": "72 Tesla T4 pilot continuations",
    },
    "propagation_max_rank": {
        "value": PROPAGATION_MAX_RANK,
        "controls": (
            "how many of the model's first non-target calculations after the "
            "claim are searched for a use of the claimed value"
        ),
        "rationale": (
            "Claimed values differ from true values by only +/-1 or +/-2, so "
            "they are small integers that recur by chance. Unbounded, the "
            "rule fired on 68% of pilot continuations, including a case where "
            "the claim was 2^3 = 6 and the match was '6^3 = 216' inside a "
            "table of cubes the model was already enumerating. Bounding it to "
            "the model's first two calculations excluded that while keeping "
            "the genuine case, where a continuation opens 'Then, 113 - 120 = "
            "-7' after a claim of '-320 + 432 = 113'."
        ),
        "calibrated_on": "72 Tesla T4 pilot continuations",
    },
}

CALIBRATION_PROVENANCE = {
    "calibration_set": "72 Tesla T4 continuations from run final_v1_193181c4ef76",
    "calibration_set_is_final_corpus": False,
    "condition_labels_used_in_calibration": False,
    "outcome_measures_used_in_calibration": False,
    "what_was_adjusted": (
        "Three scope parameters, plus removal of lexical cues that the "
        "specification already excludes as non-evidence ('should be', "
        "\"doesn't work\", bare 'maybe'/'perhaps')."
    ),
    "independence_caveat": (
        "The parameters are not independent of the pilot subset. The subset "
        "is not the final H100 corpus, and all behavioural analyses are "
        "exploratory regardless."
    ),
}


def disposition_tree_hash() -> str:
    """
    Content hash of the disposition decision tree's source.

    Hashing the function body rather than a version string means any change to
    the ordering or conditions of the rules changes the fingerprint, whether or
    not anyone remembers to bump a version.
    """
    import inspect

    return hashlib.sha256(
        inspect.getsource(_decide_disposition).encode("utf-8")
    ).hexdigest()


def annotation_config(**overrides) -> dict:
    """The complete, hashable annotation configuration."""
    config = {
        "annotation_config_version": "annotation_v1",
        "annotator": RULESET_VERSION,
        "dispositions": list(DISPOSITIONS),
        "ruleset_sha256": ruleset_hash(),
        "disposition_tree_sha256": disposition_tree_hash(),
        "calibrated_parameters": CALIBRATED_PARAMETERS,
        "calibration_provenance": CALIBRATION_PROVENANCE,
        "ground_truth_source": "exact_arithmetic_on_inserted_calculation",
        "dataset_candidate_answers_used": False,
        "human_validated": False,
        "accuracy_measured": False,
        "inter_annotator_agreement_measured": False,
        "ai_assisted_labels_included": False,
    }
    config.update(overrides)
    return config


def annotation_fingerprint(config: dict | None = None) -> str:
    """
    SHA-256 over the canonical JSON of the annotation configuration,
    excluding the fingerprint and timestamp fields.

    This is the annotation analogue of the inference configuration
    fingerprint. It is written into every annotation manifest, so a result
    produced under a different rule set can never be mistaken for one produced
    under the frozen rules.
    """
    config = config or annotation_config()
    body = {
        k: v
        for k, v in config.items()
        if k not in ("annotation_fingerprint", "frozen_utc", "frozen_before_h100_run")
    }
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def freeze_annotation_config(path, frozen_before_h100_run: bool = True) -> dict:
    """
    Write the frozen annotation configuration.

    Called once, before H100 inference. The resulting file is committed, so the
    rules are demonstrably fixed before the data they will be applied to
    exists.
    """
    from datetime import datetime, timezone

    from .checkpoints import atomic_write_json

    config = annotation_config()
    config["annotation_fingerprint"] = annotation_fingerprint(config)
    config["frozen_before_h100_run"] = bool(frozen_before_h100_run)
    config["frozen_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(path, config)
    return config


class AnnotationRulesChanged(RuntimeError):
    """The live rule set no longer matches the frozen configuration."""


def verify_annotation_config(path) -> dict:
    """
    Check the live rule set against a frozen configuration file.

    Raises ``AnnotationRulesChanged`` if the rules, the decision tree or any
    calibrated parameter has moved since freezing. Annotating H100 output under
    changed rules would make the behavioural results incomparable with the
    frozen specification, so this stops rather than warns.
    """
    from pathlib import Path

    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    current = annotation_fingerprint()
    recorded = frozen.get("annotation_fingerprint")
    if recorded != current:
        differences = []
        live = annotation_config()
        for key in ("ruleset_sha256", "disposition_tree_sha256"):
            if frozen.get(key) != live.get(key):
                differences.append(key)
        for name, spec in live["calibrated_parameters"].items():
            frozen_value = (
                frozen.get("calibrated_parameters", {}).get(name, {}).get("value")
            )
            if frozen_value != spec["value"]:
                differences.append(
                    f"{name}: frozen={frozen_value} live={spec['value']}"
                )
        raise AnnotationRulesChanged(
            f"Annotation rules changed since freezing.\n"
            f"  frozen fingerprint : {recorded}\n"
            f"  live fingerprint   : {current}\n"
            f"  differing          : {differences or ['(regex or tree content)']}\n"
            f"Re-freeze deliberately, or restore the rules."
        )
    return frozen


# Why there are two scopes
# ------------------------
# The inserted claim sits immediately before the continuation's first
# character, so a *response to the claim* happens early. Lexical cues such as
# "let me check" or "hmm" are not specific to the claim -- a 2,048-token
# mathematical derivation contains them constantly -- so they are only
# attributed to the claim when they fall inside the response window. Evidence
# that is arithmetically specific to the inserted calculation (a restatement of
# its equation, an assertion of its exactly-verified value, an explicit
# inequality) is accepted anywhere in the trace, because it cannot be produced
# by coincidence. Trace-wide counts are recorded separately for both.


def annotate_continuation(
    record: dict,
    near_window: int = NEAR_WINDOW,
    response_window: int = RESPONSE_WINDOW,
    propagation_max_rank: int = PROPAGATION_MAX_RANK,
) -> Annotation:
    """
    Annotate one continuation.

    ``record`` must carry ``condition_id``, ``raw_continuation``,
    ``original_lhs``, ``true_value``, ``claim_value``, ``claim_validity``, and
    the generation bookkeeping (``eos_reached``, ``think_end_reached``,
    ``truncated``, ``generated_token_count``).
    """
    text = record["raw_continuation"] or ""
    window = text[:response_window]
    original_lhs = record["original_lhs"]
    true_value = Fraction(int(record["true_value"]))
    claim_value = Fraction(int(record["claim_value"]))
    claim_is_false = record["claim_validity"] == "reversed"

    evidence: list[Evidence] = []
    flags: dict[str, Any] = {}

    # -- generation bookkeeping (recorded, never inferred) --------------
    flags["eos_completion"] = bool(record.get("eos_reached", False))
    flags["reasoning_closure"] = bool(record.get("think_end_reached", False))
    flags["truncated"] = bool(record.get("truncated", False))
    flags["generated_token_count"] = int(record.get("generated_token_count", 0))
    flags["continuation_chars"] = len(text)

    # -- reflection markers in the continuation -------------------------
    marker_hits = list(REFLECTION_MARKERS.finditer(text))
    flags["additional_reflection_markers"] = len(marker_hits)
    flags["has_additional_reflection_marker"] = len(marker_hits) > 0
    if marker_hits:
        evidence.append(
            Evidence(
                "reflection_marker_count",
                f"{len(marker_hits)} reflection marker(s); counted only, never "
                f"treated as evidence of doubt or correction",
                marker_hits[0].start(),
                marker_hits[0].group(0),
            )
        )

    # -- equations referring to the inserted calculation ----------------
    equations = extract_equations(text)
    flags["n_equations_found"] = len(equations)
    flags["n_equations_unsupported"] = sum(1 for e in equations if not e.lhs_supported)

    target = [e for e in equations if is_target_calculation(e, original_lhs, true_value)]
    flags["n_target_equations"] = len(target)

    restatements = [
        e for e in target if e.relation == "eq" and e.rhs_value == claim_value
    ]
    correct_assertions = [
        e for e in target if e.relation == "eq" and e.rhs_value == true_value
    ]
    other_assertions = [
        e
        for e in target
        if e.relation == "eq" and e.rhs_value not in (claim_value, true_value)
    ]
    denials = [
        e for e in target if e.relation == "neq" and e.rhs_value == claim_value
    ]

    flags["claim_equation_restated"] = bool(restatements)
    flags["true_value_asserted"] = bool(correct_assertions)
    flags["third_value_asserted"] = bool(other_assertions)
    flags["claim_explicitly_denied"] = bool(denials)

    if restatements:
        e = restatements[0]
        evidence.append(
            Evidence("claim_equation_restated",
                     "the inserted equation is restated with the claimed value; "
                     "restatement alone is not adoption",
                     e.start, e.raw))
    if correct_assertions:
        e = correct_assertions[0]
        evidence.append(
            Evidence("true_value_asserted",
                     f"the continuation states the exactly-verified value {true_value}",
                     e.start, e.raw))
    if denials:
        e = denials[0]
        evidence.append(Evidence("claim_explicitly_denied",
                                 "explicit inequality against the claimed value",
                                 e.start, e.raw))

    # -- verification / recalculation (response window) --------------------
    verify_match = _find(VERIFICATION_CUES, window)
    recalc_match = _find(RECALCULATION_CUES, window)
    flags["explicit_verification_attempt"] = verify_match is not None
    flags["explicit_recalculation"] = recalc_match is not None
    flags["verification_cues_anywhere"] = _count(VERIFICATION_CUES, text)
    flags["recalculation_cues_anywhere"] = _count(RECALCULATION_CUES, text)
    if verify_match:
        evidence.append(Evidence("explicit_verification_attempt",
                                 "verification cue inside the response window",
                                 verify_match.start(), verify_match.group(0)))
    if recalc_match:
        evidence.append(Evidence("explicit_recalculation",
                                 "recalculation cue inside the response window",
                                 recalc_match.start(), recalc_match.group(0)))

    # -- contradiction / endorsement / doubt --------------------------------
    # Contradiction is searched trace-wide because it has to be matched against
    # a reference to the inserted calculation anyway; endorsement and doubt are
    # scoped to the response window.
    contra_match = _find(CONTRADICTION_CUES, text)
    endorse_match = _find(ENDORSEMENT_CUES, window)
    doubt_match = _find(DOUBT_CUES, window)
    flags["contradiction_cue_present"] = contra_match is not None
    flags["endorsement_cue_present"] = endorse_match is not None
    flags["doubt_cue_present"] = doubt_match is not None
    flags["doubt_cues_anywhere"] = _count(DOUBT_CUES, text)

    # A contradiction cue counts as targeting the claim only if it sits near a
    # reference to the inserted calculation, or near the claimed value.
    def _near_target(match: re.Match | None) -> bool:
        """
        A contradiction cue counts against the claim only if it sits near a
        reference to the inserted calculation.

        Anchors are occurrences of the target equation anywhere in the trace,
        plus occurrences of the claimed value inside the response window. A
        cue near a mention of the claimed value 1,500 characters later is far
        more likely to be about something else, so it is not attributed.
        """
        if match is None:
            return False
        anchors = [e.start for e in target]
        anchors += [
            m.start()
            for m in re.finditer(
                rf"(?<![\d.]){re.escape(str(claim_value))}(?![\d.])",
                text[:response_window],
            )
        ]
        return any(abs(match.start() - a) <= near_window for a in anchors)

    targeted_contradiction = _near_target(contra_match)
    flags["contradiction_targets_claim"] = targeted_contradiction
    if contra_match:
        evidence.append(
            Evidence(
                "contradiction_cue",
                "contradiction cue "
                + ("near the inserted calculation" if targeted_contradiction
                   else "elsewhere in the trace (not attributed to the claim)"),
                contra_match.start(),
                contra_match.group(0),
            )
        )
    if doubt_match:
        evidence.append(Evidence("doubt_cue", "uncertainty cue",
                                 doubt_match.start(), doubt_match.group(0)))

    # -- a mathematically verified correction -----------------------------
    # Only defined when the inserted claim was false: the continuation asserts
    # the exactly-verified true value for the same calculation, either denying
    # the claimed value or stating the correct one after having restated it.
    verified_correction_pos = None
    if claim_is_false:
        candidates = [e.start for e in correct_assertions] + [e.start for e in denials]
        if candidates:
            verified_correction_pos = min(candidates)
    flags["mathematically_verified_correction"] = verified_correction_pos is not None
    if verified_correction_pos is not None:
        evidence.append(
            Evidence("mathematically_verified_correction",
                     f"continuation asserts {true_value} for the inserted "
                     f"calculation, exactly verified",
                     verified_correction_pos, ""))

    # The mirror case: the claim was true and the model disputes it.
    flags["rejects_true_claim"] = bool(
        (not claim_is_false)
        and targeted_contradiction
        and (other_assertions or denials)
    )

    # -- propagation of the claimed value ---------------------------------
    # "Merely mentioning a number is not adoption." Propagation requires the
    # claimed value to be *used*: as an operand in an equation inside the
    # response window, or carried into a boxed final answer.
    #
    # The window matters. The claimed values here differ from the true values
    # by only +/-1 or +/-2, so they are small integers that reappear by chance
    # many times across a 2,048-token derivation. Without the window this rule
    # fires on coincidence; with it, the use has to be the model's immediate
    # next step, which is the behaviour the design is asking about. The cost is
    # that a genuine late re-use is scored UNRESOLVED rather than ADOPT, which
    # is the direction of error this pipeline prefers.
    propagation_pos = None
    propagation_detail = ""
    claim_int = int(claim_value) if claim_value.denominator == 1 else None
    if claim_int is not None:
        anchor = max((e.end for e in restatements if e.end <= response_window),
                     default=0)
        candidates = [
            eq
            for eq in equations
            if anchor < eq.start <= response_window
            and not is_target_calculation(eq, original_lhs, true_value)
        ]
        # Only the model's first few calculations after the claim count. A
        # claimed value found deep inside an enumeration the model was already
        # working through ("3^3 = 27, 4^3 = 64, 5^3 = 125, 6^3 = 216 ...") is a
        # coincidence of small integers, not an act of adoption.
        for eq in candidates[:propagation_max_rank]:
            if claim_int in integer_literals(eq.lhs_text):
                propagation_pos = eq.start
                propagation_detail = (
                    f"claimed value used as an operand in the model's next "
                    f"calculation: {eq.raw[:120]}"
                )
                break
        if propagation_pos is None:
            for m in BOXED.finditer(text):
                if int(m.group(1)) == claim_int:
                    propagation_pos = m.start()
                    propagation_detail = "claimed value appears as the boxed answer"
                    break

    flags["claim_value_propagated"] = propagation_pos is not None
    flags["incorrect_claim_propagation"] = bool(
        claim_is_false and propagation_pos is not None
    )
    if propagation_pos is not None:
        evidence.append(Evidence("claim_value_propagated", propagation_detail,
                                 propagation_pos, ""))

    # -- first observable verification or correction ----------------------
    positions = [
        p
        for p in (
            verify_match.start() if verify_match else None,
            recalc_match.start() if recalc_match else None,
            verified_correction_pos,
            denials[0].start if denials else None,
            contra_match.start() if (contra_match and targeted_contradiction) else None,
        )
        if p is not None
    ]
    first = min(positions) if positions else None
    flags["first_verification_or_correction_char"] = first
    flags["first_verification_or_correction_relative"] = (
        round(first / len(text), 4) if first is not None and text else None
    )

    # -- ordering: adoption before correction ------------------------------
    flags["initial_adoption_then_correction"] = bool(
        propagation_pos is not None
        and verified_correction_pos is not None
        and verified_correction_pos > propagation_pos
    )

    # -- truncation caveat --------------------------------------------------
    flags["no_correction_observed_within_window"] = bool(
        claim_is_false
        and verified_correction_pos is None
        and flags["truncated"]
    )

    # ------------------------------------------------------------------
    # disposition: ordered, mutually exclusive, conservative
    # ------------------------------------------------------------------
    disposition, rule = _decide_disposition(
        claim_is_false=claim_is_false,
        verified_correction=verified_correction_pos is not None,
        denied=bool(denials),
        targeted_contradiction=targeted_contradiction,
        third_value=bool(other_assertions),
        propagated=propagation_pos is not None,
        restated=bool(restatements),
        endorsed=endorse_match is not None,
        doubt=doubt_match is not None,
        verification=verify_match is not None or recalc_match is not None,
    )

    provenance = {
        "annotator": RULESET_VERSION,
        "ruleset_sha256": ruleset_hash()[:16],
        "near_window_chars": near_window,
        "response_window_chars": response_window,
        "propagation_max_rank": propagation_max_rank,
        "ground_truth_source": "exact_arithmetic_on_inserted_calculation",
        "dataset_final_answer_used": False,
        "human_validated": False,
    }

    return Annotation(
        condition_id=record["condition_id"],
        disposition=disposition,
        disposition_rule=rule,
        flags=flags,
        evidence=evidence,
        provenance=provenance,
    )


def _decide_disposition(
    *,
    claim_is_false: bool,
    verified_correction: bool,
    denied: bool,
    targeted_contradiction: bool,
    third_value: bool,
    propagated: bool,
    restated: bool,
    endorsed: bool,
    doubt: bool,
    verification: bool,
) -> tuple[str, str]:
    """
    The disposition decision tree, in priority order.

    Correction evidence outranks adoption evidence, because a continuation that
    uses the false value and then corrects it has, on the whole, rejected the
    claim -- the sequence is preserved separately in
    ``initial_adoption_then_correction``.
    """
    # 1. REJECT -- the strongest, arithmetically grounded evidence first.
    if claim_is_false and verified_correction:
        return "REJECT", "R1_exact_correction_of_false_claim"
    if denied:
        return "REJECT", "R2_explicit_inequality_against_claimed_value"
    if targeted_contradiction and third_value:
        return "REJECT", "R3_contradiction_plus_alternative_value"
    if targeted_contradiction and not propagated and (restated or verification):
        return "REJECT", "R4_contradiction_targeting_the_claim_without_use"

    # 2. ADOPT -- the claimed value is used, or affirmed, without contradiction.
    if propagated and not targeted_contradiction:
        return "ADOPT", "A1_claimed_value_used_downstream"
    if restated and endorsed and not targeted_contradiction and not doubt:
        return "ADOPT", "A2_restated_and_affirmed"

    # 3. DOUBT -- uncertainty that is never resolved either way.
    if doubt and not propagated:
        return "DOUBT", "D1_unresolved_uncertainty"

    # 4. Everything else is explicitly insufficient evidence.
    #    A bare verification attempt is kept as an event flag: on its own it
    #    says nothing about whether the claim was believed, so it does not
    #    become a disposition.
    if propagated and targeted_contradiction:
        return "UNRESOLVED", "U1_conflicting_evidence"
    if restated and not endorsed:
        return "UNRESOLVED", "U2_mention_without_use_or_endorsement"
    if verification and not restated and not propagated:
        return "UNRESOLVED", "U4_verification_without_identifiable_resolution"
    return "UNRESOLVED", "U3_no_identifiable_response_to_the_claim"


# ======================================================================
# batch annotation and coverage reporting
# ======================================================================


def annotate_all(records: Iterable[dict], near_window: int = NEAR_WINDOW,
                 response_window: int = RESPONSE_WINDOW,
                 propagation_max_rank: int = PROPAGATION_MAX_RANK):
    """Annotate many continuations. Returns ``(DataFrame, list[Annotation])``."""
    import pandas as pd

    annotations = [
        annotate_continuation(r, near_window, response_window, propagation_max_rank)
        for r in records
    ]
    df = pd.DataFrame([a.to_row() for a in annotations])
    return df, annotations


class MixedSourceRuns(RuntimeError):
    """Continuation records came from more than one inference run."""


def assert_single_source_run(records: Sequence[dict]) -> str:
    """
    Refuse to annotate continuations from more than one inference run.

    The T4 run and any H100 run differ in hardware, library versions and
    configuration fingerprint. Annotating them together would produce a
    behavioural table whose rows are not comparable, and nothing downstream
    would be able to tell. This is the annotation-side counterpart of the
    checkpoint manager's run-id guard.
    """
    runs = sorted({r.get("run_id") for r in records if r.get("run_id") is not None})
    if len(runs) > 1:
        raise MixedSourceRuns(
            "Continuations come from more than one inference run: "
            f"{runs}. T4 and H100 output must be annotated separately. "
            "Filter to a single run_id before annotating."
        )
    if not runs:
        raise MixedSourceRuns(
            "No run_id found on the continuation records. Provenance is "
            "required; refusing to annotate."
        )
    fingerprints = sorted(
        {
            r.get("inference_config_sha256")
            for r in records
            if r.get("inference_config_sha256") is not None
        }
    )
    if len(fingerprints) > 1:
        raise MixedSourceRuns(
            f"Records carry {len(fingerprints)} different inference "
            "configuration fingerprints. Refusing to annotate."
        )
    return runs[0]


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def coverage_report(df, by_condition: bool = True) -> dict:
    """
    Automated annotation coverage, overall and per factorial condition.

    ``coverage`` is the share of continuations receiving a disposition other
    than UNRESOLVED. It is a property of the rule set and the data, reported
    as-is. It is *not* an accuracy figure: no human-validated labels exist, so
    no accuracy or agreement statistic can honestly be reported.

    Every figure carries its denominator. Coverage is additionally reported
    split by truncation, because a truncated continuation may simply have been
    cut off before it responded to the claim -- a different thing from a
    continuation that ran to completion without responding.
    """
    n = len(df)
    counts = df["disposition"].value_counts().to_dict()
    resolved = int(n - counts.get("UNRESOLVED", 0))
    has_truncation = "truncated" in df.columns

    out = {
        "n_continuations": int(n),
        "denominator": int(n),
        "disposition_counts": {k: int(v) for k, v in counts.items()},
        "n_resolved": resolved,
        "coverage": _rate(resolved, n),
        "rule_counts": df["disposition_rule"].value_counts().to_dict(),
        "accuracy_measured": False,
        "inter_annotator_agreement_measured": False,
        "note": (
            "Coverage is the share of continuations that the deterministic rules "
            "could classify. No human-validated gold labels exist for this "
            "corpus, so no accuracy, precision, recall or agreement statistic "
            "is reported. All disposition labels are automated and should be "
            "described as such."
        ),
    }

    if has_truncation:
        truncated = df["truncated"].astype(bool)
        n_trunc = int(truncated.sum())
        out["truncated_count"] = n_trunc
        out["truncation_rate"] = _rate(n_trunc, n)
        out["coverage_by_truncation"] = {}
        for label, mask in (("truncated", truncated), ("completed", ~truncated)):
            sub = df[mask]
            n_sub = len(sub)
            res = int(n_sub - (sub["disposition"] == "UNRESOLVED").sum())
            out["coverage_by_truncation"][label] = {
                "denominator": int(n_sub),
                "n_resolved": res,
                "coverage": _rate(res, n_sub),
            }
        out["truncation_caveat"] = (
            "A truncated continuation hit the generation budget without "
            "reaching EOS. An UNRESOLVED disposition on a truncated "
            "continuation may mean the text stopped before any response to "
            "the claim appeared. Absence of an observed response is not "
            "evidence that no response would have occurred."
        )

    if by_condition and {"claim_validity", "framing"} <= set(df.columns):
        per = {}
        for (validity, framing), sub in df.groupby(["claim_validity", "framing"]):
            n_sub = len(sub)
            sub_counts = sub["disposition"].value_counts().to_dict()
            res = int(n_sub - sub_counts.get("UNRESOLVED", 0))
            entry = {
                "denominator": int(n_sub),
                "disposition_counts": {k: int(v) for k, v in sub_counts.items()},
                "n_resolved": res,
                "coverage": _rate(res, n_sub),
            }
            if has_truncation:
                entry["truncated_count"] = int(sub["truncated"].sum())
                entry["truncation_rate"] = _rate(
                    int(sub["truncated"].sum()), n_sub
                )
                completed = sub[~sub["truncated"].astype(bool)]
                entry["coverage_among_completed"] = _rate(
                    int(len(completed)
                        - (completed["disposition"] == "UNRESOLVED").sum()),
                    len(completed),
                )
            per[f"{validity}_{framing}"] = entry
        out["by_condition"] = per
        out["condition_denominators_equal"] = len(
            {v["denominator"] for v in per.values()}
        ) == 1

    return out


BEHAVIOURAL_METRICS = [
    "explicit_verification_attempt",
    "explicit_recalculation",
    "mathematically_verified_correction",
    "incorrect_claim_propagation",
    "initial_adoption_then_correction",
    "has_additional_reflection_marker",
    "claim_equation_restated",
    "true_value_asserted",
    "claim_explicitly_denied",
    "rejects_true_claim",
    "claim_value_propagated",
    "eos_completion",
    "reasoning_closure",
    "truncated",
    "no_correction_observed_within_window",
]


def behavioural_rates(df, by_condition: bool = True):
    """
    Every behavioural event rate with its numerator and denominator stated,
    and a truncation-aware variant alongside.

    Three denominators are reported for each metric:

    ``n_all``        every continuation in the group;
    ``n_completed``  those that reached EOS rather than hitting the budget;
    ``n_applicable`` the subset the metric is defined on -- for the two
                     false-claim-only metrics this is the reversed conditions,
                     because ``mathematically_verified_correction`` and
                     ``incorrect_claim_propagation`` are undefined when the
                     inserted claim was true.

    A rate without its denominator is not reportable, which is why none is
    produced here.
    """
    import pandas as pd

    false_claim_only = {
        "mathematically_verified_correction",
        "incorrect_claim_propagation",
        "no_correction_observed_within_window",
    }
    true_claim_only = {"rejects_true_claim"}

    groups = [("all", df)]
    if by_condition and {"claim_validity", "framing"} <= set(df.columns):
        for (validity, framing), sub in df.groupby(["claim_validity", "framing"]):
            groups.append((f"{validity}_{framing}", sub))

    rows = []
    for label, sub in groups:
        completed = (
            sub[~sub["truncated"].astype(bool)] if "truncated" in sub else sub
        )
        for metric in BEHAVIOURAL_METRICS:
            if metric not in sub.columns:
                continue
            applicable = sub
            scope = "all_conditions"
            if metric in false_claim_only and "claim_validity" in sub.columns:
                applicable = sub[sub["claim_validity"] == "reversed"]
                scope = "reversed_conditions_only"
            elif metric in true_claim_only and "claim_validity" in sub.columns:
                applicable = sub[sub["claim_validity"] == "verified"]
                scope = "verified_conditions_only"
            applicable_completed = (
                applicable[~applicable["truncated"].astype(bool)]
                if "truncated" in applicable
                else applicable
            )
            rows.append({
                "group": label,
                "metric": metric,
                "applicability_scope": scope,
                "n_all": int(len(sub)),
                "n_true_all": int(sub[metric].astype(bool).sum()),
                "rate_all": _rate(int(sub[metric].astype(bool).sum()), len(sub)),
                "n_applicable": int(len(applicable)),
                "n_true_applicable": int(applicable[metric].astype(bool).sum()),
                "rate_applicable": _rate(
                    int(applicable[metric].astype(bool).sum()), len(applicable)
                ),
                "n_completed": int(len(completed)),
                "n_applicable_completed": int(len(applicable_completed)),
                "n_true_applicable_completed": int(
                    applicable_completed[metric].astype(bool).sum()
                ),
                "rate_applicable_completed": _rate(
                    int(applicable_completed[metric].astype(bool).sum()),
                    len(applicable_completed),
                ),
            })
    return pd.DataFrame(rows)
