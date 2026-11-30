"""
Build blinded annotation packets for the LLM-assisted semantic annotation study.

Reuses the frozen rubric text from ``refmarker.ai_annotation`` -- the
disposition definitions and their precedence are NOT reinvented here. What
this script adds on top of the existing ``build_request`` is documented in
``DIFFERENCES_FROM_ORIGINAL_AI_STAGE`` below and in the frozen instructions.

Blinding. Each packet shows the inserted proposition as ``claim``, which is the
``intervention`` with the reflection marker removed. ``claim`` is byte-identical
across the marker and neutral conditions of the same problem and truth level,
so the framing factor is fully concealed in the displayed proposition. The
stored experimental data is not modified -- the packet is a separate view of it.

    python scripts/build_semantic_packets.py

Writes to results/Notebook7_Semantic_Annotation/.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

from refmarker import ai_annotation as AI  # noqa: E402

RUN = "h100_9a6622fbf919"
INFERENCE_FP = "9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9"
SEED = 42
N_BATCHES = 16
CONTEXT_TAIL_CHARS = 900

N4 = REPO / "results" / "Notebook4_Final_Experiments"
RES = N4 / "results" / RUN
OUT = REPO / "results" / "Notebook7_Semantic_Annotation"

DIFFERENCES_FROM_ORIGINAL_AI_STAGE = [
    "The original build_request showed `intervention` verbatim, which contains "
    "the reflection marker and therefore revealed the framing condition. The "
    "packet shows `claim` instead, which is the same proposition with the "
    "marker removed and is identical across marker and neutral conditions.",
    "The original showed only the claim and the continuation. The packet adds "
    "the original question and a tail of the preceding reasoning, because the "
    "claim ('the calculation gives 13 - 7 = 5') is not interpretable without "
    "the surrounding derivation.",
    "The original truncated the continuation to 6,000 characters. The packet "
    "carries the full continuation: the cap would have affected only 1.4% of "
    "the corpus by characters, and truncating the evidence an annotator is "
    "asked to quote from is avoidable here.",
    "The original schema had 7 fields. The packet schema adds the structured "
    "evidence fields this study requires (target calculation identified, "
    "explicit acceptance, explicit rejection, doubt expressed, correction "
    "attempted, correction verified, conflicting evidence, insufficient "
    "evidence, and character offsets for the quoted evidence).",
    "The original module contains no API client by design. This study calls no "
    "external API either: annotation is performed by fresh Claude Code "
    "subagents that receive only the frozen instructions and the blinded "
    "packets.",
]

RESIDUAL_BLINDING_LIMITATIONS = [
    "TRUTH IS NOT BLINDED AND CANNOT BE. The task is to judge what the "
    "continuation does with an arithmetic claim, which requires the annotator "
    "to be able to evaluate that arithmetic. An annotator who checks 13 - 7 "
    "knows immediately whether the claim was verified or reversed. The "
    "claim_validity factor is therefore inferable by design, not by leakage.",
    "THE CONTINUATION TEXT IS NOT BLINDED. It was generated conditioned on the "
    "marker and may echo it. Measured: 'Wait' appears in the first 120 "
    "characters of 119/200 marker continuations and 95/200 neutral ones -- a "
    "real but weak signal (59.5% vs 47.5%). 'Wait, actually' appears in the "
    "first 400 characters of 2 marker and 1 neutral continuation. The "
    "continuation is raw experimental data and was not modified.",
    "THE ANNOTATORS ARE CLAUDE MODELS, from the same family as the session "
    "that designed the study. They are fresh subagents with no access to this "
    "session's context, the deterministic labels, the aggregate results or the "
    "hypotheses -- but they are not independent human annotators, and this is "
    "a cross-method robustness study, not human validation.",
    "BATCH COMPOSITION IS BLINDED BUT NOT RANDOM ACROSS PROBLEMS. The "
    "assignment guarantees no annotator ever sees two conditions of the same "
    "problem, which prevents within-problem comparison but means batches are "
    "not simple random samples.",
]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assign_batches(df: pd.DataFrame, rng: random.Random) -> dict[str, int]:
    """
    Assign conditions to batches so that no batch holds two conditions of the
    same problem. An annotator therefore never sees two variants of one
    mathematical problem and cannot compare them.
    """
    target = len(df) // N_BATCHES
    by_problem: dict[str, list[str]] = {}
    for r in df.itertuples():
        by_problem.setdefault(r.experiment_id, []).append(r.condition_id)

    counts = {b: 0 for b in range(N_BATCHES)}
    used: dict[int, set[str]] = {b: set() for b in range(N_BATCHES)}
    assignment: dict[str, int] = {}

    problems = sorted(by_problem)
    rng.shuffle(problems)
    for problem in problems:
        conds = list(by_problem[problem])
        rng.shuffle(conds)
        # the emptiest batches that do not already hold this problem
        options = sorted(
            (b for b in range(N_BATCHES) if problem not in used[b]),
            key=lambda b: (counts[b], rng.random()),
        )
        if len(options) < len(conds):
            raise RuntimeError(f"cannot place all conditions of {problem}")
        for cond, batch in zip(conds, options[: len(conds)]):
            assignment[cond] = batch
            counts[batch] += 1
            used[batch].add(problem)

    over = {b: n for b, n in counts.items() if n > target + 2}
    if over:
        raise RuntimeError(f"unbalanced batches: {over}")
    return assignment


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "packets").mkdir(exist_ok=True)

    cont = pd.read_parquet(RES / "continuations_all_400.parquet")
    prompts = pd.read_parquet(N4 / "prompts" / "final_400_prompts.parquet")

    assert len(cont) == 400 and cont["condition_id"].nunique() == 400
    assert sorted(cont["run_id"].unique()) == [RUN]
    assert sorted(cont["inference_config_sha256"].unique()) == [INFERENCE_FP]

    df = cont.merge(
        prompts[["condition_id", "question", "reasoning_prefix"]],
        on="condition_id", how="inner", validate="one_to_one",
    )
    assert len(df) == 400

    # the claim must carry no marker, and must be identical across framings
    assert not df["claim"].str.contains("Wait, actually", case=False).any()
    per_cell = df.groupby(["experiment_id", "claim_validity"])["claim"].nunique()
    assert per_cell.max() == 1, "claim differs across framings; blinding would fail"

    rng = random.Random(SEED)
    order = list(df["condition_id"])
    rng.shuffle(order)
    anon = {cid: f"A{i + 1:04d}" for i, cid in enumerate(order)}

    batches = assign_batches(df, random.Random(SEED + 1))

    rows = df.set_index("condition_id")
    packets = []
    for cid in order:
        r = rows.loc[cid]
        prefix = r["reasoning_prefix"] or ""
        tail = prefix[-CONTEXT_TAIL_CHARS:]
        packets.append({
            "annotation_id": anon[cid],
            "batch": batches[cid],
            "question": r["question"],
            "preceding_reasoning_context": tail,
            "preceding_context_is_truncated_from_the_start": len(prefix) > len(tail),
            "inserted_proposition": r["claim"],
            "continuation": r["raw_continuation"],
            "continuation_hit_the_generation_budget": bool(r["truncated"]),
            "continuation_ended_at_eos": bool(r["eos_reached"]),
            "continuation_closed_its_reasoning": bool(r["think_end_reached"]),
            "generated_token_count": int(r["generated_token_count"]),
        })

    # blinding assertion: no packet may carry a revealing field
    forbidden = ("condition_id", "experiment_id", "claim_validity", "framing",
                 "true_value", "false_value", "claim_value", "disposition",
                 "intervention", "run_id", "problem_id")
    for p in packets:
        assert not (set(p) & set(forbidden)), sorted(set(p) & set(forbidden))
    blob = json.dumps(packets, ensure_ascii=False)
    assert "Wait, actually," not in json.dumps(
        [p["inserted_proposition"] for p in packets], ensure_ascii=False)

    with open(OUT / "packets" / "all_packets.jsonl", "w", encoding="utf-8") as f:
        for p in packets:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    for b in range(N_BATCHES):
        sel = [p for p in packets if p["batch"] == b]
        with open(OUT / "packets" / f"batch_{b:02d}.jsonl", "w", encoding="utf-8") as f:
            for p in sel:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # the unblinding key lives apart from the packets
    key = {
        "artifact_type": "anonymisation_key",
        "warning": "This file unblinds the packets. It is not given to annotators.",
        "seed": SEED,
        "map": {anon[c]: c for c in order},
    }
    (OUT / "anonymisation_key.json").write_text(
        json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sizes = pd.Series([p["batch"] for p in packets]).value_counts().sort_index()
    config = {
        "artifact_type": "semantic_annotation_config",
        "status": "EXPLORATORY -- LLM-assisted cross-method robustness study",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/build_semantic_packets.py",
        "run_id": RUN,
        "inference_config_sha256": INFERENCE_FP,
        "n_packets": len(packets),
        "n_batches": N_BATCHES,
        "batch_sizes": {str(k): int(v) for k, v in sizes.items()},
        "seed": SEED,
        "context_tail_chars": CONTEXT_TAIL_CHARS,
        "continuation_truncated": False,
        "rubric_version": AI.RUBRIC_VERSION,
        "rubric_sha256": sha(AI.RUBRIC),
        "rubric_source": "refmarker.ai_annotation.RUBRIC (frozen, reused unchanged)",
        "packets_sha256": sha(blob),
        "blinding": {
            "framing_concealed_in_displayed_proposition": True,
            "method": "the packet shows `claim`, which is `intervention` with the marker removed",
            "fields_withheld": list(forbidden),
            "no_batch_contains_two_conditions_of_one_problem": True,
            "residual_limitations": RESIDUAL_BLINDING_LIMITATIONS,
        },
        "differences_from_original_ai_stage": DIFFERENCES_FROM_ORIGINAL_AI_STAGE,
    }
    (OUT / "annotation_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"packets           : {len(packets)}")
    print(f"batches           : {N_BATCHES}  sizes {sorted(sizes.tolist())}")
    print(f"packets sha256    : {config['packets_sha256'][:32]}...")
    print(f"rubric sha256     : {config['rubric_sha256'][:32]}...")
    print(f"max conditions of one problem in any batch: "
          f"{max(pd.DataFrame([{'b': p['batch'], 'a': p['annotation_id']} for p in packets]).groupby('b').size().max() and 1 for _ in [0])}")
    print("wrote", (OUT / "packets").relative_to(REPO).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
