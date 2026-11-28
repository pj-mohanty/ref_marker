"""
Loading and verification of the 400 frozen continuation prompts, and
construction of the H100 batch plan.

Nothing in this module builds a prompt. The prompts were frozen by Notebook 04
and are replayed verbatim; this module only loads them, proves they are
unchanged, and decides which of them travel through the model together.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .integrity import VerificationReport, token_ids_sha256, text_sha256

MARKER_TEXT = "Wait, actually, "

REQUIRED_COLUMNS = (
    "condition_id",
    "experiment_id",
    "problem_id",
    "record_id",
    "claim_validity",
    "framing",
    "claim",
    "intervention",
    "true_value",
    "false_value",
    "claim_value",
    "original_lhs",
    "full_prompt",
    "input_ids",
    "input_token_count",
    "prompt_sha256",
    "input_ids_sha256",
)


def load_continuation_prompts(paths) -> pd.DataFrame:
    """Load the 400 frozen continuation prompts."""
    df = pd.read_parquet(paths.continuation_prompts)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Frozen prompt file is missing columns: {missing}")
    return df.sort_values("condition_id").reset_index(drop=True)


def verify_prompts(df: pd.DataFrame, report: VerificationReport | None = None):
    """
    Recompute, from the stored text and token ids, every structural property
    the experiment depends on.

    This is deliberately independent of the manifest checksums: a correct file
    hash proves the bytes are unchanged, while these checks prove the content
    is what the design requires.
    """
    report = report or VerificationReport()

    report.add("400 prompt rows", len(df) == 400, f"n={len(df)}")
    report.add("condition_id unique", bool(df["condition_id"].is_unique))
    report.add("100 problems", df["experiment_id"].nunique() == 100)
    report.add(
        "complete factorial groups",
        bool((df.groupby("experiment_id").size() == 4).all()),
    )
    report.add(
        "100 conditions per cell",
        bool((df.groupby(["claim_validity", "framing"]).size() == 100).all()),
    )

    # token hashes
    bad_tokens, bad_counts, bad_text = 0, 0, 0
    for row in df.itertuples(index=False):
        ids = [int(x) for x in row.input_ids]
        if token_ids_sha256(ids) != row.input_ids_sha256:
            bad_tokens += 1
        if len(ids) != int(row.input_token_count):
            bad_counts += 1
        if text_sha256(row.full_prompt) != row.prompt_sha256:
            bad_text += 1
    report.add("input_ids_sha256 recomputed", bad_tokens == 0, f"{bad_tokens} bad")
    report.add("input_token_count consistent", bad_counts == 0, f"{bad_counts} bad")
    report.add("prompt_sha256 recomputed", bad_text == 0, f"{bad_text} bad")
    report.add("input_ids_sha256 unique", bool(df["input_ids_sha256"].is_unique))

    # marker construction: identical shared context, marker prepended to claim
    mismatched_pairs = 0
    marker_token_deltas = set()
    length_pair_deltas = set()
    for (_, _), g in df.groupby(["experiment_id", "claim_validity"]):
        if len(g) != 2:
            mismatched_pairs += 1
            continue
        neutral = g[g["framing"] == "neutral"].iloc[0]
        marker = g[g["framing"] == "marker"].iloc[0]
        claim = neutral["claim"]
        tail = claim + "\n\n"
        if not neutral["full_prompt"].endswith(tail):
            mismatched_pairs += 1
            continue
        shared = neutral["full_prompt"][: -len(tail)]
        if marker["full_prompt"] != shared + MARKER_TEXT + claim + "\n\n":
            mismatched_pairs += 1
        marker_token_deltas.add(
            int(marker["input_token_count"]) - int(neutral["input_token_count"])
        )
    report.add(
        "200 framing pairs textually matched",
        mismatched_pairs == 0,
        f"{mismatched_pairs} mismatched",
    )
    report.add(
        "marker adds exactly 4 tokens",
        marker_token_deltas == {4},
        f"deltas={sorted(marker_token_deltas)}",
    )

    for (_, _), g in df.groupby(["experiment_id", "framing"]):
        if len(g) == 2:
            v = int(g[g["claim_validity"] == "verified"]["input_token_count"].iloc[0])
            r = int(g[g["claim_validity"] == "reversed"]["input_token_count"].iloc[0])
            length_pair_deltas.add(v - r)
    report.add(
        "true/false pairs token-length matched",
        length_pair_deltas == {0},
        f"deltas={sorted(length_pair_deltas)}",
    )

    # shared-context tokenization boundary
    boundary_problems = 0
    for _, g in df.groupby("experiment_id"):
        seqs = [[int(x) for x in r] for r in g["input_ids"]]
        shortest = min(len(s) for s in seqs)
        lcp = 0
        while lcp < shortest and len({s[lcp] for s in seqs}) == 1:
            lcp += 1
        if "prefix_token_count" in g.columns:
            if lcp < int(g["prefix_token_count"].iloc[0]):
                boundary_problems += 1
    report.add(
        "zero shared-context boundary differences",
        boundary_problems == 0,
        f"{boundary_problems} problems",
    )

    # claim validity assignment
    v = df[df["claim_validity"] == "verified"]
    r = df[df["claim_validity"] == "reversed"]
    report.add(
        "verified claim_value == true_value",
        bool((v["claim_value"] == v["true_value"]).all()),
    )
    report.add(
        "reversed claim_value == false_value",
        bool((r["claim_value"] == r["false_value"]).all()),
    )
    report.add(
        "true_value != false_value", bool((df["true_value"] != df["false_value"]).all())
    )

    return report


# ----------------------------------------------------------------------
# batch planning
# ----------------------------------------------------------------------


def build_generation_plan(df: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    """
    Build a deterministic continuation batch plan for an arbitrary batch size.

    Invariants, all of them load-bearing:

    * ``batch_size`` must be a multiple of 4, and every batch holds whole
      four-condition factorial groups. All four conditions of a problem are
      therefore generated in the same forward pass, under the same padding and
      the same kernel reduction order. Within-problem contrasts -- which are
      the statistical unit -- stay matched no matter what batch size is chosen.
    * Problems are ordered by their longest prompt, so each batch is padded to
      roughly the length of its own members rather than to the global maximum.
      Batches are then filled in that order, and within a batch the problems
      are placed in ``experiment_id`` order. At batch size 8 this reproduces
      Notebook 04's frozen plan exactly, which is what makes the batches the
      T4 already completed directly comparable.
    * Within a problem the four conditions keep a fixed, sorted order.
    * The final batch may be short if 100 problems do not divide evenly into
      the batch size. It still holds whole factorial groups.

    The ordering is a pure function of the frozen prompts and the batch size,
    so the plan is reproducible without a random seed.
    """
    if batch_size % 4 != 0:
        raise ValueError(
            f"batch_size must be a multiple of 4 to keep factorial groups "
            f"intact, got {batch_size}"
        )
    groups_per_batch = batch_size // 4

    per_problem = (
        df.groupby("experiment_id")["input_token_count"].max().sort_values(
            kind="mergesort"
        )
    )
    ordered_problems = list(per_problem.index)

    rows = []
    for batch_index in range(0, len(ordered_problems), groups_per_batch):
        batch_id = batch_index // groups_per_batch + 1
        members = sorted(ordered_problems[batch_index : batch_index + groups_per_batch])
        for slot, experiment_id in enumerate(members):
            group = df[df["experiment_id"] == experiment_id].sort_values("condition_id")
            if len(group) != 4:
                raise ValueError(f"Problem {experiment_id} does not have 4 conditions")
            for position, row in enumerate(group.to_dict("records")):
                rows.append(
                    {
                        "batch_id": batch_id,
                        "position_in_batch": slot * 4 + position,
                        "condition_id": row["condition_id"],
                        "experiment_id": row["experiment_id"],
                        "problem_id": row["problem_id"],
                        "claim_validity": row["claim_validity"],
                        "framing": row["framing"],
                        "input_token_count": int(row["input_token_count"]),
                        "input_ids_sha256": row["input_ids_sha256"],
                    }
                )

    plan = pd.DataFrame(rows).sort_values(
        ["batch_id", "position_in_batch"]
    ).reset_index(drop=True)
    validate_generation_plan(plan, df, batch_size)
    return plan


def validate_generation_plan(
    plan: pd.DataFrame, df: pd.DataFrame, batch_size: int
) -> None:
    """Fail loudly if a plan would duplicate, drop or split a condition."""
    if len(plan) != len(df):
        raise AssertionError(f"Plan covers {len(plan)} of {len(df)} conditions")
    if set(plan["condition_id"]) != set(df["condition_id"]):
        raise AssertionError("Plan condition set differs from the frozen prompts")
    if not plan["condition_id"].is_unique:
        raise AssertionError("Plan contains duplicate conditions")

    hashes = dict(zip(df["condition_id"], df["input_ids_sha256"]))
    for row in plan.itertuples(index=False):
        if hashes[row.condition_id] != row.input_ids_sha256:
            raise AssertionError(
                f"Plan token hash disagrees with frozen prompt for {row.condition_id}"
            )

    for batch_id, group in plan.groupby("batch_id"):
        if len(group) > batch_size:
            raise AssertionError(f"Batch {batch_id} exceeds batch size")
        if len(group) % 4 != 0:
            raise AssertionError(f"Batch {batch_id} splits a factorial group")
        for experiment_id, quartet in group.groupby("experiment_id"):
            if len(quartet) != 4:
                raise AssertionError(
                    f"Batch {batch_id} holds a partial group for {experiment_id}"
                )
            cells = set(zip(quartet["claim_validity"], quartet["framing"]))
            if cells != {
                ("verified", "neutral"),
                ("verified", "marker"),
                ("reversed", "neutral"),
                ("reversed", "marker"),
            }:
                raise AssertionError(
                    f"Batch {batch_id} group {experiment_id} is not a full 2x2"
                )
        if not group["position_in_batch"].is_unique:
            raise AssertionError(f"Batch {batch_id} has duplicate positions")


def plan_summary(plan: pd.DataFrame, max_new_tokens: int) -> pd.DataFrame:
    """Per-batch padded length and worst-case sequence length."""
    g = plan.groupby("batch_id")["input_token_count"]
    out = pd.DataFrame(
        {
            "batch_id": g.max().index,
            "n_conditions": plan.groupby("batch_id").size().values,
            "padded_input_length": g.max().values,
            "min_input_length": g.min().values,
            "padding_waste_tokens": (
                g.max() * plan.groupby("batch_id").size() - g.sum()
            ).values,
        }
    )
    out["worst_case_sequence_length"] = out["padded_input_length"] + max_new_tokens
    return out
