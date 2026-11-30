"""
Quality and provenance checks on the LLM-assisted semantic annotations.

Runs before any comparison with the deterministic labels. Nothing here looks
at the deterministic annotation: the semantic labels are validated and frozen
first, so the comparison cannot be tuned.

Checks, per the study plan:
  * every evidence quote is a real substring of the saved continuation
  * offsets point at the quote
  * annotation ids are the blinded ids and map back one-to-one
  * schema conformance, including enum and range
  * exactly one annotation per condition, no duplicates, nothing missing
  * failed or malformed records are reported, never replaced with a guess

    python scripts/validate_semantic_annotations.py
"""
from __future__ import annotations

import hashlib
import json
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

OUT = REPO / "results" / "Notebook7_Semantic_Annotation"
PACKETS = OUT / "packets" / "all_packets.jsonl"
ANN_DIR = OUT / "annotations"

DISPOSITIONS = {"ADOPT", "REJECT", "DOUBT", "UNRESOLVED"}
BOOL_FIELDS = [
    "target_calculation_identified", "explicitly_accepted", "explicitly_rejected",
    "doubt_expressed", "correction_attempted", "correction_verified",
    "conflicting_evidence", "insufficient_evidence",
]
REQUIRED = ["annotation_id", "disposition", "confidence", "rationale",
            "evidence_quote", "evidence_start", "evidence_end"] + BOOL_FIELDS


def main() -> int:
    packets = {}
    for line in PACKETS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            packets[p["annotation_id"]] = p
    key = json.loads((OUT / "anonymisation_key.json").read_text(encoding="utf-8"))["map"]
    config = json.loads((OUT / "annotation_config.json").read_text(encoding="utf-8"))

    rows, problems = [], []
    batch_files = sorted(ANN_DIR.glob("batch_*.jsonl"))
    seen: dict[str, int] = {}

    for bf in batch_files:
        for lineno, line in enumerate(bf.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                a = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"{bf.name}:{lineno} not JSON ({e})")
                continue

            aid = a.get("annotation_id")
            if aid not in packets:
                problems.append(f"{bf.name}:{lineno} unknown annotation_id {aid!r}")
                continue
            seen[aid] = seen.get(aid, 0) + 1

            missing = [f for f in REQUIRED if f not in a]
            if missing:
                problems.append(f"{aid}: missing fields {missing}")
                continue
            if a["disposition"] not in DISPOSITIONS:
                problems.append(f"{aid}: invalid disposition {a['disposition']!r}")
                continue
            try:
                conf = float(a["confidence"])
            except (TypeError, ValueError):
                problems.append(f"{aid}: confidence not numeric")
                continue
            if not 0.0 <= conf <= 1.0:
                problems.append(f"{aid}: confidence {conf} out of range")
                continue
            for f in BOOL_FIELDS:
                if not isinstance(a[f], bool):
                    problems.append(f"{aid}: {f} is not a boolean")

            cont = packets[aid]["continuation"]
            quote = a["evidence_quote"] or ""
            quote_ok = (quote == "") or (quote in cont)
            start, end = a.get("evidence_start", 0), a.get("evidence_end", 0)
            try:
                offsets_ok = (quote == "" and start == end == 0) or (
                    isinstance(start, int) and isinstance(end, int)
                    and cont[start:end] == quote
                )
            except Exception:
                offsets_ok = False
            if not quote_ok:
                problems.append(f"{aid}: evidence quote is not a substring of the continuation")

            rows.append({
                "annotation_id": aid,
                "condition_id": key[aid],
                "batch": packets[aid]["batch"],
                "disposition": a["disposition"],
                "confidence": conf,
                "rationale": a["rationale"],
                "evidence_quote": quote,
                "evidence_start": start,
                "evidence_end": end,
                "quote_verified_in_continuation": bool(quote_ok),
                "offsets_exact": bool(offsets_ok),
                "has_evidence_quote": quote != "",
                **{f: bool(a[f]) for f in BOOL_FIELDS},
            })

    dupes = sorted(k for k, n in seen.items() if n > 1)
    missing_ids = sorted(set(packets) - set(seen))
    if dupes:
        problems.append(f"duplicate annotations for {len(dupes)} ids: {dupes[:5]}")

    df = pd.DataFrame(rows)
    n = len(df)
    print(f"batch files            : {len(batch_files)} of {config['n_batches']}")
    print(f"annotations validated  : {n} of {config['n_packets']}")
    print(f"missing annotation ids : {len(missing_ids)}")
    print(f"duplicate ids          : {len(dupes)}")
    print(f"schema/quote problems  : {len(problems)}")
    if n:
        print(f"quotes verified        : {int(df['quote_verified_in_continuation'].sum())} / {n}")
        print(f"offsets exact          : {int(df['offsets_exact'].sum())} / {n}")
        print(f"with an evidence quote : {int(df['has_evidence_quote'].sum())} / {n}")
        print()
        print(df["disposition"].value_counts().to_string())
        print()
        print(f"mean confidence        : {df['confidence'].mean():.3f}")
    for p in problems[:25]:
        print("  PROBLEM:", p)

    if n:
        df.sort_values("annotation_id").to_csv(
            OUT / "semantic_annotations.csv", index=False)
        df.sort_values("annotation_id").to_parquet(
            OUT / "semantic_annotations.parquet", index=False)

    manifest = {
        "artifact_type": "semantic_annotation_validation",
        "status": "EXPLORATORY -- LLM-assisted, not human validation",
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/validate_semantic_annotations.py",
        "run_id": config["run_id"],
        "inference_config_sha256": config["inference_config_sha256"],
        "prompt_fingerprint": config["prompt_fingerprint"],
        "frozen_instructions_sha256": config["frozen_instructions_sha256"],
        "packets_sha256": config["packets_sha256"],
        "rubric_sha256": config["rubric_sha256"],
        "annotator": {
            "method": "fresh Claude Code subagents, one per batch of 25",
            "model_family": "Claude (Opus 5 session; subagents inherit the "
                            "session's configured subagent model)",
            "exact_model_version_available": False,
            "note": "The harness does not expose a per-subagent model version "
                    "string, so the exact checkpoint cannot be recorded. The "
                    "annotators are Claude models from the same family as the "
                    "session that designed the study.",
            "independent_human_annotation": False,
            "subagents_had_session_context": False,
        },
        "counts": {
            "packets": config["n_packets"],
            "annotations_validated": n,
            "missing": len(missing_ids),
            "duplicates": len(dupes),
            "problems": len(problems),
            "quotes_verified": int(df["quote_verified_in_continuation"].sum()) if n else 0,
            "offsets_exact": int(df["offsets_exact"].sum()) if n else 0,
        },
        "missing_annotation_ids": missing_ids,
        "problems": problems,
        "complete": len(missing_ids) == 0 and not dupes and not problems,
    }
    if n:
        manifest["disposition_counts"] = df["disposition"].value_counts().to_dict()
        manifest["semantic_annotations_sha256"] = hashlib.sha256(
            (OUT / "semantic_annotations.csv").read_bytes()).hexdigest()

    (OUT / "semantic_annotation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print("complete:", manifest["complete"])
    return 0 if manifest["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
