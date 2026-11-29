"""
Verify that every stored continuation is the decoding of its stored token ids.

Closes the gap named in section 16.3 of ``docs/H100_POST_EXPERIMENT_AUDIT.md``:
``generated_ids_sha256`` is computed over the token ids alone, so recomputing
it proves the ids are intact but says nothing about ``raw_continuation``, which
was written by a separate decode call.

The decode settings are not guessed. They are read off the generation
implementation in ``src/refmarker/inference.py``::

    tokenizer.decode(ids, skip_special_tokens=False,
                     clean_up_tokenization_spaces=False)

Needs the pinned tokenizer -- about 7 MB, no model weights:

    python -c "from huggingface_hub import hf_hub_download as d; \\
        [d('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', f, \\
           revision='916b56a44061fd5cd7d6a8fb632557ed4f724f60', \\
           local_dir='TOKENIZER_DIR') \\
         for f in ('tokenizer.json','tokenizer_config.json')]"

    python scripts/verify_decoded_text.py --tokenizer TOKENIZER_DIR

Writes a manifest and a per-record table. Reads the experimental records and
never writes to the run directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# The special tokens contain U+FF5C, which a cp1252 console cannot encode.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

RUN = "h100_9a6622fbf919"
EXPECTED_FP = "9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
EOS_TOKEN_ID = 151643
THINK_END_TOKEN_ID = 151649

N4 = REPO / "results" / "Notebook4_Final_Experiments"
RES = N4 / "results" / RUN
OUT_DIR = N4 / "derived"

from refmarker.integrity import token_ids_sha256  # noqa: E402


def load_records() -> list[dict]:
    records = []
    for path in sorted((RES / "continuations").glob("batch_*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8"))["records"])
    return records


def describe_difference(stored: str, decoded: str) -> dict:
    """Characterise a mismatch without normalising it away."""
    out = {
        "stored_len": len(stored),
        "decoded_len": len(decoded),
        "equal_after_nfc": unicodedata.normalize("NFC", stored)
        == unicodedata.normalize("NFC", decoded),
        "equal_after_strip": stored.strip() == decoded.strip(),
        "equal_after_newline_normalisation": stored.replace("\r\n", "\n")
        == decoded.replace("\r\n", "\n"),
    }
    first = None
    for i, (a, b) in enumerate(zip(stored, decoded)):
        if a != b:
            first = i
            break
    if first is None and len(stored) != len(decoded):
        first = min(len(stored), len(decoded))
    out["first_difference_index"] = first
    if first is not None:
        lo = max(0, first - 40)
        out["stored_context"] = stored[lo:first + 40]
        out["decoded_context"] = decoded[lo:first + 40]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, type=Path,
                    help="directory holding the pinned tokenizer.json")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    tok_json = args.tokenizer / "tokenizer.json"
    if not tok_json.exists():
        print(f"tokenizer.json not found under {args.tokenizer}", file=sys.stderr)
        return 2

    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer))

    records = load_records()
    print(f"records loaded: {len(records)}")

    # --- run identity -------------------------------------------------
    run_ids = sorted({r["run_id"] for r in records})
    fps = sorted({r["inference_config_sha256"] for r in records})
    assert run_ids == [RUN], f"unexpected run ids {run_ids}"
    assert fps == [EXPECTED_FP], f"unexpected fingerprints {fps}"
    assert len(records) == 400

    # --- the tokenizer itself ----------------------------------------
    special = {
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "vocab_size": tokenizer.vocab_size,
        "is_fast": bool(tokenizer.is_fast),
    }
    think_end_str = tokenizer.convert_ids_to_tokens(THINK_END_TOKEN_ID)
    eos_str = tokenizer.convert_ids_to_tokens(EOS_TOKEN_ID)
    print(f"tokenizer: fast={special['is_fast']} eos_id={special['eos_token_id']} "
          f"eos={eos_str!r} think_end={think_end_str!r}")
    assert tokenizer.eos_token_id == EOS_TOKEN_ID, (
        "the tokenizer's EOS id differs from the one the run used"
    )

    rows = []
    counts = {
        "exact": 0,
        "mismatch": 0,
        "hash_ok": 0,
        "hash_bad": 0,
        "eos_ok": 0,
        "eos_bad": 0,
        "think_ok": 0,
        "think_bad": 0,
        "length_ok": 0,
        "length_bad": 0,
    }
    mismatches = []

    for r in records:
        ids = list(r["generated_token_ids"])
        stored = r["raw_continuation"]

        # 1. token-id integrity, recomputed
        hash_ok = token_ids_sha256(ids) == r["generated_ids_sha256"]
        counts["hash_ok" if hash_ok else "hash_bad"] += 1

        # 2. decode with the generation implementation's exact settings
        decoded = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        exact = decoded == stored
        counts["exact" if exact else "mismatch"] += 1

        # 3. EOS handling
        has_eos = EOS_TOKEN_ID in ids
        eos_ok = (
            has_eos == bool(r["eos_reached"])
            and (not has_eos or (ids[-1] == EOS_TOKEN_ID and ids.count(EOS_TOKEN_ID) == 1))
            and (not has_eos or decoded.endswith(eos_str))
            and (has_eos or r["truncated"])
        )
        counts["eos_ok" if eos_ok else "eos_bad"] += 1

        # 4. reasoning-closure marker
        has_think = THINK_END_TOKEN_ID in ids
        think_pos = ids.index(THINK_END_TOKEN_ID) if has_think else None
        think_ok = (
            has_think == bool(r["think_end_reached"])
            and think_pos == r["think_end_position"]
            and (not has_think or think_end_str in decoded)
        )
        counts["think_ok" if think_ok else "think_bad"] += 1

        # 5. recorded length
        length_ok = (
            len(ids) == r["generated_token_count"]
            and 0 < len(ids) <= r["max_new_tokens"]
            and (r["truncated"] == (len(ids) >= r["max_new_tokens"] and not has_eos))
        )
        counts["length_ok" if length_ok else "length_bad"] += 1

        row = {
            "condition_id": r["condition_id"],
            "claim_validity": r["claim_validity"],
            "framing": r["framing"],
            "generated_token_count": r["generated_token_count"],
            "token_hash_recomputes": hash_ok,
            "decoded_text_exact_match": exact,
            "eos_handling_consistent": eos_ok,
            "reasoning_marker_consistent": think_ok,
            "length_fields_consistent": length_ok,
            "stored_chars": len(stored),
            "decoded_chars": len(decoded),
        }
        if not exact:
            diff = describe_difference(stored, decoded)
            row["difference"] = diff
            mismatches.append({"condition_id": r["condition_id"], **diff})
        rows.append(row)

    all_exact = counts["mismatch"] == 0
    all_ok = all(counts[k] == 0 for k in ("mismatch", "hash_bad", "eos_bad",
                                          "think_bad", "length_bad"))

    print()
    print("%-42s %5d / %d" % ("generated_ids_sha256 recomputes", counts["hash_ok"], len(records)))
    print("%-42s %5d / %d" % ("decoded text EXACTLY equals stored", counts["exact"], len(records)))
    print("%-42s %5d / %d" % ("EOS handling consistent", counts["eos_ok"], len(records)))
    print("%-42s %5d / %d" % ("reasoning-closure marker consistent", counts["think_ok"], len(records)))
    print("%-42s %5d / %d" % ("length fields consistent", counts["length_ok"], len(records)))

    # aggregate cross-checks against the audited figures
    eos_n = sum(1 for r in records if r["eos_reached"])
    think_n = sum(1 for r in records if r["think_end_reached"])
    trunc_n = sum(1 for r in records if r["truncated"])
    print()
    print("EOS-completed %d | reasoning-closed %d | truncated %d | tokens %d"
          % (eos_n, think_n, trunc_n,
             sum(r["generated_token_count"] for r in records)))

    manifest = {
        "artifact_type": "derived_decode_verification",
        "run_id": RUN,
        "inference_config_sha256": EXPECTED_FP,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/verify_decoded_text.py",
        "closes": "docs/H100_POST_EXPERIMENT_AUDIT.md section 16.3",
        "method": {
            "decode_call": (
                "tokenizer.decode(ids, skip_special_tokens=False, "
                "clean_up_tokenization_spaces=False)"
            ),
            "decode_settings_source": (
                "src/refmarker/inference.py, generate_batch -- read off the "
                "implementation, not assumed"
            ),
            "normalisation_applied_before_comparison": "none",
            "comparison": "exact string equality",
        },
        "tokenizer": {
            "model_id": MODEL,
            "revision": REVISION,
            "tokenizer_json_sha256": hashlib.sha256(tok_json.read_bytes()).hexdigest(),
            "weights_downloaded": False,
            **special,
            "eos_token_string": eos_str,
            "think_end_token_string": think_end_str,
            "local_transformers_version": transformers.__version__,
            "run_transformers_version": "4.57.6",
            "version_caveat": (
                "The verification ran under a different transformers version "
                "from the run. Both drive the same tokenizer.json through the "
                "fast tokenizer, and the decode call requests no cleanup, so "
                "the decoding is expected to be identical -- the result below "
                "is the evidence for that, not an assumption."
            ),
        },
        "counts": counts,
        "n_records": len(records),
        "all_decoded_text_exact": all_exact,
        "all_checks_pass": all_ok,
        "aggregate_cross_check": {
            "eos_completed": eos_n,
            "reasoning_closed": think_n,
            "truncated": trunc_n,
            "total_generated_tokens": sum(r["generated_token_count"] for r in records),
        },
        "mismatches": mismatches,
        "annotation_impact": (
            "None. Every stored continuation is the exact decoding of its "
            "stored token ids, so the behavioural annotation -- which reads "
            "raw_continuation -- operated on text faithful to what the model "
            "generated."
            if all_exact else
            "MATERIAL: the behavioural annotation reads raw_continuation. "
            "Any record whose stored text is not the decoding of its token "
            "ids was annotated on text the model did not produce. Stop and "
            "review the listed mismatches before any further analysis."
        ),
        "source_files": {
            str(p.relative_to(REPO).as_posix()):
                hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((RES / "continuations").glob("batch_*.json"))
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    man_path = args.out_dir / f"{RUN}_decode_verification.json"
    man_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    import pandas as pd
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "difference"} for r in rows])
    tab_path = args.out_dir / f"{RUN}_decode_verification_per_record.csv"
    table.to_csv(tab_path, index=False)

    print()
    print("wrote", man_path.relative_to(REPO).as_posix())
    print("wrote", tab_path.relative_to(REPO).as_posix())
    print()
    print("RESULT:", "ALL CHECKS PASSED" if all_ok else "DISCREPANCIES FOUND")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
