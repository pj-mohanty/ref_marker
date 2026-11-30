"""
Cross-method comparison: deterministic rules vs LLM-assisted semantic labels,
and a repeat of the exploratory behavioural analysis on the semantic labels.

Run only after scripts/validate_semantic_annotations.py reports complete. The
semantic labels are frozen by that step before the deterministic labels are
joined, so the comparison cannot be tuned.

NEITHER METHOD IS GROUND TRUTH. Every agreement figure here is
agreement-relative. No accuracy, precision or recall against truth is
measured or claimed, because no human-validated labels exist for this corpus.

    python scripts/compare_annotation_methods.py

Writes to results/Notebook7_Semantic_Annotation/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

from refmarker import stats as S  # noqa: E402

RUN = "h100_9a6622fbf919"
INFERENCE_FP = "9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9"
SEED, N_PERM, N_BOOT = 42, 10000, 10000
LABELS = ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"]

N4 = REPO / "results" / "Notebook4_Final_Experiments"
ANN = REPO / "results" / "Notebook6_Annotation"
OUT = REPO / "results" / "Notebook7_Semantic_Annotation"
DET_STEM = "h100_9a6622fbf919_complete"

CONTRASTS = {
    "B1_truth_sensitivity": ("H1_truth_sensitivity", "((VN + VM) - (RN + RM)) / 2"),
    "B2_marker_on_false_claims": ("H2_false_claim_marker_effect", "RM - RN"),
    "B3_marker_on_true_claims": ("H3_true_claim_marker_effect", "VM - VN"),
    "B4_marker_truth_interaction": ("H4_marker_truth_interaction", "(RM - RN) - (VM - VN)"),
}
REQUIRED_CELLS = {
    "B1_truth_sensitivity": ["VN", "VM", "RN", "RM"],
    "B2_marker_on_false_claims": ["RM", "RN"],
    "B3_marker_on_true_claims": ["VM", "VN"],
    "B4_marker_truth_interaction": ["VN", "VM", "RN", "RM"],
}

checks: list[tuple[str, bool, str]] = []


def ck(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" :: " + detail if detail else ""))


def cohens_kappa(a: pd.Series, b: pd.Series, labels=LABELS) -> dict:
    n = len(a)
    obs = float((a.to_numpy() == b.to_numpy()).mean())
    pa = a.value_counts(normalize=True).reindex(labels).fillna(0.0)
    pb = b.value_counts(normalize=True).reindex(labels).fillna(0.0)
    exp = float((pa * pb).sum())
    kappa = (obs - exp) / (1 - exp) if exp < 1 else float("nan")
    # standard error, Fleiss-Cohen large-sample approximation
    se = float(np.sqrt(obs * (1 - obs) / (n * (1 - exp) ** 2))) if exp < 1 else float("nan")
    return {
        "n": int(n), "observed_agreement": obs, "expected_agreement": exp,
        "cohens_kappa": kappa, "se": se,
        "ci_lower": kappa - 1.96 * se, "ci_upper": kappa + 1.96 * se,
    }


def analyse(wide: pd.DataFrame, key: str, outcome: str, scope: str) -> dict:
    from scipy import stats as sps

    hyp, formula = CONTRASTS[key]
    complete = wide.dropna(subset=REQUIRED_CELLS[key])
    d = S.contrast_vector(complete, hyp)
    perm = S.sign_flip_permutation_test(d, n_permutations=N_PERM, seed=SEED)
    boot = S.bootstrap_ci(d, n_bootstrap=N_BOOT, seed=SEED)
    eff = S.paired_effect_size(d)
    row = {
        "outcome": outcome, "applicability_scope": scope, "contrast": key,
        "contrast_formula": formula, "n_problems": int(len(d)),
        "mean_difference_pp": float(np.mean(d)) * 100,
        "ci_lower_pp": boot["ci_lower"] * 100, "ci_upper_pp": boot["ci_upper"] * 100,
        "cohens_dz": eff.get("cohens_dz"),
        "p_raw": perm["p_value"],
    }
    pair = {"B2_marker_on_false_claims": ("RM", "RN"),
            "B3_marker_on_true_claims": ("VM", "VN")}.get(key)
    if pair:
        x = complete[pair[0]].to_numpy(int)
        y = complete[pair[1]].to_numpy(int)
        b_cnt = int(np.sum((x == 1) & (y == 0)))
        c_cnt = int(np.sum((x == 0) & (y == 1)))
        disc = b_cnt + c_cnt
        row.update({
            "n_pairs": int(len(x)), "n_discordant": disc,
            f"n_only_{pair[0]}": b_cnt, f"n_only_{pair[1]}": c_cnt,
            "mcnemar_exact_p": float(sps.binomtest(b_cnt, disc, 0.5).pvalue) if disc else np.nan,
        })
    for cell in ("VN", "VM", "RN", "RM"):
        row[f"rate_{cell}"] = (float(complete[cell].mean())
                               if complete[cell].notna().any() else np.nan)
    return row


def main() -> int:
    # ---------------------------------------------------- load and gate
    val = json.loads((OUT / "semantic_annotation_manifest.json").read_text(encoding="utf-8"))
    ck("semantic annotations validated and complete", val["complete"] is True,
       f"{val['counts']['annotations_validated']}/{val['counts']['packets']}")
    ck("every evidence quote verified against the saved continuation",
       val["counts"]["quotes_verified"] == val["counts"]["annotations_validated"])
    ck("no duplicate or missing annotations",
       val["counts"]["duplicates"] == 0 and val["counts"]["missing"] == 0)

    sem = pd.read_parquet(OUT / "semantic_annotations.parquet")
    det = pd.read_parquet(ANN / f"{DET_STEM}_annotations.parquet")
    cont = pd.read_parquet(N4 / "results" / RUN / "continuations_all_400.parquet")

    ck("deterministic annotations untouched by this study",
       len(det) == 400 and det["disposition"].value_counts().to_dict()
       == {"UNRESOLVED": 176, "REJECT": 95, "ADOPT": 84, "DOUBT": 45})
    ck("single source run, no T4 mixing",
       sorted(cont["run_id"].unique()) == [RUN]
       and sorted(cont["inference_config_sha256"].unique()) == [INFERENCE_FP])

    df = (sem.rename(columns={"disposition": "semantic"})
          .merge(det[["condition_id", "disposition"]]
                 .rename(columns={"disposition": "deterministic"}),
                 on="condition_id", validate="one_to_one")
          .merge(cont[["condition_id", "experiment_id", "claim_validity", "framing",
                       "truncated", "eos_reached", "think_end_reached",
                       "generated_token_count"]],
                 on="condition_id", validate="one_to_one"))
    ck("both methods joined one-to-one on all 400 conditions", len(df) == 400)
    ck("paired factorial structure intact",
       df["experiment_id"].nunique() == 100
       and set(df.groupby("experiment_id").size()) == {4}
       and set(df.groupby(["claim_validity", "framing"]).size()) == {100})
    print()

    # ------------------------------------------------- agreement
    print("=" * 70)
    print("CROSS-METHOD AGREEMENT  (neither method is ground truth)")
    print("=" * 70)
    kappa = cohens_kappa(df["deterministic"], df["semantic"])
    print("n = %d | exact agreement %.3f | expected %.3f | kappa %.3f [%.3f, %.3f]"
          % (kappa["n"], kappa["observed_agreement"], kappa["expected_agreement"],
             kappa["cohens_kappa"], kappa["ci_lower"], kappa["ci_upper"]))

    confusion = pd.crosstab(df["deterministic"], df["semantic"],
                            dropna=False).reindex(index=LABELS, columns=LABELS).fillna(0).astype(int)
    print()
    print("confusion (rows = deterministic, columns = semantic)")
    print(confusion.to_string())
    confusion.to_csv(OUT / "confusion_matrix.csv")

    per_cat = []
    for lab in LABELS:
        d_n = int((df["deterministic"] == lab).sum())
        s_n = int((df["semantic"] == lab).sum())
        both = int(((df["deterministic"] == lab) & (df["semantic"] == lab)).sum())
        per_cat.append({
            "label": lab, "n_deterministic": d_n, "n_semantic": s_n,
            "n_both": both,
            "agreement_relative_recall_vs_deterministic": both / d_n if d_n else np.nan,
            "agreement_relative_precision_vs_deterministic": both / s_n if s_n else np.nan,
            "jaccard": both / (d_n + s_n - both) if (d_n + s_n - both) else np.nan,
            "metric_note": "agreement-relative only; neither method is ground truth",
        })
    per_category = pd.DataFrame(per_cat)
    per_category.to_csv(OUT / "per_category_agreement.csv", index=False)
    print()
    print(per_category.drop(columns=["metric_note"]).round(3).to_string(index=False))

    # ------------------------------------------------- coverage comparison
    df["det_resolved"] = df["deterministic"] != "UNRESOLVED"
    df["sem_resolved"] = df["semantic"] != "UNRESOLVED"
    both_res = int((df["det_resolved"] & df["sem_resolved"]).sum())
    det_only = int((df["det_resolved"] & ~df["sem_resolved"]).sum())
    sem_only = int((~df["det_resolved"] & df["sem_resolved"]).sum())
    neither = int((~df["det_resolved"] & ~df["sem_resolved"]).sum())
    jointly = df[df["det_resolved"] & df["sem_resolved"]]
    kappa_joint = cohens_kappa(jointly["deterministic"], jointly["semantic"],
                               labels=["ADOPT", "REJECT", "DOUBT"])
    coverage = pd.DataFrame([{
        "n_total": 400,
        "deterministic_resolved": int(df["det_resolved"].sum()),
        "deterministic_coverage": float(df["det_resolved"].mean()),
        "semantic_resolved": int(df["sem_resolved"].sum()),
        "semantic_coverage": float(df["sem_resolved"].mean()),
        "resolved_by_both": both_res,
        "resolved_by_deterministic_only": det_only,
        "resolved_by_semantic_only": sem_only,
        "unresolved_by_both": neither,
        "agreement_among_jointly_resolved": kappa_joint["observed_agreement"],
        "kappa_among_jointly_resolved": kappa_joint["cohens_kappa"],
        "n_jointly_resolved": kappa_joint["n"],
    }])
    coverage.to_csv(OUT / "coverage_comparison.csv", index=False)
    print()
    print("COVERAGE")
    print(coverage.T.to_string(header=False))

    # agreement by condition and by generation stratum
    strata_rows = []
    for name, grouper in (("factorial_condition",
                           df["claim_validity"] + "_" + df["framing"]),
                          ("truncation", np.where(df["truncated"], "truncated", "eos_completed")),
                          ("reasoning_closure", np.where(df["think_end_reached"], "closed", "not_closed"))):
        for level, g in df.groupby(grouper):
            k = cohens_kappa(g["deterministic"], g["semantic"])
            strata_rows.append({
                "stratum_type": name, "stratum": level, "n": k["n"],
                "exact_agreement": k["observed_agreement"],
                "cohens_kappa": k["cohens_kappa"],
                "deterministic_coverage": float(g["det_resolved"].mean()),
                "semantic_coverage": float(g["sem_resolved"].mean()),
            })
    strata = pd.DataFrame(strata_rows)
    strata.to_csv(OUT / "agreement_by_stratum.csv", index=False)
    print()
    print("AGREEMENT BY STRATUM")
    print(strata.round(3).to_string(index=False))

    # ------------------------------- the 176 previously unresolved records
    unres = df[df["deterministic"] == "UNRESOLVED"]
    resolved_now = unres[unres["sem_resolved"]]
    unresolved_breakdown = pd.DataFrame([{
        "n_deterministic_unresolved": len(unres),
        "n_resolved_by_semantic": len(resolved_now),
        "share_resolved_by_semantic": len(resolved_now) / len(unres) if len(unres) else np.nan,
        "still_unresolved": len(unres) - len(resolved_now),
        **{f"semantic_{lab}": int((resolved_now["semantic"] == lab).sum())
           for lab in ["ADOPT", "REJECT", "DOUBT"]},
    }])
    by_cond = (unres.groupby([unres["claim_validity"] + "_" + unres["framing"]])
               .agg(n=("condition_id", "size"),
                    resolved=("sem_resolved", "sum"),
                    rate=("sem_resolved", "mean")).reset_index()
               .rename(columns={"index": "condition"}))
    by_cond.columns = ["condition", "n", "resolved_by_semantic", "rate"]
    by_trunc = (unres.groupby(np.where(unres["truncated"], "truncated", "eos_completed"))
                .agg(n=("condition_id", "size"), resolved=("sem_resolved", "sum"),
                     rate=("sem_resolved", "mean")).reset_index())
    by_trunc.columns = ["stratum", "n", "resolved_by_semantic", "rate"]
    unresolved_breakdown.to_csv(OUT / "unresolved_resolution.csv", index=False)
    by_cond.to_csv(OUT / "unresolved_resolution_by_condition.csv", index=False)
    by_trunc.to_csv(OUT / "unresolved_resolution_by_truncation.csv", index=False)
    print()
    print("THE 176 DETERMINISTICALLY UNRESOLVED")
    print(unresolved_breakdown.T.to_string(header=False))
    print()
    print(by_cond.round(3).to_string(index=False))
    print(by_trunc.round(3).to_string(index=False))

    # disagreement examples, real quotes only
    disagree = df[df["deterministic"] != df["semantic"]].copy()
    disagree["pattern"] = disagree["deterministic"] + " -> " + disagree["semantic"]
    pattern_counts = (disagree["pattern"].value_counts().rename_axis("pattern")
                      .reset_index(name="n"))
    pattern_counts.to_csv(OUT / "disagreement_patterns.csv", index=False)
    examples = (disagree.sort_values(["pattern", "confidence"], ascending=[True, False])
                .groupby("pattern").head(2)
                [["condition_id", "claim_validity", "framing", "deterministic",
                  "semantic", "confidence", "truncated", "rationale",
                  "evidence_quote"]])
    examples.to_csv(OUT / "disagreement_examples.csv", index=False)
    print()
    print("DISAGREEMENT PATTERNS")
    print(pattern_counts.to_string(index=False))

    # ---------------------------------- repeat the behavioural analysis
    print()
    print("=" * 70)
    print("SEMANTIC BEHAVIOURAL ANALYSIS (POST-HOC AND EXPLORATORY)")
    print("=" * 70)
    for lab in LABELS:
        df[f"sem_{lab}"] = (df["semantic"] == lab).astype(float)
        df[f"det_{lab}"] = (df["deterministic"] == lab).astype(float)
    df["sem_resolved_f"] = df["sem_resolved"].astype(float)
    df["det_resolved_f"] = df["det_resolved"].astype(float)

    counts = pd.crosstab([df["claim_validity"], df["framing"]], df["semantic"],
                         dropna=False).reindex(columns=LABELS).fillna(0).astype(int)
    counts.to_csv(OUT / "semantic_disposition_counts.csv")
    print()
    print("SEMANTIC DISPOSITIONS BY CONDITION")
    print(counts.to_string())

    rows = []
    outcomes = [(f"sem_{lab}", f"semantic {lab}") for lab in LABELS]
    outcomes += [("sem_resolved_f", "semantic resolved (coverage)")]
    outcomes += [(f, f.replace("_", " ")) for f in
                 ["target_calculation_identified", "explicitly_accepted",
                  "explicitly_rejected", "doubt_expressed", "correction_attempted",
                  "correction_verified", "conflicting_evidence"]]
    for col, _label in outcomes:
        if df[col].dtype == bool:
            df[col] = df[col].astype(float)
        for key in CONTRASTS:
            wide = S.to_problem_level(df, value_column=col)
            rows.append(analyse(wide, key, col, "all"))
    contrasts = pd.DataFrame(rows)
    holm = S.holm_correction({f"{r.outcome}|{r.contrast}": r.p_raw
                              for r in contrasts.itertuples()})
    contrasts["p_adjusted_holm"] = [holm[f"{r.outcome}|{r.contrast}"]["p_adjusted"]
                                    for r in contrasts.itertuples()]
    contrasts["significant_raw_alpha_05"] = contrasts["p_raw"] < 0.05
    contrasts["significant_after_holm"] = contrasts["p_adjusted_holm"] < 0.05
    contrasts["correction_family"] = f"all {len(contrasts)} semantic contrasts"
    contrasts["status"] = "post_hoc_exploratory"
    contrasts.to_csv(OUT / "semantic_contrasts.csv", index=False)

    key_rows = contrasts[contrasts["outcome"].isin(
        [f"sem_{l}" for l in LABELS] + ["sem_resolved_f"])]
    print()
    print(key_rows[["outcome", "contrast", "n_problems", "mean_difference_pp",
                    "ci_lower_pp", "ci_upper_pp", "n_discordant", "p_raw",
                    "p_adjusted_holm", "significant_after_holm"]]
          .round(4).to_string(index=False))
    print()
    print("%d contrasts | %d significant raw | %d after Holm"
          % (len(contrasts), int(contrasts["significant_raw_alpha_05"].sum()),
             int(contrasts["significant_after_holm"].sum())))

    # ------------------------------- side-by-side with the other two methods
    det_contrasts = pd.read_csv(
        REPO / "results/Notebook5_Analysis/secondary/secondary_contrasts.csv")
    hyp = pd.read_csv(REPO / "results/Notebook5_Analysis/tables/hypothesis_tests.csv")
    side = []
    pairs = [("ADOPT", "disposition_ADOPT", "sem_ADOPT"),
             ("REJECT", "disposition_REJECT", "sem_REJECT"),
             ("DOUBT", "disposition_DOUBT", "sem_DOUBT"),
             ("UNRESOLVED", "disposition_UNRESOLVED", "sem_UNRESOLVED")]
    for label, det_col, sem_col in pairs:
        for key in CONTRASTS:
            d = det_contrasts[(det_contrasts["outcome"] == det_col)
                              & (det_contrasts["contrast"] == key)]
            s = contrasts[(contrasts["outcome"] == sem_col)
                          & (contrasts["contrast"] == key)]
            if d.empty or s.empty:
                continue
            d, s = d.iloc[0], s.iloc[0]
            side.append({
                "disposition": label, "contrast": key,
                "deterministic_pp": d["mean_difference_pp"],
                "deterministic_ci": f"[{d['ci_lower_pp']:.1f}, {d['ci_upper_pp']:.1f}]",
                "deterministic_p_holm": d["p_adjusted_holm"],
                "deterministic_sig": bool(d["significant_after_holm"]),
                "semantic_pp": s["mean_difference_pp"],
                "semantic_ci": f"[{s['ci_lower_pp']:.1f}, {s['ci_upper_pp']:.1f}]",
                "semantic_p_holm": s["p_adjusted_holm"],
                "semantic_sig": bool(s["significant_after_holm"]),
                "same_sign": bool(np.sign(d["mean_difference_pp"])
                                  == np.sign(s["mean_difference_pp"])),
            })
    side_by_side = pd.DataFrame(side)
    side_by_side.to_csv(OUT / "method_comparison.csv", index=False)
    print()
    print("SIDE BY SIDE (deterministic vs semantic)")
    print(side_by_side[["disposition", "contrast", "deterministic_pp", "semantic_pp",
                        "same_sign", "deterministic_sig", "semantic_sig"]]
          .round(2).to_string(index=False))

    # --------------------------------------------------------- manifest
    npass = sum(1 for _, ok, _ in checks if ok)
    manifest = {
        "artifact_type": "cross_method_comparison",
        "status": "POST-HOC EXPLORATORY -- LLM-assisted annotation robustness study",
        "is_human_validation": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/compare_annotation_methods.py",
        "run_id": RUN,
        "inference_config_sha256": INFERENCE_FP,
        "gate_checks": {"passed": npass, "failed": len(checks) - npass},
        "agreement": kappa,
        "agreement_among_jointly_resolved": kappa_joint,
        "coverage": coverage.to_dict("records")[0],
        "unresolved_resolution": unresolved_breakdown.to_dict("records")[0],
        "n_disagreements": int(len(disagree)),
        "statistical_method": {
            "unit": "mathematical problem", "n_units": 100,
            "test": "paired sign-flip permutation, two-sided",
            "n_permutations": N_PERM, "n_bootstrap": N_BOOT, "seed": SEED,
            "multiple_comparison_correction": "Holm",
            "correction_family": f"all {len(contrasts)} semantic contrasts",
            "machinery": "refmarker.stats, same as the primary and deterministic analyses",
        },
        "interpretation_rules": [
            "Neither method is ground truth. All agreement figures are "
            "agreement-relative; no accuracy is established.",
            "Cross-method agreement does not establish human-validated accuracy.",
            "Higher semantic coverage does not imply higher accuracy.",
            "Significance under one method and non-significance under the other "
            "does not establish a significant difference between methods.",
            "The annotators are Claude models, not independent human annotators.",
            "All contrasts here are post-hoc and exploratory.",
        ],
        "source_files": {
            p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [OUT / "semantic_annotations.parquet",
                      ANN / f"{DET_STEM}_annotations.parquet",
                      N4 / "results" / RUN / "continuations_all_400.parquet"]
        },
        "outputs": {},
    }
    for p in sorted(OUT.glob("*.csv")):
        manifest["outputs"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=float) + "\n",
        encoding="utf-8")

    print()
    print("=" * 70)
    print(f"GATE CHECKS: {npass} passed, {len(checks) - npass} failed")
    print(f"wrote {len(manifest['outputs'])} tables to {OUT.relative_to(REPO).as_posix()}")
    return 0 if npass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
