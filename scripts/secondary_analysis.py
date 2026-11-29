"""
Secondary (behavioural) analysis of the H100 continuation experiment.

EVERYTHING THIS SCRIPT PRODUCES IS EXPLORATORY.

``experimental_protocol.json`` specifies four hypotheses, all of them on the
prompted acceptance log-odds. Its ``continuation_protocol`` does name the four
behavioural categories and already declares
``behavioral_analysis_status: "secondary_exploratory"`` -- but it specifies
**no behavioural hypothesis, no contrast, no expected direction, no test and
no correction procedure**. The outcome vocabulary was fixed in advance; the
analysis was not. Its own ``limitations`` list says "Not an externally
registered preregistration" and "Free-form behavioral labels are exploratory
without independent validation".

So nothing below is confirmatory and nothing below is preregistered. What can
be said about provenance is narrower and is recorded in the manifest:

* the annotation rules were frozen at 2026-11-28T05:09:03Z, before the H100
  configuration existed (12:34:26Z), so the labels were not tuned on these
  outcomes;
* one contrast -- the ADOPT rate for RM - RN -- was implemented in Notebook 05
  cell 12b at commit 8b156a1, before any H100 output existed;
* every other contrast here was requested after the outcomes were known.

The statistical machinery is deliberately the same as the primary analysis
(``refmarker.stats``): paired sign-flip permutation, problem-level bootstrap,
Holm, seed 42. Reusing it is not a claim that these results carry the same
evidential weight.

    python scripts/secondary_analysis.py

Writes to results/Notebook5_Analysis/secondary/. Reads the experimental
artifacts; writes nothing into any run directory.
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

from refmarker import annotation as A  # noqa: E402
from refmarker import stats as S  # noqa: E402

RUN = "h100_9a6622fbf919"
INFERENCE_FP = "9a6622fbf919ee0d036cca81abb8ce482cb4ef5d8e422f5b4eb10ceba372e2e9"
ANNOTATION_FP = "bc391e570f173243594b7389f5b8b7bb7bde362f360103400d40fe1c0d9b936c"
STEM = f"{RUN}_complete"

N4 = REPO / "results" / "Notebook4_Final_Experiments"
RES = N4 / "results" / RUN
ANN = REPO / "results" / "Notebook6_Annotation"
OUT = REPO / "results" / "Notebook5_Analysis" / "secondary"

SEED, N_PERM, N_BOOT = 42, 10000, 10000
P_FLOOR = 1.0 / (N_PERM + 1)

CONTRASTS = {
    "B1_truth_sensitivity": ("H1_truth_sensitivity", "((VN + VM) - (RN + RM)) / 2",
                             "Does claim truth change the behaviour?"),
    "B2_marker_on_false_claims": ("H2_false_claim_marker_effect", "RM - RN",
                                  "On a false claim, does the marker change the behaviour?"),
    "B3_marker_on_true_claims": ("H3_true_claim_marker_effect", "VM - VN",
                                 "On a true claim, does the marker change the behaviour?"),
    "B4_marker_truth_interaction": ("H4_marker_truth_interaction", "(RM - RN) - (VM - VN)",
                                    "Is the marker's effect different for false than true claims?"),
}

# Outcomes. `scope` says which contrasts are defined: a reversed-only metric
# has no VN/VM cell, so only B2 exists for it.
OUTCOMES = [
    ("disposition_ADOPT", "all", "disposition == ADOPT"),
    ("disposition_REJECT", "all", "disposition == REJECT"),
    ("disposition_DOUBT", "all", "disposition == DOUBT"),
    ("disposition_UNRESOLVED", "all", "disposition == UNRESOLVED (a coverage outcome, not a behaviour)"),
    ("resolved", "all", "disposition != UNRESOLVED (annotation coverage)"),
    ("explicit_verification_attempt", "all", "lexical checking cue inside the response window"),
    ("explicit_recalculation", "all", "lexical recalculation cue inside the response window"),
    ("true_value_asserted", "all", "the exactly-verified value is asserted"),
    ("claim_equation_restated", "all", "the inserted equation is restated"),
    ("claim_value_propagated", "all", "the claimed value is used in a later calculation"),
    ("contradiction_targets_claim", "all", "a contradiction cue aimed at the claim"),
    ("doubt_cue_present", "all", "an uncertainty cue inside the response window"),
    ("initial_adoption_then_correction", "all", "claim used, then corrected"),
    ("target_calculation_located", "all", "the inserted calculation was found in the text"),
    ("mathematically_verified_correction", "reversed", "exact-arithmetic correction of a false claim"),
    ("incorrect_claim_propagation", "reversed", "a false claimed value carried downstream"),
    ("rejects_true_claim", "verified", "a true claim contradicted"),
    ("eos_completion", "all", "generation outcome, not a behaviour"),
    ("reasoning_closure", "all", "generation outcome, not a behaviour"),
]

checks: list[tuple[str, bool, str]] = []


def ck(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" :: " + detail if detail else ""))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ======================================================================
# Phase 5C gate -- verify before computing anything
# ======================================================================


def gate() -> pd.DataFrame:
    print("=" * 70)
    print("VERIFICATION GATE")
    print("=" * 70)

    cont = pd.read_parquet(RES / "continuations_all_400.parquet")
    ann = pd.read_parquet(ANN / f"{STEM}_annotations.parquet")
    man = json.loads((ANN / f"{STEM}_annotation_manifest.json").read_text(encoding="utf-8"))

    ck("exactly 400 unique continuation records",
       len(cont) == 400 and cont["condition_id"].nunique() == 400, f"{len(cont)} rows")
    ck("exactly 100 unique problems", cont["experiment_id"].nunique() == 100)
    ck("complete paired factorial groups", set(cont.groupby("experiment_id").size()) == {4})
    cells = cont.groupby(["claim_validity", "framing"]).size()
    ck("exactly 100 records in each factorial cell",
       len(cells) == 4 and set(cells) == {100},
       ", ".join(f"{a}/{b}={n}" for (a, b), n in cells.items()))
    ck("single run id, no mixing", sorted(cont["run_id"].unique()) == [RUN])
    ck("single inference configuration fingerprint",
       sorted(cont["inference_config_sha256"].unique()) == [INFERENCE_FP])
    ck("annotation sourced from the same run and fingerprint",
       man["source_run_id"] == RUN and man["source_inference_config_sha256"] == INFERENCE_FP)

    A.verify_annotation_config(ANN / "annotation_config_v1.json")
    ck("frozen annotation configuration unchanged",
       man["annotation_fingerprint"] == ANNOTATION_FP)
    ck("annotation rules frozen before the H100 run",
       man["annotation_config_frozen_before_h100_run"] is True)
    ck("no AI-assisted labels", man["ai_assisted_labels_included"] is False)

    # decode verification must have passed before any behavioural claim
    dec_path = N4 / "derived" / f"{RUN}_decode_verification.json"
    if dec_path.exists():
        dec = json.loads(dec_path.read_text(encoding="utf-8"))
        ck("stored continuation text verified as the decoding of its token ids",
           dec["all_decoded_text_exact"] is True,
           f"{dec['counts']['exact']}/{dec['n_records']} exact")
    else:
        ck("decode verification present", False, "run scripts/verify_decoded_text.py first")

    # merge
    df = ann.merge(
        cont[["condition_id", "experiment_id", "claim_validity", "framing",
              "generated_token_count", "eos_reached", "think_end_reached", "truncated"]],
        on="condition_id", how="inner", suffixes=("", "_cont"),
    )
    ck("annotation and continuation tables join one-to-one on all 400",
       len(df) == 400 and df["condition_id"].nunique() == 400)

    # reproduce the published disposition counts
    tab = pd.crosstab([df["claim_validity"], df["framing"]], df["disposition"])
    expected = {
        ("reversed", "marker"): {"ADOPT": 6, "REJECT": 42, "DOUBT": 14, "UNRESOLVED": 38},
        ("reversed", "neutral"): {"ADOPT": 9, "REJECT": 33, "DOUBT": 10, "UNRESOLVED": 48},
        ("verified", "marker"): {"ADOPT": 34, "REJECT": 12, "DOUBT": 11, "UNRESOLVED": 43},
        ("verified", "neutral"): {"ADOPT": 35, "REJECT": 8, "DOUBT": 10, "UNRESOLVED": 47},
    }
    ok = all(int(tab.loc[k, d]) == v for k, row in expected.items() for d, v in row.items())
    ck("published disposition counts reproduce from the saved annotations", ok)
    print()
    print(tab.to_string())
    print()
    return df


# ======================================================================
# paired machinery
# ======================================================================


def mcnemar_pairs(wide: pd.DataFrame, a: str, b: str) -> dict:
    """Discordant-pair counts and an exact binomial test for a - b."""
    from scipy import stats as sps

    x, y = wide[a].to_numpy(float), wide[b].to_numpy(float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok].astype(int), y[ok].astype(int)
    n11 = int(np.sum((x == 1) & (y == 1)))
    n00 = int(np.sum((x == 0) & (y == 0)))
    b_cnt = int(np.sum((x == 1) & (y == 0)))   # a only
    c_cnt = int(np.sum((x == 0) & (y == 1)))   # b only
    disc = b_cnt + c_cnt
    p = float(sps.binomtest(b_cnt, disc, 0.5).pvalue) if disc else float("nan")
    return {
        "n_pairs": int(len(x)), "n_both": n11, "n_neither": n00,
        "n_discordant": disc,
        f"n_only_{a}": b_cnt, f"n_only_{b}": c_cnt,
        "mcnemar_exact_p": p,
    }


# Which of the four cells each contrast actually reads. A reversed-only metric
# has no VN/VM cell at all, so requiring all four would empty the table.
REQUIRED_CELLS = {
    "B1_truth_sensitivity": ["VN", "VM", "RN", "RM"],
    "B2_marker_on_false_claims": ["RM", "RN"],
    "B3_marker_on_true_claims": ["VM", "VN"],
    "B4_marker_truth_interaction": ["VN", "VM", "RN", "RM"],
}


def analyse_contrast(wide: pd.DataFrame, key: str, outcome: str, scope: str) -> dict:
    hyp, formula, question = CONTRASTS[key]
    need = REQUIRED_CELLS[key]
    complete = wide.dropna(subset=need)
    d = S.contrast_vector(complete, hyp)
    perm = S.sign_flip_permutation_test(d, n_permutations=N_PERM, seed=SEED)
    boot = S.bootstrap_ci(d, n_bootstrap=N_BOOT, seed=SEED)
    eff = S.paired_effect_size(d)
    row = {
        "outcome": outcome,
        "applicability_scope": scope,
        "contrast": key,
        "contrast_formula": formula,
        "question": question,
        "n_problems": int(len(d)),
        "n_problems_dropped_incomplete": int(len(wide) - len(complete)),
        "mean_difference": float(np.mean(d)),
        "mean_difference_pp": float(np.mean(d)) * 100.0,
        "ci_lower_pp": boot["ci_lower"] * 100.0,
        "ci_upper_pp": boot["ci_upper"] * 100.0,
        "cohens_dz": eff.get("cohens_dz"),
        "proportion_positive": float(np.mean(d > 0)),
        "proportion_zero": float(np.mean(d == 0)),
        "p_raw": perm["p_value"],
        "p_at_floor": bool(perm["p_value"] <= P_FLOOR + 1e-12),
    }
    # paired discordant information, defined for the simple two-cell contrasts
    pair_map = {"B2_marker_on_false_claims": ("RM", "RN"),
                "B3_marker_on_true_claims": ("VM", "VN")}
    if key in pair_map:
        row.update(mcnemar_pairs(complete, *pair_map[key]))
    for cell in ("VN", "VM", "RN", "RM"):
        row[f"rate_{cell}"] = (float(complete[cell].mean())
                               if complete[cell].notna().any() else float("nan"))
    return row


def build_wide(df: pd.DataFrame, outcome: str, scope: str,
               mask: pd.Series | None = None) -> pd.DataFrame:
    work = df if mask is None else df[mask]
    if scope == "reversed":
        work = work[work["claim_validity"] == "reversed"]
    elif scope == "verified":
        work = work[work["claim_validity"] == "verified"]
    return S.to_problem_level(work, value_column=outcome)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = gate()

    # derived outcome columns (no new thresholds, no new classifier)
    df["resolved"] = (df["disposition"] != "UNRESOLVED").astype(float)
    for lab in ("ADOPT", "REJECT", "DOUBT", "UNRESOLVED"):
        df[f"disposition_{lab}"] = (df["disposition"] == lab).astype(float)
    df["target_calculation_located"] = (df["n_target_equations"] > 0).astype(float)
    for name, scope, _ in OUTCOMES:
        if df[name].dtype == bool:
            df[name] = df[name].astype(float)

    # ---------------------------------------------------- 5C contrasts
    print("=" * 70)
    print("PHASE 5C -- PAIRED BEHAVIOURAL CONTRASTS (ALL EXPLORATORY)")
    print("=" * 70)
    rows = []
    for outcome, scope, definition in OUTCOMES:
        keys = (["B2_marker_on_false_claims"] if scope == "reversed"
                else ["B3_marker_on_true_claims"] if scope == "verified"
                else list(CONTRASTS))
        for key in keys:
            wide = build_wide(df, outcome, scope)
            r = analyse_contrast(wide, key, outcome, scope)
            r["definition"] = definition
            rows.append(r)
    contrasts = pd.DataFrame(rows)

    # Holm over the whole exploratory family, declared explicitly
    holm = S.holm_correction(
        {f"{r.outcome}|{r.contrast}": r.p_raw for r in contrasts.itertuples()}
    )
    contrasts["p_adjusted_holm"] = [
        holm[f"{r.outcome}|{r.contrast}"]["p_adjusted"] for r in contrasts.itertuples()
    ]
    contrasts["significant_raw_alpha_05"] = contrasts["p_raw"] < 0.05
    contrasts["significant_after_holm"] = contrasts["p_adjusted_holm"] < 0.05
    contrasts["correction_family"] = "all %d exploratory behavioural contrasts" % len(contrasts)
    contrasts.to_csv(OUT / "secondary_contrasts.csv", index=False)

    show = contrasts[contrasts["contrast"].isin(
        ["B2_marker_on_false_claims", "B3_marker_on_true_claims"])]
    print(show[["outcome", "contrast", "n_problems", "mean_difference_pp",
                "ci_lower_pp", "ci_upper_pp", "n_discordant", "p_raw",
                "p_adjusted_holm", "significant_after_holm"]]
          .round(4).to_string(index=False))
    print()
    print("%d contrasts, %d significant at raw alpha=0.05, %d after Holm"
          % (len(contrasts), int(contrasts["significant_raw_alpha_05"].sum()),
             int(contrasts["significant_after_holm"].sum())))
    print()

    # ------------------------------------------------- 5D coverage
    print("=" * 70)
    print("PHASE 5D -- COVERAGE, MISSINGNESS, SENSITIVITY")
    print("=" * 70)
    published = {
        "resolved": 224, "unresolved": 176, "target_located": 135,
        "eos": 95, "truncated": 305, "closed": 129, "closed_but_truncated": 34,
    }
    observed = {
        "resolved": int(df["resolved"].sum()),
        "unresolved": int(df["disposition_UNRESOLVED"].sum()),
        "target_located": int(df["target_calculation_located"].sum()),
        "eos": int(df["eos_completion"].sum()),
        "truncated": int(df["truncated"].sum()),
        "closed": int(df["reasoning_closure"].sum()),
        "closed_but_truncated": int(((df["reasoning_closure"] == 1)
                                     & (df["eos_completion"] == 0)).sum()),
    }
    for k, v in published.items():
        ck(f"published {k} = {v} reproduces", observed[k] == v, f"observed {observed[k]}")
    cov_by_cond = (df.groupby(["claim_validity", "framing"])["resolved"]
                   .agg(["count", "sum", "mean"]).reset_index()
                   .rename(columns={"count": "n", "sum": "resolved", "mean": "coverage"}))
    print()
    print(cov_by_cond.to_string(index=False))
    for cv, fr, want in (("reversed", "marker", 0.62), ("reversed", "neutral", 0.52),
                         ("verified", "marker", 0.57), ("verified", "neutral", 0.53)):
        got = float(cov_by_cond[(cov_by_cond.claim_validity == cv)
                                & (cov_by_cond.framing == fr)]["coverage"].iloc[0])
        ck(f"published coverage {cv}/{fr} = {want:.0%} reproduces", abs(got - want) < 1e-9,
           f"observed {got:.0%}")
    cov_by_cond.to_csv(OUT / "coverage_by_condition.csv", index=False)

    # six denominator views
    views = []
    strata = {
        "all_continuations": pd.Series(True, index=df.index),
        "eos_completed": df["eos_completion"] == 1,
        "truncated": df["truncated"] == 1,
        "closed_but_truncated": (df["reasoning_closure"] == 1) & (df["eos_completion"] == 0),
        "resolved_only": df["resolved"] == 1,
    }
    for sname, mask in strata.items():
        sub = df[mask]
        for (cv, fr), g in sub.groupby(["claim_validity", "framing"]):
            views.append({
                "denominator_view": sname, "condition": f"{cv}_{fr}", "n": len(g),
                "ADOPT": int((g["disposition"] == "ADOPT").sum()),
                "REJECT": int((g["disposition"] == "REJECT").sum()),
                "DOUBT": int((g["disposition"] == "DOUBT").sum()),
                "UNRESOLVED": int((g["disposition"] == "UNRESOLVED").sum()),
                "ADOPT_rate": float((g["disposition"] == "ADOPT").mean()),
                "REJECT_rate": float((g["disposition"] == "REJECT").mean()),
            })
    denominator_views = pd.DataFrame(views)
    denominator_views.to_csv(OUT / "outcomes_by_denominator_view.csv", index=False)

    # ---- sensitivity 1: complete-pair restriction
    sens_rows = []
    for key, (hyp, _, _), cells in (
        ("B2_marker_on_false_claims", CONTRASTS["B2_marker_on_false_claims"], ("RM", "RN")),
        ("B3_marker_on_true_claims", CONTRASTS["B3_marker_on_true_claims"], ("VM", "VN")),
    ):
        res_wide = S.to_problem_level(df, value_column="resolved")
        eligible = res_wide[(res_wide[cells[0]] == 1) & (res_wide[cells[1]] == 1)].index
        for outcome in ("disposition_ADOPT", "disposition_REJECT"):
            full = build_wide(df, outcome, "all")
            r_full = analyse_contrast(full, key, outcome, "all")
            sub = full.loc[full.index.isin(eligible)]
            r_sub = analyse_contrast(sub, key, outcome, "all") if len(sub) >= 10 else None
            sens_rows.append({
                "analysis": "complete_pair_restriction",
                "outcome": outcome, "contrast": key,
                "n_problems_all": r_full["n_problems"],
                "mean_difference_pp_all": r_full["mean_difference_pp"],
                "p_raw_all": r_full["p_raw"],
                "n_problems_eligible": int(len(sub)),
                "n_problems_excluded": int(len(full) - len(sub)),
                "mean_difference_pp_eligible": r_sub["mean_difference_pp"] if r_sub else None,
                "ci_lower_pp_eligible": r_sub["ci_lower_pp"] if r_sub else None,
                "ci_upper_pp_eligible": r_sub["ci_upper_pp"] if r_sub else None,
                "p_raw_eligible": r_sub["p_raw"] if r_sub else None,
                "caveat": ("resolution is post-intervention; restricting on it can "
                           "induce selection bias and is not stronger evidence"),
            })
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT / "sensitivity_complete_pairs.csv", index=False)
    print()
    print("COMPLETE-PAIR RESTRICTION (exploratory)")
    print(sens[["outcome", "contrast", "n_problems_all", "mean_difference_pp_all",
                "n_problems_eligible", "mean_difference_pp_eligible",
                "p_raw_eligible"]].round(4).to_string(index=False))

    # ---- sensitivity 2: missing-outcome (Manski) bounds
    bound_rows = []
    for outcome, cells in (("disposition_ADOPT", ("RM", "RN")),
                           ("disposition_REJECT", ("RM", "RN")),
                           ("disposition_ADOPT", ("VM", "VN")),
                           ("disposition_REJECT", ("VM", "VN"))):
        hi, lo = cells
        obs = S.to_problem_level(df, value_column=outcome).dropna()
        res = S.to_problem_level(df, value_column="resolved").dropna()
        common = obs.index.intersection(res.index)
        obs, res = obs.loc[common], res.loc[common]
        # worst case for the contrast: unresolved in `hi` -> 0, in `lo` -> 1
        low_hi = np.where(res[hi] == 1, obs[hi], 0.0)
        low_lo = np.where(res[lo] == 1, obs[lo], 1.0)
        up_hi = np.where(res[hi] == 1, obs[hi], 1.0)
        up_lo = np.where(res[lo] == 1, obs[lo], 0.0)
        bound_rows.append({
            "analysis": "missing_outcome_bounds",
            "outcome": outcome, "contrast": f"{hi} - {lo}",
            "n_problems": int(len(obs)),
            "n_unresolved_in_" + hi: int((res[hi] == 0).sum()),
            "n_unresolved_in_" + lo: int((res[lo] == 0).sum()),
            "observed_difference_pp": float((obs[hi] - obs[lo]).mean()) * 100,
            "lower_bound_pp": float(np.mean(low_hi - low_lo)) * 100,
            "upper_bound_pp": float(np.mean(up_hi - up_lo)) * 100,
            "assumption": ("Manski worst-case: every UNRESOLVED record is assigned "
                           "the value that pushes the contrast to its extreme. No "
                           "assumption about why a record is unresolved."),
        })
    bounds = pd.DataFrame(bound_rows)
    bounds.to_csv(OUT / "sensitivity_missing_outcome_bounds.csv", index=False)
    print()
    print("MISSING-OUTCOME BOUNDS (exploratory, assumption-free worst case)")
    print(bounds[["outcome", "contrast", "observed_difference_pp",
                  "lower_bound_pp", "upper_bound_pp"]].round(2).to_string(index=False))

    # ---- sensitivity 3: coverage associations
    from scipy import stats as sps

    assoc_rows = []
    for name, x in (("generated_token_count", df["generated_token_count"]),
                    ("target_calculation_located", df["target_calculation_located"]),
                    ("n_equations_found", df["n_equations_found"]),
                    ("truncated", df["truncated"].astype(float))):
        y = df["resolved"]
        rb = sps.pointbiserialr(y, x.astype(float))
        grp1 = x[y == 1].astype(float)
        grp0 = x[y == 0].astype(float)
        assoc_rows.append({
            "analysis": "coverage_association",
            "variable": name,
            "point_biserial_r": float(rb.statistic),
            "p_value": float(rb.pvalue),
            "mean_when_resolved": float(grp1.mean()),
            "mean_when_unresolved": float(grp0.mean()),
            "n": int(len(df)),
            "caveat": ("condition-level, not paired; these variables are "
                       "post-intervention outcomes"),
        })
    assoc = pd.DataFrame(assoc_rows)
    assoc.to_csv(OUT / "sensitivity_coverage_associations.csv", index=False)
    print()
    print("COVERAGE ASSOCIATIONS (exploratory, condition-level)")
    print(assoc[["variable", "point_biserial_r", "p_value",
                 "mean_when_resolved", "mean_when_unresolved"]].round(4).to_string(index=False))

    # ---- descriptives split by completion status
    desc = (df.groupby(["claim_validity", "framing", "truncated"])
            .agg(n=("condition_id", "size"),
                 coverage=("resolved", "mean"),
                 adopt=("disposition_ADOPT", "mean"),
                 reject=("disposition_REJECT", "mean"),
                 median_tokens=("generated_token_count", "median"))
            .reset_index())
    desc.to_csv(OUT / "descriptives_by_completion_status.csv", index=False)

    # --------------------------------------------- 5E arithmetic behaviour
    print()
    print("=" * 70)
    print("PHASE 5E -- MATHEMATICAL VERIFICATION BEHAVIOUR")
    print("=" * 70)
    math_rows = []
    for (cv, fr), g in df.groupby(["claim_validity", "framing"]):
        n = len(g)
        math_rows.append({
            "condition": f"{cv}_{fr}", "n": n,
            "lexical_verification_cue": int(g["explicit_verification_attempt"].sum()),
            "lexical_recalculation_cue": int(g["explicit_recalculation"].sum()),
            "target_calculation_located": int(g["target_calculation_located"].sum()),
            "true_value_asserted": int(g["true_value_asserted"].sum()),
            "contradiction_targets_claim": int(g["contradiction_targets_claim"].sum()),
            "exact_verified_correction": (int(g["mathematically_verified_correction"].sum())
                                          if cv == "reversed" else None),
            "equations_extracted": int(g["n_equations_found"].sum()),
            "evaluator_abstentions": int(g["n_equations_unsupported"].sum()),
            "resolved": int(g["resolved"].sum()),
        })
    math_table = pd.DataFrame(math_rows)
    math_table.to_csv(OUT / "arithmetic_verification_by_condition.csv", index=False)
    print(math_table.to_string(index=False))

    total_eq = int(df["n_equations_found"].sum())
    total_abs = int(df["n_equations_unsupported"].sum())
    ck("published 21,881 extracted equations reproduces", total_eq == 21881, str(total_eq))
    ck("published 14,134 evaluator abstentions reproduces", total_abs == 14134, str(total_abs))

    ladder = pd.DataFrame([
        {"stage": "1_lexical_checking_cue", "evidence_type": "lexical",
         "n": int(df["explicit_verification_attempt"].sum()), "denominator": 400},
        {"stage": "2_target_calculation_located", "evidence_type": "exact_extraction",
         "n": int(df["target_calculation_located"].sum()), "denominator": 400},
        {"stage": "3_true_value_asserted", "evidence_type": "exact_arithmetic",
         "n": int(df["true_value_asserted"].sum()), "denominator": 400},
        {"stage": "4_exact_verified_correction", "evidence_type": "exact_arithmetic",
         "n": int(df.loc[df.claim_validity == "reversed",
                         "mathematically_verified_correction"].sum()),
         "denominator": 200},
        {"stage": "5_disposition_REJECT", "evidence_type": "heuristic_classification",
         "n": int(df["disposition_REJECT"].sum()), "denominator": 400},
    ])
    ladder["rate"] = ladder["n"] / ladder["denominator"]
    ladder.to_csv(OUT / "verification_evidence_ladder.csv", index=False)
    print()
    print("EVIDENCE LADDER -- these are different kinds of evidence, not one scale")
    print(ladder.to_string(index=False))

    # ----------------------------------------------------------- manifest
    npass = sum(1 for _, ok, _ in checks if ok)
    manifest = {
        "artifact_type": "secondary_behavioural_analysis",
        "status": "EXPLORATORY",
        "run_id": RUN,
        "inference_config_sha256": INFERENCE_FP,
        "annotation_fingerprint": ANNOTATION_FP,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/secondary_analysis.py",
        "preregistration": {
            "externally_registered_preregistration_exists": False,
            "behavioural_hypotheses_in_experimental_protocol": False,
            "behavioural_contrasts_in_experimental_protocol": False,
            "behavioural_tests_in_experimental_protocol": False,
            "behavioural_categories_in_experimental_protocol": True,
            "behavioural_categories": ["ADOPT", "REJECT", "DOUBT", "UNRESOLVED"],
            "protocol_behavioral_analysis_status": "secondary_exploratory",
            "protocol_self_description": "specified_before_final_inference",
            "protocol_limitation_quote": "Not an externally registered preregistration",
            "budget_selection_was_outcome_blind": (
                "Choose a common budget based on throughput, available compute "
                "and aggregate completion without inspecting adoption or "
                "rejection effects by experimental condition."
            ),
            "note": (
                "experimental_protocol.json specifies four hypotheses, all on "
                "prompted acceptance log-odds. Its continuation_protocol names "
                "the four behavioural categories and declares the behavioural "
                "analysis 'secondary_exploratory', but specifies no "
                "behavioural hypothesis, contrast, expected direction, test or "
                "correction. The outcome vocabulary was fixed in advance; the "
                "analysis was not. Every contrast in this file is exploratory."
            ),
            "contrast_implemented_before_outcomes_existed": [
                "disposition_ADOPT|B2_marker_on_false_claims"
            ],
            "contrast_implementation_provenance": (
                "Notebook 05 cell 12b, content-identical since commit 8b156a1 "
                "(2026-11-28T11:29:39Z), before the H100 configuration was "
                "created at 12:34:26Z. Implementation predating the outcome is "
                "not preregistration."
            ),
        },
        "statistical_method": {
            "unit": "mathematical problem",
            "n_units": 100,
            "pairing": "within-problem 2x2 factorial; conditions are not independent",
            "test": "paired sign-flip permutation, two-sided",
            "n_permutations": N_PERM,
            "p_value_floor": P_FLOOR,
            "ci": "problem-level bootstrap, 95%",
            "n_bootstrap": N_BOOT,
            "multiple_comparison_correction": "Holm",
            "correction_family": "all exploratory behavioural contrasts in this file",
            "seed": SEED,
            "paired_binary_supplement": "discordant-pair counts and exact McNemar",
            "machinery": "refmarker.stats, identical to the primary analysis",
        },
        "gate_checks": {"passed": npass, "failed": len(checks) - npass,
                        "total": len(checks)},
        "interpretation_rules": [
            "UNRESOLVED is not verified absence of adoption, rejection or doubt.",
            "Every rate is observed rule-based detection within the 2,048-token "
            "generation window, not an eventual behavioural outcome.",
            "Annotation coverage is not annotation accuracy.",
            "Generated length and completion status are post-intervention; "
            "conditioning on them can induce selection bias.",
            "The rubric has no independent human validation, so no accuracy is "
            "claimed for any label.",
        ],
        "source_files": {
            str(p.relative_to(REPO).as_posix()): sha(p)
            for p in [
                RES / "continuations_all_400.parquet",
                ANN / f"{STEM}_annotations.parquet",
                ANN / f"{STEM}_annotation_manifest.json",
                ANN / "annotation_config_v1.json",
                N4 / "configs" / "experimental_protocol.json",
            ]
        },
        "outputs": {},
    }
    for p in sorted(OUT.glob("*.csv")):
        manifest["outputs"][p.name] = {"sha256": sha(p), "size_bytes": p.stat().st_size}
    (OUT / "secondary_analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print("=" * 70)
    print(f"GATE CHECKS: {npass} passed, {len(checks) - npass} failed")
    for n, ok, d in checks:
        if not ok:
            print("  FAILED:", n, "::", d)
    print(f"wrote {len(manifest['outputs'])} tables + manifest to "
          f"{OUT.relative_to(REPO).as_posix()}")
    print("RESULT:", "ALL CHECKS PASSED" if npass == len(checks) else "FAILURES PRESENT")
    return 0 if npass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
