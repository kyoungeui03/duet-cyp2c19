#!/usr/bin/env python3
"""Pick W and Z from the universal candidate panel, by one rule, for any track.

WHY A RULE INSTEAD OF JUDGEMENT. The clopidogrel round chose three W on a mechanistic
argument -- cataract, osteoarthritis and dental attendance track how engaged and how frail
a patient is -- and the data then said all three carried |corr(W, Y)| under 0.015, while
two of the three Z failed outright: prior H2-blocker use moved treatment by 0.010, and
the emergency-visit indicator predicted the OUTCOME at 0.135. Hand-picking produced a set
that looked principled and did nothing. It also produced a DIFFERENT set per track, which
is not defensible when the same estimator is applied to all of them.

WHAT MAKES THIS DEFENSIBLE IS WHICH STATISTIC CHOOSES.

    BOTH are RANKED by |corr(., A | X)|, and the outcome is never involved in ranking.
      For Z that is instrument strength, and selecting on it is standard practice.
      For W the reading is different and worth stating carefully. W1 is
      W indep A | (X, U) -- it conditions on the UNMEASURED confounder, so it cannot be
      tested, and an association between W and A given X alone is NOT a violation of it.
      The opposite: under W1, any such association can only have arrived through U. So
      |corr(W, A | X)| is a lower bound on how strongly W is coupled to the confounder --
      which is exactly the relevance condition W2 -- and it is outcome-free.
    BOTH are REJECTED by |corr(., Y | X, A)| > --z2-max, a threshold fixed in advance,
      and by the endpoint-family rule (a bleeding proxy cannot be haemoglobin).

WHAT AN EARLIER VERSION GOT WRONG, because the same mistake is easy to repeat. W was
ranked by its correlation with a comorbidity burden score built from X. That is circular:
the estimator conditions on X, so whatever part of W is explained by X is removed before
the bridge sees it, and ranking by agreement with X selects the candidates carrying the
LEAST new information. On the All of Us clopidogrel cohort it inverted the order --
osteoarthritis ranked first on burden (0.283) and last on coupling to the confounder
(0.0095). The burden column is still printed, as context, but it does not choose.

AND WHAT REMAINS UNTESTABLE. W2 and W3 are the same statistic pulling opposite ways: a
large |corr(W, Y | X, A)| is either a direct W -> Y path (fatal) or the W <- U -> Y path
we are counting on (essential), and no dataset distinguishes them. So the rejection
threshold is a guard against the fatal case at the cost of also discarding some useful
proxies, and W2 stays an assumption argued on subject matter. The screens narrow the
field; they do not establish the restrictions.

Ranking never sees the outcome; only rejection does, against a pre-stated threshold. That
ordering is the difference between selecting proxies and selecting answers. Report the
threshold and this script's commit alongside the estimates.

WHAT IT CANNOT DO. Passing the screens does not establish the exclusion restrictions --
they are assumptions, and no dataset verifies them. Failing is the informative direction.
A candidate that survives is one the data does not contradict.

USAGE
    python pipeline/select_proxies.py --cohort aou_cohorts_v2/clop_ppi_mace/cohort_model_input.csv \
        --track clop_ppi_mace
    python pipeline/select_proxies.py --cohort ... --track ... --emit   # print the config lines
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Comorbidity flags that make up the burden score, if the track declares them. Kept to
# non-cardiac-specific chronic disease so the score is a general frailty proxy rather than
# a restatement of any one track's outcome.
_BURDEN_TOKENS = ("ckd", "liver_disease", "diabetes", "heart_failure", "cad",
                  "atrial_fibrillation", "dementia", "alcohol_use_disorder", "cirrhosis",
                  "copd_dx", "hypertension", "prior_peptic_ulcer")


def _resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _pcorr(a: np.ndarray, b: np.ndarray, X: np.ndarray) -> float:
    return _corr(_resid(a, X), _resid(b, X))


def screen(df: pd.DataFrame, cands: list[str], x_cols: list[str],
           burden: np.ndarray) -> pd.DataFrame:
    xs = [c for c in x_cols if c in df.columns]
    X = (df[xs].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
         if xs else np.empty((len(df), 0)))
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    Y = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float)
    XA = np.column_stack([X, A]) if X.size else A.reshape(-1, 1)

    rows = []
    for c in cands:
        if c not in df.columns:
            rows.append({"candidate": c, "status": "ABSENT"}); continue
        v = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(float)
        prev = float((v != 0).mean())
        if v.std() < 1e-12:
            rows.append({"candidate": c, "prevalence": round(prev, 4), "status": "CONSTANT"}); continue
        rows.append({
            "candidate": c,
            "prevalence": round(prev, 4),
            # The ranking statistic for BOTH roles. Z: instrument strength. W: a lower
            # bound on coupling to the unmeasured confounder, since under W1 the
            # association can only travel through U. Neither uses the outcome.
            "rank_|corr_A|X|": round(abs(_pcorr(v, A, X)), 4),
            "ctx_|corr_burden|": round(abs(_corr(v, burden)), 4),   # printed, does not choose
            "reject_|corr_Y|X,A|": round(abs(_pcorr(v, Y, XA)), 4),   # exclusion restriction
            "status": "",
        })
    return pd.DataFrame(rows)


def burden_score(df: pd.DataFrame, x_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in _BURDEN_TOKENS if c in df.columns and c in x_cols]
    if not cols:
        return np.zeros(len(df)), []
    return (df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            .to_numpy(float), cols)


# INDICATION -> the W-panel members that stop being valid negative-control OUTCOMES once a
# drug with that indication is in the track.
#
# WHY THIS RULE EXISTS. W has to satisfy W1, W independent of A given (X,U): the only reason a
# valid W may look associated with treatment is that both trace back to the unmeasured
# confounder. A condition that is the clinical REASON the drug was prescribed breaks that
# directly -- it causes A through the prescribing decision itself, not through U -- so its
# association with A is not evidence of U-coupling, and ranking on |corr(W,A|X)| actively
# PROMOTES it. That is exactly what happened: seven of nine tracks selected an indication.
#
# It is keyed on the ingredient rather than the track so it stays a rule instead of a list of
# per-track exceptions, and it applies to BOTH arms of the pair. A perpetrator's indication is
# just as disqualifying as the substrate's: duloxetine sits in every CYP2D6 inhibitor set and
# carries a chronic-musculoskeletal-pain indication, which is what put prior_back_pain_dx and
# prior_osteoarthritis_dx at the top of the W ranking on tracks that have nothing to do with
# pain. Same for the PPI substrate tracks, where osteoarthritis -> NSAID -> gastroprotection is
# the whole reason the PPI was started.
INDICATION_W_EXCLUSIONS: dict[str, frozenset[str]] = {
    # analgesics and the conditions they are prescribed for
    "oxycodone": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "tramadol": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "celecoxib": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "ibuprofen": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "duloxetine": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    # diazepam carries a labelled muscle-spasm indication
    "diazepam": frozenset({"prior_back_pain_dx"}),
    # alpha-blocker for benign prostatic hyperplasia
    "tamsulosin": frozenset({"prior_benign_prostatic_dx"}),
    # PPIs are started for NSAID gastroprotection as often as for reflux, so the arthritis
    # and back-pain codes are upstream of the prescription
    "omeprazole": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "esomeprazole": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "lansoprazole": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
    "pantoprazole": frozenset({"prior_osteoarthritis_dx", "prior_back_pain_dx"}),
}


def indication_exclusions(cfg) -> set[str]:
    """W-panel members disqualified as negative-control outcomes for this track's drug pair."""
    out: set[str] = set()
    for d in tuple(cfg.substrate) + tuple(cfg.inhibitors):
        out |= INDICATION_W_EXCLUSIONS.get(str(d).lower(), frozenset())
    return out


def choose(df: pd.DataFrame, cfg, *, n_w: int = 3, n_z: int = 3, z2_max: float = 0.05,
           min_prevalence: float = 0.02) -> dict:
    """Apply the selection rule; return the candidate tables and the winners.

    Separated from the CLI so the multi-track preparation runs the IDENTICAL rule. A
    second implementation drifting from this one is exactly how a per-track exception
    creeps back in, which is what this whole approach exists to stop.
    """
    import tracks as dt
    from proxy_rules import ADE_FAMILIES

    x_cols = [c for c in cfg.x_cols if c in df.columns]
    burden, burden_cols = burden_score(df, x_cols)
    forbidden = ADE_FAMILIES.get(cfg.ade_family, set())
    w_pool = [c["n"] for c in dt._W_PANEL]
    # survey_answered is a response-coverage DIAGNOSTIC, not a proxy: it is definitionally
    # about who filled in a form, so as a Z it would encode participation rather than any
    # prescribing channel.
    z_pool = [c["n"] for c in dt._Z_PANEL if c["n"] != "survey_answered"] + [
        "index_year_centered", "index_quarter"]

    # R1 IS A PROPERTY OF THE POOL, NOT A POST-HOC CHECK. A column that the track already
    # adjusts for cannot also be a proxy -- X, W and Z must be disjoint -- and finding that
    # out at fit time means the whole extraction has already been spent. This bit them once:
    # `visit_emergency` was a Z on amitrip_ppi_conduction, and when the v3 fixed covariate
    # block moved it into X the track became unrunnable until the proxy was reselected. Drop
    # X from both pools here so the selector cannot propose an illegal proxy in the first
    # place, whatever a later X revision adds.
    _x = set(cfg.x_cols)
    w_pool = [c for c in w_pool if c not in _x]
    z_pool = [c for c in z_pool if c not in _x]

    indications = indication_exclusions(cfg)

    def decide(tab: pd.DataFrame, role: str) -> pd.DataFrame:
        t = tab.copy()
        for i, r in t.iterrows():
            if r.get("status") in ("ABSENT", "CONSTANT"):
                continue
            low = str(r["candidate"]).lower()
            hits = [tok for tok in forbidden if tok in low]
            # Checked BEFORE the correlation screens, because the whole problem is that this
            # class of candidate passes them: an indication is strongly associated with A (that
            # is what makes it an indication) and often weakly associated with Y, so it ranks
            # first and clears the exclusion test. Only W is affected -- a Z is ALLOWED to cause
            # treatment; that is what makes it an instrument.
            if role == "W" and r["candidate"] in indications:
                t.at[i, "status"] = "REJECT indication-for-the-pair"
            elif hits:
                t.at[i, "status"] = f"REJECT endpoint-family {hits}"
            elif r["prevalence"] < min_prevalence:
                t.at[i, "status"] = f"REJECT prevalence {r['prevalence']:.3f}"
            elif r["reject_|corr_Y|X,A|"] > z2_max:
                t.at[i, "status"] = f"REJECT exclusion {r['reject_|corr_Y|X,A|']:.3f}"
            else:
                t.at[i, "status"] = "eligible"
        return t.sort_values("rank_|corr_A|X|", ascending=False, na_position="last")

    out: dict = {"burden_cols": burden_cols, "tables": {}, "chosen": {},
                 "z2_max": z2_max, "min_prevalence": min_prevalence}
    for role, pool, n_take in (("W", w_pool, n_w), ("Z", z_pool, n_z)):
        tab = decide(screen(df, pool, x_cols, burden), role)
        out["tables"][role] = tab
        out["chosen"][role] = list(tab[tab.status == "eligible"]["candidate"].head(n_take))
    out["survey_coverage"] = (
        float(pd.to_numeric(df["survey_answered"], errors="coerce").fillna(0).mean())
        if "survey_answered" in df.columns else float("nan"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, type=Path)
    ap.add_argument("--track", required=True)
    ap.add_argument("--n-w", type=int, default=3)
    ap.add_argument("--n-z", type=int, default=3)
    ap.add_argument("--z2-max", type=float, default=0.05,
                    help="reject a candidate whose |corr(., Y | X, A)| exceeds this "
                         "(PRE-STATED; do not tune it after seeing the table)")
    ap.add_argument("--min-prevalence", type=float, default=0.02,
                    help="reject a binary candidate rarer than this -- it cannot carry "
                         "information at any n we have")
    ap.add_argument("--emit", action="store_true", help="print TrackConfig lines for the winners")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pd.set_option("display.width", 200)

    import run_track as rt
    cfg = rt.TRACKS[args.track]
    df = pd.read_csv(args.cohort, low_memory=False)
    res = choose(df, cfg, n_w=args.n_w, n_z=args.n_z, z2_max=args.z2_max,
                 min_prevalence=args.min_prevalence)
    out = res["chosen"]

    print(f"\ncohort {args.cohort}  n={len(df)}  treated={int((df.A==1).sum())}  "
          f"events={int(df.event.sum())}")
    print(f"burden score from X: {res['burden_cols']}")
    print(f"rule: rank BOTH by |corr(.,A|X)| (outcome-free; Z=instrument strength, "
          f"W=coupling to U under W1), reject if |corr(.,Y|X,A)| > {args.z2_max} "
          f"or prevalence < {args.min_prevalence}")

    for role, n_take in (("W", args.n_w), ("Z", args.n_z)):
        print("\n" + "=" * 118)
        print(f"{role} CANDIDATES  (ranked by |corr(.,A|X)|; rejection uses the pre-stated threshold)")
        print("=" * 118)
        print(res["tables"][role].to_string(index=False))
        print(f"\n  -> {role} = {out[role]}")
        if len(out[role]) < n_take:
            print(f"  !! only {len(out[role])} of {n_take} survived."
                  + (" Completeness (dim Z >= dim W) may fail." if role == "Z" else ""))

    resp = res["survey_coverage"]
    if resp == resp:
        print(f"\nsurvey response coverage: {100*resp:.1f}% of the cohort answered at all.")
        picked = [c for c in out["Z"] if c.startswith(("insurance_", "language_", "education_"))]
        if picked and resp < 0.90:
            print(f"  !! {picked} are survey-derived and {100*(1-resp):.1f}% of the cohort did "
                  "not answer. A 0 there means 'no OR did not answer'. The misclassification is "
                  "non-differential, so it ATTENUATES rather than fabricates -- but a "
                  "responders-only re-run is a required sensitivity analysis.")

    nz, nw = len(out["Z"]), len(out["W"])
    print("\n" + "=" * 118)
    print(f"COMPLETENESS: dim(Z)={nz} vs dim(W)={nw} -> "
          + ("OK" if nz >= nw else "FAILS -- drop a W or find another Z"))
    if args.emit:
        print("\n# paste into the TrackConfig")
        print("        w_cols=(" + ", ".join(f'"{c}"' for c in out["W"]) + "),")
        print("        z_cols=(" + ", ".join(f'"{c}"' for c in out["Z"]) + "),")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
