#!/usr/bin/env python3
"""Reviewer-facing descriptive tables for one track's cohort.

Six tables a referee asks for and could not previously be answered from an export:

  1 inhibitor_composition.csv   substrate / inhibitor / N / %   -- what ACTUALLY drove it
  2 drug_pair_counts.csv        substrate x inhibitor counts
  3 drug_classification_qa.csv  how each drug is classified, per track, and what is NOT
                                in the exposure at all (cimetidine, modafinil, ...)
  4 endpoint_components.csv     per-component event counts for a composite endpoint
  5 cohort_sizes.csv            exposed / comparator / horizon-specific events
  6 mg_testing_intensity.csv    magnesium surveillance (PPI track only)

Tables 1, 2, 4 and 6 need the columns the cohort SQL emits from this branch
(`inh_*`, `ade_cmp_*_day`, `mg_test_*`). Run against a cohort extracted with the
current builder; an older extract is reported as unavailable rather than guessed at.

EGRESS: aggregates only, no person_id. `--min-cell N` blanks any count below N
(the All of Us policy forbids counts of 1 to 20, so use --min-cell 21). Percentages are
suppressed with their count.

USAGE
  python pipeline/descriptive_tables.py --track ppi_c19i_hypomg \
      --cohort aou_cohorts_v2/ppi_c19i_hypomg/cohort_model_input.csv \
      --out-dir runs/ppi_c19i_hypomg/descriptive --min-cell 21
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import tracks as dt                                        # noqa: E402
import run_track as rt                                           # noqa: E402

# Drugs a pharmacologist reviewer will expect to see and that are deliberately NOT in any
# exposure, with the reason. Without this the absence reads as an oversight.
NOT_IN_EXPOSURE = {
    "cimetidine": "not on the FDA CYP2C19 inhibitor table this list is derived from "
                  "(CYP2C19_POTENCY); a historical in-vitro inhibitor, not an FDA-indexed one",
    "modafinil": "same -- absent from CYP2C19_POTENCY",
    "ketoconazole": "CYP3A4 perpetrator; not a CYP2C19 index inhibitor",
    "efavirenz": "CYP2C19 inducer, not an inhibitor -- opposite direction",
}


def _suppress(v, n, min_cell):
    """Blank a value whose own count is below the egress floor.

    A count of exactly ZERO is kept. Zero discloses nothing about any individual, and
    blanking it reads as "not reported" when the fact is "did not happen" -- which is
    precisely the number a reviewer is looking for in a component table.
    """
    if min_cell <= 0 or n is None or (isinstance(n, float) and not np.isfinite(n)):
        return v
    n = int(n)
    return pd.NA if 0 < n < min_cell else v


def table_inhibitor_composition(df, cfg_b, min_cell):
    inh = [(d, f"inh_{dt._col_id(d)}") for d in cfg_b["inhibitors"]]
    have = [(d, c) for d, c in inh if c in df.columns]
    if not have:
        return None, "cohort has no inh_* columns (extracted before per-inhibitor flags)"
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    n_treated = int((A == 1).sum())
    pot = dt.CYP2C19_POTENCY
    rows = []
    for d, c in have:
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(float)
        n = int(((v == 1) & (A == 1)).sum())
        rows.append({
            "substrate_set": "|".join(cfg_b["substrate"]),
            "inhibitor": d,
            "fda_potency_tier": pot.get(d, "not_in_fda_table"),
            "n_exposed_with_this_inhibitor": _suppress(n, n, min_cell),
            "pct_of_exposed_arm": (pd.NA if (min_cell > 0 and 0 < n < min_cell)
                                   else round(100 * n / max(n_treated, 1), 2)),
        })
    out = pd.DataFrame(rows).sort_values("inhibitor")
    # A treated patient can have more than one inhibitor, so the column does not sum to
    # n_treated. Stated in the table rather than left for the reader to discover.
    out.attrs["note"] = (f"exposed arm N = {n_treated}; a patient may contribute to more "
                         f"than one row (co-prescription of two inhibitors)")
    return out, None


def table_drug_pairs(df, cfg_b, min_cell):
    subs = [(d, f"substrate_{d}") for d in cfg_b["substrate"]]
    inh = [(d, f"inh_{dt._col_id(d)}") for d in cfg_b["inhibitors"]]
    subs = [(d, c) for d, c in subs if c in df.columns]
    inh = [(d, c) for d, c in inh if c in df.columns]
    if not subs or not inh:
        return None, "cohort lacks substrate_* or inh_* columns"
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    ev = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float)
    rows = []
    for sd, sc in subs:
        sv = pd.to_numeric(df[sc], errors="coerce").fillna(0).to_numpy(float)
        for idr, ic in inh:
            iv = pd.to_numeric(df[ic], errors="coerce").fillna(0).to_numpy(float)
            m = (sv == 1) & (iv == 1) & (A == 1)
            n = int(m.sum())
            nev = int(ev[m].sum())
            rows.append({"substrate": sd, "inhibitor": idr,
                         "n_pairs": _suppress(n, n, min_cell),
                         "n_events": _suppress(nev, nev, min_cell)})
    return pd.DataFrame(rows).sort_values(["substrate", "inhibitor"]), None


def table_classification_qa(track_keys):
    """How every drug is classified, per track -- including the same drug in OPPOSITE roles."""
    rows = []
    for tk in track_keys:
        b = dt.CANDIDATES[tk]
        for d in sorted(set(b["substrate"]) | set(b["inhibitors"])):
            roles = []
            if d in b["substrate"]:
                roles.append("substrate")
            if d in b["inhibitors"]:
                roles.append("inhibitor")
            rows.append({"drug": d, "track": tk, "role": "+".join(roles),
                         "fda_potency_tier": dt.CYP2C19_POTENCY.get(d, "not_in_fda_table"),
                         "in_exposure_definition": "inhibitor" in roles,
                         "note": ""})
    # the same drug in opposite roles across tracks -- the single most confusing fact here
    per_drug: dict[str, set[str]] = {}
    for r in rows:
        per_drug.setdefault(r["drug"], set()).add(r["role"])
    for r in rows:
        if per_drug[r["drug"]] == {"substrate", "inhibitor"}:
            r["note"] = ("SAME DRUG, OPPOSITE ROLES across tracks -- substrate on one, "
                         "inhibitor on another")
    for d, why in NOT_IN_EXPOSURE.items():
        rows.append({"drug": d, "track": "(none)", "role": "not used",
                     "fda_potency_tier": dt.CYP2C19_POTENCY.get(d, "not_in_fda_table"),
                     "in_exposure_definition": False, "note": why})
    return pd.DataFrame(rows).sort_values(["drug", "track"]), None


def table_endpoint_components(df, track, cfg_b, horizon, min_cell):
    comps = list((cfg_b.get("ade_components") or {}).keys())
    if not comps:
        return None, "track declares no ade_components (single-term endpoint)"
    cols = {c: f"ade_cmp_{c}_day" for c in comps}
    missing = [c for c, col in cols.items() if col not in df.columns]
    if missing:
        return None, f"cohort lacks ade_cmp_*_day column(s) for {missing}"
    ev = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float)
    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(float)
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    rows = []
    for c, col in cols.items():
        day = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        in_win = np.isfinite(day) & (day > 0) & (day <= t)
        defining = in_win & (ev == 1) & np.isclose(day, t, equal_nan=False)
        n_any = int((in_win & (ev == 1)).sum())
        n_def = int(defining.sum())
        n_def_exp = int((defining & (A == 1)).sum())
        rows.append({
            "component": c,
            "n_events_defining": _suppress(n_def, n_def, min_cell),
            "n_events_any_in_window": _suppress(n_any, n_any, min_cell),
            "n_defining_exposed_arm": _suppress(n_def_exp, n_def_exp, min_cell),
            "pct_of_defining_events": pd.NA,
        })
    tot_def = sum(int(r["n_events_defining"]) for r in rows
                  if not pd.isna(r["n_events_defining"]))
    for r in rows:
        if not pd.isna(r["n_events_defining"]) and tot_def:
            r["pct_of_defining_events"] = round(100 * int(r["n_events_defining"]) / tot_def, 2)
    out = pd.DataFrame(rows).sort_values("component")
    # INVARIANTS. The components are declared to partition the composite exactly, so the
    # earliest component day must BE the event time on an event row, and no component may
    # fall inside the window of a censored row. Either failing means the decomposition and
    # the endpoint disagree, and the table would mislead.
    days = np.vstack([pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                      for c in cols.values()])
    # A row with no component at all is an all-NaN column here, which is the normal case
    # for a censored patient -- so the reduction is done by hand rather than with nanmin,
    # whose All-NaN warning would be printed for most of the cohort.
    pos = np.where(days > 0, days, np.inf)
    earliest = pos.min(axis=0)
    earliest = np.where(np.isfinite(earliest), earliest, np.nan)
    ev1 = ev == 1
    bad_evt = int(np.sum(ev1 & ~np.isclose(np.nan_to_num(earliest, nan=-1.0),
                                           np.nan_to_num(t, nan=-2.0))))
    bad_cens = int(np.sum((~ev1) & np.isfinite(earliest) & (earliest > 0) & (earliest <= t)))
    out.attrs["qa"] = {
        "n_event_rows": int(ev1.sum()),
        "event_rows_where_earliest_component_day_ne_time": bad_evt,
        "censored_rows_with_a_component_inside_the_window": bad_cens,
        "total_defining_events": tot_def,
        "horizon_days": float(horizon),
    }
    return out, None


def table_cohort_sizes(df, track, horizon, min_cell):
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    ev = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float)
    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(float)
    in_h = np.isfinite(t) & (t <= float(horizon))
    rows = []
    for arm, m in (("exposed (A=1)", A == 1), ("comparator (A=0)", A == 0), ("total", A >= 0)):
        n = int(m.sum())
        nev = int(ev[m].sum())
        nev_h = int(((ev == 1) & in_h & m).sum())
        rows.append({
            "track": track, "horizon_days": float(horizon), "arm": arm,
            "n": _suppress(n, n, min_cell),
            "n_events": _suppress(nev, nev, min_cell),
            "n_events_within_horizon": _suppress(nev_h, nev_h, min_cell),
            "median_followup_days": (pd.NA if (min_cell > 0 and 0 < n < min_cell) or n == 0
                                     else round(float(np.nanmedian(t[m])), 1)),
        })
    return pd.DataFrame(rows), None


def table_mg_testing(df, cfg_b, min_cell):
    want = [c["n"] for c in cfg_b.get("desc", []) if c["t"] == "labcount"]
    cols = [c for c in want if c in df.columns] + [f"{c}_any" for c in want
                                                  if f"{c}_any" in df.columns]
    if not cols:
        return None, "track declares no labcount desc columns, or the cohort lacks them"
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    rows = []
    for col in sorted(cols):
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        for arm, m in (("exposed (A=1)", A == 1), ("comparator (A=0)", A == 0),
                       ("total", A >= 0)):
            n = int(m.sum())
            rows.append({
                "measure": col, "arm": arm,
                "n": _suppress(n, n, min_cell),
                "mean": (pd.NA if (min_cell > 0 and n < min_cell) or n == 0
                         else round(float(np.nanmean(v[m])), 4)),
                "median": (pd.NA if (min_cell > 0 and n < min_cell) or n == 0
                           else round(float(np.nanmedian(v[m])), 4)),
                "pct_nonzero": (pd.NA if (min_cell > 0 and n < min_cell) or n == 0
                                else round(100 * float(np.nanmean(v[m] > 0)), 2)),
            })
    out = pd.DataFrame(rows)
    out.attrs["note"] = (
        "PRE-index measures are safe to adjust for (--extra-x-cols). The POST-index count "
        "is DESCRIPTIVE ONLY: it is caused by the exposure and can be caused by the outcome, "
        "so adjusting for it conditions on a mediator and a collider at once. Use it for the "
        "restrict-to-tested sensitivity (--restrict) instead.")
    return out, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, choices=sorted(rt.TRACKS))
    ap.add_argument("--cohort", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--min-cell", type=int, default=20,
                    help="egress floor; counts below this are blanked (default 20)")
    ap.add_argument("--qa-tracks", default="ssri_c19i_qt,diaz_c19i_sed,ppi_c19i_hypomg",
                    help="tracks to include in the classification QA table")
    a = ap.parse_args(argv)

    cfg = rt.TRACKS[a.track]
    lk = getattr(cfg, "legacy_key", "") or a.track
    b = dt.CANDIDATES[lk]
    df = pd.read_csv(a.cohort, low_memory=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    qa_keys = [getattr(rt.TRACKS[k], "legacy_key", "") or k
               for k in (t.strip() for t in a.qa_tracks.split(",")) if k in rt.TRACKS]

    built: dict[str, str] = {}
    skipped: dict[str, str] = {}
    notes: dict[str, object] = {}
    jobs = [
        ("inhibitor_composition", lambda: table_inhibitor_composition(df, b, a.min_cell)),
        ("drug_pair_counts", lambda: table_drug_pairs(df, b, a.min_cell)),
        ("drug_classification_qa", lambda: table_classification_qa(qa_keys)),
        ("endpoint_components",
         lambda: table_endpoint_components(df, a.track, b, cfg.horizon, a.min_cell)),
        ("cohort_sizes", lambda: table_cohort_sizes(df, a.track, cfg.horizon, a.min_cell)),
        ("mg_testing_intensity", lambda: table_mg_testing(df, b, a.min_cell)),
    ]
    for name, fn in jobs:
        tbl, why = fn()
        if tbl is None:
            skipped[name] = why
            print(f"  SKIP  {name}: {why}")
            continue
        dest = a.out_dir / f"{name}.csv"
        tbl.to_csv(dest, index=False)
        built[name] = str(dest)
        for k in ("note", "qa"):
            if k in tbl.attrs:
                notes[f"{name}.{k}"] = tbl.attrs[k]
        print(f"  WROTE {name}: {len(tbl)} rows -> {dest}")

    meta = {"track": a.track, "legacy_key": lk, "cohort": str(a.cohort),
            "n_rows": int(len(df)), "horizon_days": float(cfg.horizon),
            "min_cell": int(a.min_cell), "built": built, "skipped": skipped,
            "notes": notes}
    (a.out_dir / "descriptive_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nwrote {a.out_dir/'descriptive_meta.json'}")
    if skipped:
        print("\nSKIPPED tables are missing COHORT COLUMNS, not data: re-extract with the "
              "current builder (inh_*, ade_cmp_*_day, mg_test_*).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
