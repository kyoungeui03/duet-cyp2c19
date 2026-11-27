#!/usr/bin/env python3
"""Rebuild a track's report from bootstrap replicate checkpoints alone.

WHY THIS EXISTS. run_track writes its tables only after EVERY declared scale finishes, so
a run that completes RMST and then dies in survival.probability leaves 250 perfectly good
replicates on disk and no report at all. A run killed after its first scale finished leaves
every replicate of that scale on disk. The replicates are the expensive part -- one full NC-CSF refit each -- so
throwing them away to re-run would be wasteful.

This reads `<scale>/bootstrap/rep_*.csv` plus `<scale>/tau_point.csv` and produces the same
headline / subgroup / 2x2 tables the pipeline would have written, by calling
run_track.cell_report ITSELF rather than reimplementing the arithmetic. That matters: the
percentile-vs-BCa choice, the p_norm primary, the FDR families and the delta-vs-marginal
machinery all live in that function, and a second implementation would drift from it.

The only thing it cannot recover is a scale with no replicates -- an absent survprob stays
absent rather than being silently filled with RMST.

Usage
    python pipeline/aggregate_from_reps.py --track ppi_c19i_hypomg --horizon 90 \
        --run-dir runs/ppi_c19i_hypomg/primary --out-dir runs/ppi_c19i_hypomg/primary \
        --cohort aou_cohorts_v2/ppi_c19i_hypomg__pre_index/cohort_model_input.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for p in (str(_HERE), str(_HERE.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

LOGGER = logging.getLogger("duet.aggregate_reps")

SCALE_DIRS = {"RMST": "RMST", "survival.probability": "survival_probability"}


def load_scale(run_dir: Path, scale_dir: str, cohort: pd.DataFrame
               ) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (tau_boot [B x n], tau_point [n]) aligned to `cohort` row order, or None."""
    sd = run_dir / scale_dir
    pt_path = sd / "tau_point.csv"
    reps = sorted((sd / "bootstrap").glob("rep_*.csv"))
    if not pt_path.exists() or not reps:
        return None

    pt = pd.read_csv(pt_path)
    val_col = [c for c in pt.columns if c != "person_id"][0]
    # Align on person_id rather than assuming row order. The replicate writer and the cohort
    # CSV are produced by different code paths, and a silent misalignment here would attach
    # every patient's tau to the wrong covariates -- which no downstream check would catch.
    order = cohort["person_id"].to_numpy()
    pt_map = pt.set_index("person_id")[val_col]
    missing = int(pd.Index(order).difference(pt_map.index).size)
    if missing:
        raise SystemExit(f"{pt_path}: {missing} cohort person_id(s) absent from tau_point; "
                         f"the replicate set does not match this cohort")
    tau_point = pt_map.reindex(order).to_numpy(dtype=float)

    mat = np.empty((len(reps), len(order)), dtype=float)
    for i, f in enumerate(reps):
        d = pd.read_csv(f)
        vc = [c for c in d.columns if c != "person_id"][0]
        mat[i] = d.set_index("person_id")[vc].reindex(order).to_numpy(dtype=float)
    LOGGER.info("  %-22s %d replicates x %d patients", scale_dir, len(reps), len(order))
    return mat, tau_point


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True,
                    help="directory holding RMST/ and/or survival_probability/")
    ap.add_argument("--track", required=True)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--horizon", type=float, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import run_track as rt

    cfg = rt.TRACKS[a.track]
    cohort = pd.read_csv(a.cohort)
    out_dir = a.out_dir or a.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("[%s] h=%g  cohort n=%d", a.track, a.horizon, len(cohort))
    boot: dict[str, np.ndarray] = {}
    point: dict[str, np.ndarray] = {}
    for scale, sdir in SCALE_DIRS.items():
        got = load_scale(a.run_dir, sdir, cohort)
        if got is None:
            LOGGER.warning("  %-22s ABSENT -- reported tables will omit this scale", sdir)
            continue
        boot[scale], point[scale] = got
    if not boot:
        raise SystemExit(f"no replicates under {a.run_dir}")

    dfs = {s: cohort for s in boot}
    n = len(cohort)
    A = cohort["A"].to_numpy(dtype=float)

    # Marginal first: every subgroup row is differenced against it, so it has to be computed
    # from the SAME replicates rather than read from a previous run.
    marg_reps: dict[tuple[str, str], np.ndarray] = {}
    marg_point: dict[tuple[str, str], float] = {}
    for scale, tb in boot.items():
        marg_reps[(scale, "CATE")] = tb.mean(axis=1)
        marg_point[(scale, "CATE")] = float(point[scale].mean())
        t = A == 1
        marg_reps[(scale, "CATT")] = tb[:, t].mean(axis=1)
        marg_point[(scale, "CATT")] = float(point[scale][t].mean())

    rows: list[dict] = []
    rows += rt.cell_report(boot, dfs, np.ones(n, dtype=bool), label="marginal",
                           marginal_reps=None, horizon=a.horizon, point=point,
                           marginal_point=None)

    at_risk = None
    if cfg.at_risk_col and cfg.at_risk_col in cohort.columns:
        at_risk = cohort[cfg.at_risk_col].to_numpy(dtype=float)
        for lbl, m in (("at_risk", at_risk == 1), ("reference", at_risk == 0)):
            rows += rt.cell_report(boot, dfs, m, label=f"gene:{lbl}",
                                   marginal_reps=marg_reps, horizon=a.horizon,
                                   point=point, marginal_point=marg_point)

    axes: list[tuple[str, np.ndarray]] = []
    for spec in cfg.context_cols:
        lab, m, reason = rt.derive_context_axis(cohort, spec)
        if m is None:
            LOGGER.warning("  axis %-26s skipped (%s)", spec, reason)
            continue
        axes.append((lab, m))
        for suffix, mm in ((f"ctx:{lab}+", m), (f"ctx:{lab}-", ~m)):
            rows += rt.cell_report(boot, dfs, mm, label=suffix,
                                   marginal_reps=marg_reps, horizon=a.horizon,
                                   point=point, marginal_point=marg_point)

    cells: list[dict] = []
    if at_risk is not None:
        for lab, m in axes:
            for g, gm in (("g1", at_risk == 1), ("g0", at_risk == 0)):
                for c, cm in (("+", m), ("-", ~m)):
                    r = rt.cell_report(boot, dfs, gm & cm, label=f"{g}_{lab}{c}",
                                       marginal_reps=marg_reps, horizon=a.horizon,
                                       point=point, marginal_point=marg_point)
                    for row in r:
                        row["context"] = lab
                    cells += r

    head = pd.DataFrame([r for r in rows if r.get("subgroup") == "marginal"] or rows[:8])
    sub = pd.DataFrame([r for r in rows if r.get("subgroup") != "marginal"])
    for df, name in ((pd.DataFrame(rows), "all_rows.csv"), (head, "headline_estimands.csv"),
                     (sub, "subgroup_cate.csv"), (pd.DataFrame(cells), "cells_2x2.csv")):
        if len(df):
            df.to_csv(out_dir / name, index=False)
            LOGGER.info("  wrote %-24s %d rows", name, len(df))
    LOGGER.info("[%s] REBUILT FROM REPLICATES -- scales present: %s",
                a.track, ", ".join(boot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
