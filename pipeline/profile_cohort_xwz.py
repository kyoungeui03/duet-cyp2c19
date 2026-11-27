#!/usr/bin/env python3
"""Profile a cohort's X / W / Z columns and say which proxies are usable.

WHY. A proximal estimate is only as good as W and Z, and both fail SILENTLY. The AoU
clopidogrel cohort is the worked example: `hemoglobin_baseline` came back with a median
of 111, a maximum of 10,000,000 and 17% of rows sitting on the literal value 1.0, and
nothing in the pipeline objected -- it just produced a plausible-looking number whose
bootstrap was shifted 1.38 SE off its own point estimate.

This reports two things the existing checks do not.

DATA PATHOLOGY, per column. The COALESCE fill (`mode_frac` -- what share of rows share one
exact value), unit mixing (a positive variable whose log10 has two clusters a decade
apart is two units stacked), extreme tails, and constancy. A lab that is 20% fill is not
a measurement, it is partly an indicator of having been measured at all.

PROXIMAL SCREENS, per proxy. The exclusion restrictions are assumptions, but each one has
an observable consequence that can be checked:

    W is a negative-control OUTCOME:  W should be UNassociated with treatment given X
                                      (W1), and should NOT predict the outcome once X and
                                      A are conditioned on (a large partial association is
                                      a red flag for a direct W->Y path, i.e. W3 failing).
                                      It SHOULD track the outcome marginally -- that is
                                      what makes it informative about the confounder.

    Z is a negative-control EXPOSURE: Z SHOULD be associated with treatment given X (Z1 --
                                      a Z that is not is contributing nothing), and should
                                      NOT predict the outcome given X and A (Z2).

These are necessary conditions, not proofs: passing does not establish the restriction,
it only means the data does not contradict it. Failing is the informative direction.

USAGE
    python pipeline/profile_cohort_xwz.py --cohort aou_cohorts/clop_ppi_mace/cohort_model_input.csv \
        --track clop_ppi_mace
    python pipeline/profile_cohort_xwz.py --cohort ... --track ... --all-columns   # rank every
        column in the file as a W/Z candidate, not just the declared ones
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

# Physiological ranges for the analytes this repo puts in W or X. Used only to LABEL a
# column as out-of-range -- nothing is modified here. Ranges are deliberately generous
# (roughly the widest value a real, very sick patient could produce) so that anything
# flagged is a data problem rather than a sick patient. `_log` columns are compared after
# inverting log1p.
PLAUSIBLE = {
    "hemoglobin": (3.0, 25.0, "g/dL"),
    "platelet": (5.0, 1500.0, "10^9/L"),
    "creatinine": (0.1, 25.0, "mg/dL"),
    "ldl": (10.0, 500.0, "mg/dL"),
    "albumin": (0.5, 7.0, "g/dL"),
    "magnesium": (0.5, 6.0, "mg/dL"),
    "potassium": (1.5, 9.0, "mmol/L"),
    "calcium": (4.0, 16.0, "mg/dL"),
    "egfr": (1.0, 200.0, "mL/min/1.73m2"),
    "alt": (1.0, 3000.0, "U/L"),
    "ast": (1.0, 3000.0, "U/L"),
    "bmi": (10.0, 90.0, "kg/m2"),
    "glucose": (20.0, 1500.0, "mg/dL"),
    "sodium": (100.0, 180.0, "mmol/L"),
}

# Where the COHORT MEDIAN should land for each analyte. This is the check that catches a
# concept regex pulling the wrong measurement, which the per-value range above cannot:
# `platelet` also matches "platelet mean volume", whose values (~11 fL) sit comfortably
# inside a platelet-count range of 5-1500, so only the median gives it away. A whole
# cohort cannot have a median platelet count of 11.
TYPICAL_MEDIAN = {
    "hemoglobin": (10.5, 16.5), "platelet": (150.0, 330.0), "creatinine": (0.6, 1.6),
    "ldl": (50.0, 160.0), "albumin": (3.0, 4.8), "magnesium": (1.6, 2.4),
    "potassium": (3.4, 5.1), "calcium": (8.3, 10.6), "egfr": (45.0, 115.0),
    "alt": (8.0, 60.0), "ast": (8.0, 60.0), "bmi": (22.0, 36.0),
    "glucose": (75.0, 145.0), "sodium": (134.0, 145.0),
}


def _analyte(col: str) -> tuple[str, tuple[float, float, str]] | tuple[None, None]:
    low = col.lower()
    for token, rng in PLAUSIBLE.items():
        if token in low:
            return token, rng
    return None, None


def _is_binary(s: pd.Series) -> bool:
    u = pd.unique(s.dropna())
    return len(u) <= 2 and set(np.round(u.astype(float), 6)) <= {0.0, 1.0}


def _unit_clusters(v: np.ndarray) -> int:
    """Count clusters of a positive variable on a log10 scale.

    Two clusters about a decade apart is the signature of two units stacked in one column
    (haemoglobin in g/dL at ~13 and in g/L at ~130). Bins of a quarter decade; a cluster
    has to hold at least 5% of the rows to count, and clusters have to be separated by an
    empty stretch of at least half a decade so ordinary spread is not split in two.
    """
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 50:
        return 1
    lg = np.log10(v)
    lo, hi = np.floor(lg.min() * 4) / 4, np.ceil(lg.max() * 4) / 4
    if hi - lo < 0.5:
        return 1
    edges = np.arange(lo, hi + 0.25, 0.25)
    counts, _ = np.histogram(lg, bins=edges)
    occupied = counts >= max(0.05 * v.size, 10)
    clusters, gap, started = 0, 0, False
    for occ in occupied:
        if occ:
            if not started or gap >= 2:      # >=2 empty quarter-decades = a real gap
                clusters += 1
            started, gap = True, 0
        elif started:
            gap += 1
    return max(clusters, 1)


def describe(s: pd.Series, col: str) -> dict:
    v = pd.to_numeric(s, errors="coerce")
    out: dict = {"column": col, "n": int(v.notna().sum()),
                 "n_unique": int(v.nunique(dropna=True)),
                 "pct_missing": round(100 * float(v.isna().mean()), 2)}
    x = v.dropna().to_numpy(float)
    if x.size == 0:
        out["verdict"] = "EMPTY"
        return out
    vals, cnts = np.unique(x, return_counts=True)
    mode = float(vals[cnts.argmax()])
    out["mode"] = round(mode, 4)
    out["mode_pct"] = round(100 * float(cnts.max() / x.size), 1)
    for q, name in ((0, "min"), (1, "p1"), (25, "p25"), (50, "med"), (75, "p75"),
                    (99, "p99"), (100, "max")):
        out[name] = round(float(np.percentile(x, q)), 4)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) or float(np.std(x)) or 1.0
    rz = np.abs(x - med) / (1.4826 * mad)
    out["n_rz_gt8"] = int((rz > 8).sum())
    out["binary"] = _is_binary(v)

    flags = []
    if out["n_unique"] <= 1:
        flags.append("CONSTANT")
    elif out["n_unique"] == 2 and out["mode_pct"] > 99:
        flags.append("NEAR-CONSTANT")
    if not out["binary"]:
        # A fill value is one exact number shared by many rows. Genuine continuous
        # measurements do not pile up on a single float.
        if out["mode_pct"] >= 10:
            flags.append(f"FILL-DOMINATED({out['mode_pct']:.0f}%@{mode:g})")
        token, rng = _analyte(col)
        if token:
            lo, hi, unit = rng
            raw = np.expm1(x) if col.lower().endswith("_log") else x
            # Judge the centre on the rows that are NOT the fill value: a column that is
            # 36% fill has a median dragged toward the fill, and we want to know whether
            # the MEASURED values are the right analyte in the right unit.
            meas = raw[~np.isclose(x, mode)] if out["mode_pct"] >= 10 else raw
            med_meas = float(np.median(meas)) if meas.size else float("nan")
            out["med_measured"] = round(med_meas, 4)
            m_lo, m_hi = TYPICAL_MEDIAN.get(token, (None, None))
            if m_lo is not None and np.isfinite(med_meas) and not (m_lo <= med_meas <= m_hi):
                factor = med_meas / m_hi if med_meas > m_hi else m_lo / max(med_meas, 1e-9)
                flags.append(
                    f"WRONG-ANALYTE-OR-UNIT(measured median {med_meas:g}, expected "
                    f"{m_lo}-{m_hi} {unit}, off by ~{factor:.0f}x)")
            frac_out = float(((raw < lo) | (raw > hi)).mean())
            if frac_out > 0.01:
                flags.append(f"OUT-OF-RANGE({100*frac_out:.1f}% outside {lo}-{hi} {unit})")
            if _unit_clusters(raw) > 1:
                flags.append("UNIT-MIXED")
        if out["p99"] > 0 and out["max"] > 50 * abs(out["p99"]):
            flags.append("EXTREME-TAIL")
    out["verdict"] = " ".join(flags) if flags else "ok"
    return out
