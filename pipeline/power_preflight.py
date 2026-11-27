#!/usr/bin/env python3
"""Power preflight for DDGI / NC-CSF experiments.

Run this BEFORE committing to an expensive NC-CSF AoU (re-)run to decide
whether a cohort/cell has enough statistical power to detect the effect of
interest --- i.e. whether the experiment is worth running at all.

Survival/time-to-event power is driven by the NUMBER OF EVENTS and the
treated proportion p, via the Schoenfeld (1983) log-rank/Cox formula:

    events_required  =  (z_{1-a/2} + z_{1-b})^2 / [ p(1-p) (ln HR)^2 ]
    power_achieved   =  Phi( sqrt(D * p(1-p)) * |ln HR| - z_{1-a/2} )
    MDES (min HR)    =  exp( (z_{1-a/2} + z_{1-b}) / sqrt(D * p(1-p)) )

NOTE: This is an analytic proxy on the hazard-ratio scale. NC-CSF targets an
RMST CATE, so for the rigorous version use simulation-based power on the
synthetic DGP. This preflight is the fast
"is it even worth running?" gate.

Usage
-----
# Batch: judge every cohort in a summary CSV (n, n_treated, n_events columns)
python pipeline/power_preflight.py --master aou_extracts/_master_headline_index.csv

# Single cell (e.g. a planned BioVU replication cell)
python pipeline/power_preflight.py --n 8051 --n-treated 374 --n-events 120 --target-hr 1.5
"""
import argparse
import math
from scipy.stats import norm

try:
    import pandas as pd
except Exception:
    pd = None


def power_stats(n_events, n_treated, n_total, target_hr=1.3, power=0.80, alpha=0.05):
    za = norm.ppf(1 - alpha / 2.0)
    zb = norm.ppf(power)
    p = (n_treated / n_total) if n_total else float("nan")
    pq = p * (1 - p) if (p == p) else float("nan")  # nan-safe
    res = {"p_treated": p, "events_required": float("nan"),
           "power_at_target": float("nan"), "mdes_hr": float("nan")}
    if not (pq and pq > 0 and n_events and n_events > 0):
        return res
    if target_hr and target_hr != 1.0:
        loghr = abs(math.log(target_hr))
        res["events_required"] = (za + zb) ** 2 / (pq * loghr ** 2)
        zb_ach = math.sqrt(n_events * pq) * loghr - za
        res["power_at_target"] = float(norm.cdf(zb_ach))
    res["mdes_hr"] = math.exp((za + zb) / math.sqrt(n_events * pq))
    return res
