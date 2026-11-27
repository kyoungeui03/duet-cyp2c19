#!/usr/bin/env python3
"""Intention-to-treat follow-up, and composite endpoints with a component removed.

Both were requested in a co-author robustness review, and both are derivable from the
extract already on disk -- no re-extraction, on either site:

  * follow every patient to the fixed evaluation horizon, whenever drug use ended
    (intention-to-treat), and
  * in the QT cohort, remove syncope from the composite outcome, under intention-to-treat
    follow-up.

WHY THEY ARE DERIVABLE. `ade_component_first` in the cohort SQL bounds the component search
only below (`condition_start_date > index_date`), so each component's first day is recorded
over UNBOUNDED follow-up -- including after `time` and after the horizon. `hard_stop_day`
is emitted as LEAST(horizon cap, death, observation end). Between them the endpoint can be
rebuilt at a different follow-up rule without going back to BigQuery.

WHY DROPPING A COMPONENT REQUIRES ITT. The as-treated rule stops follow-up at the end of the
per-patient exposure window, and that stop is NOT emitted: on a censored row it equals
`time`, but on an event row `time` is the event day and the stop is unobserved. Dropping
syncope from the composite would therefore have to censor those patients at their syncope
date -- censoring on an event that is itself associated with arrhythmia, which is dependent
censoring and a reviewer would be right to reject it. Under ITT the stop is `hard_stop_day`,
which IS emitted, so the patient is simply followed on and the remaining components are
looked for after the dropped event. That is also the pairing the review specified.

WHAT IS VERIFIED BEFORE ANY REBUILD. The composite must be exhausted by its declared
components, or rebuilding it silently drops events that belong to the regex but to no named
component. On an event row the earliest component day must equal `time`. This is checked and
the rebuild REFUSES when it does not hold, rather than returning a smaller endpoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class EndpointVariantUnavailable(RuntimeError):
    """The requested endpoint variant cannot be built from this extract."""


FOLLOWUP_RULES = ("as_treated", "itt")


def _earliest(comp: np.ndarray, n: int) -> np.ndarray:
    """Row-wise first component day, NaN where a row has none.

    Via +inf rather than np.nanmin: a patient with no component at all is an all-NaN slice,
    which nanmin answers correctly but with a RuntimeWarning on every such row. In an
    enclave log that noise is what a real warning then hides behind.
    """
    if comp.size == 0:
        return np.full(n, np.nan)
    filled = np.where(np.isfinite(comp), comp, np.inf)
    first = filled.min(axis=1)
    return np.where(np.isfinite(first), first, np.nan)


def component_columns(df: pd.DataFrame) -> dict[str, str]:
    """``{component_name: column}`` for every ``ade_cmp_<name>_day`` in the extract."""
    out = {}
    for c in df.columns:
        if c.startswith("ade_cmp_") and c.endswith("_day"):
            out[c[len("ade_cmp_"):-len("_day")]] = c
    return out


def reconcile(df: pd.DataFrame, *, tol_frac: float = 0.02) -> dict:
    """Check that the declared components exhaust the composite endpoint.

    On an event row the earliest component day must equal `time`; on a censored row no
    component may fall inside the observed window. `tol_frac` is the share of event rows
    allowed to disagree before the rebuild is refused -- a few rows can legitimately differ
    when a code maps to the composite regex through a concept the component regexes split
    differently, but a large share means the components do not reconstruct the endpoint.
    """
    cols = component_columns(df)
    if not cols:
        raise EndpointVariantUnavailable(
            "this cohort emits no `ade_cmp_<name>_day` columns, so the endpoint cannot be "
            "rebuilt. It predates the component decomposition; re-extract.")
    ev = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float) == 1
    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(float)
    comp = df[list(cols.values())].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    earliest = _earliest(comp, len(df))

    n_ev = int(ev.sum())
    agree = int(np.sum(ev & np.isfinite(earliest) & np.isclose(earliest, t, atol=0.5)))
    missing = int(np.sum(ev & ~np.isfinite(earliest)))
    inside_censored = int(np.sum(~ev & np.isfinite(earliest) & (earliest <= t)))
    out = {
        "n_components": len(cols), "components": sorted(cols),
        "n_events": n_ev, "event_rows_reconciled": agree,
        "event_rows_with_no_component": missing,
        "censored_rows_with_component_inside_window": inside_censored,
        "reconciled_frac": (agree / n_ev) if n_ev else float("nan"),
    }
    if n_ev and (n_ev - agree) / n_ev > tol_frac:
        raise EndpointVariantUnavailable(
            f"the declared components do not reconstruct the composite: only {agree} of "
            f"{n_ev} event rows have their earliest component day equal to `time` "
            f"({missing} have no component at all). Rebuilding the endpoint from them "
            f"would silently drop events. Fix the component regexes before using a "
            f"variant endpoint.")
    return out


def redefine(df: pd.DataFrame, *, horizon: int, followup: str = "as_treated",
             drop_components: tuple[str, ...] = ()) -> tuple[pd.DataFrame, dict]:
    """Return ``(df, diagnostics)`` with `event`/`time` rebuilt under the requested rule."""
    if followup not in FOLLOWUP_RULES:
        raise EndpointVariantUnavailable(
            f"followup must be one of {FOLLOWUP_RULES}, got {followup!r}")
    drop = tuple(sorted(set(drop_components)))
    if not drop and followup == "as_treated":
        return df, {"followup": "as_treated", "dropped_components": [],
                    "rebuilt": False,
                    "note": "the published rule; nothing recomputed"}

    if drop and followup != "itt":
        raise EndpointVariantUnavailable(
            "dropping a component requires --followup itt. Under the as-treated rule the "
            "end of the exposure window is not emitted for event rows, so a patient whose "
            "only event was a dropped component could only be censored AT that event -- "
            "censoring on something associated with the outcome. Under ITT the stop is "
            "`hard_stop_day`, which is emitted, and the patient is simply followed on.")

    diag = {"followup": followup, "dropped_components": list(drop), "rebuilt": True}
    diag["reconciliation"] = reconcile(df)

    cols = component_columns(df)
    unknown = [c for c in drop if c not in cols]
    if unknown:
        raise EndpointVariantUnavailable(
            f"component(s) {unknown} are not emitted by this cohort; available: "
            f"{sorted(cols)}")
    keep = [c for c in cols if c not in drop]
    if not keep:
        raise EndpointVariantUnavailable(
            f"dropping {list(drop)} would leave no component in the endpoint")

    out = df.copy()
    n_before = len(out)
    ev_before = int(pd.to_numeric(out["event"], errors="coerce").fillna(0).sum())
    t_before = float(pd.to_numeric(out["time"], errors="coerce").mean())

    if followup == "itt":
        if "hard_stop_day" not in out.columns:
            raise EndpointVariantUnavailable(
                "ITT follow-up needs `hard_stop_day` (LEAST(horizon cap, death, "
                "observation end)) and this cohort does not emit it. It predates "
                "v2-hard-soft-stop; re-extract.")
        hs = pd.to_numeric(out["hard_stop_day"], errors="coerce").to_numpy(float)
        stop = np.minimum(np.where(np.isfinite(hs), hs, float(horizon)), float(horizon))
    else:                                                   # pragma: no cover - guarded above
        stop = pd.to_numeric(out["time"], errors="coerce").to_numpy(float)

    comp = out[[cols[c] for c in keep]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    first = _earliest(comp, len(out))
    with np.errstate(invalid="ignore"):
        is_event = np.isfinite(first) & (first <= stop) & (first > 0)
    new_time = np.where(is_event, first, stop)

    bad = ~np.isfinite(new_time) | (new_time <= 0)
    if bad.any():
        raise EndpointVariantUnavailable(
            f"{int(bad.sum())} row(s) ended with a non-positive or non-finite follow-up "
            f"time after rebuilding; the stop column is not usable for this variant.")

    out["event"] = is_event.astype(int)
    out["time"] = new_time
    diag.update({
        "n": n_before,
        "events_before": ev_before, "events_after": int(is_event.sum()),
        "mean_time_before": round(t_before, 3),
        "mean_time_after": round(float(new_time.mean()), 3),
        "kept_components": keep,
        "estimand_note": ("ITT follows every patient to LEAST(horizon, death, observation "
                          "end) regardless of when the drug was stopped; it answers a "
                          "different question from the as-treated rule and is reported "
                          "beside it, never instead of it"),
    })
    return out, diag
