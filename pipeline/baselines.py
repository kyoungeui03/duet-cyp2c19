"""External baselines for run_track, on the NC-CSF reporting contract.

Four baselines, chosen so the panel spans the space a reviewer will ask about:

  rgrf     R ``grf::causal_survival_forest`` with W and Z FOLDED INTO X as ordinary
           covariates -- not withheld. grf has no proxy mechanism, so every observed block
           becomes a feature (see DUETBaselineRGRF: `np.hstack([X, W, Z])`). This is the
           single most important comparison in the paper, and folding is what makes it
           sharp: the two arms see the SAME INFORMATION and the same forest architecture
           (n_estimators=500, min.node.size=20, matched to the NC-CSF final forest), so
           the only thing that differs is whether the proxies enter through the proximal
           bridge or as adjustment. A withheld-proxy arm would confound "the bridge" with
           "three extra covariates" and would be the weaker claim. Running the real R
           package rather than an internal port keeps it a faithful baseline.

           NOT BOOTSTRAPPED: each fit shells out to Rscript, so the interval is grf's own
           infinitesimal-jackknife AIPW interval and the ``uq`` column says so. Its
           construction is therefore not comparable to the bootstrap rows -- state that
           wherever the panel is plotted.
  aipw     Doubly robust, ignorability-only. The gap NC-CSF minus AIPW is the confounding
           the proxies removed.
  tmle     Same nuisances, targeted. Reported alongside AIPW because agreement between the
           two is evidence the gap is not an artefact of one estimator's fitting.
  ps_cox   Propensity-matched Cox. The design the clopidogrel-PPI literature treats as the
           reference: published meta-analyses report that the association survives in
           unmatched cohorts and vanishes under matching, so reproducing that contrast in
           our own data is a direct check on whether our estimate is the known artefact.

REPORTING CONTRACT. Every row carries the same columns as the NC-CSF headline so the two
can be concatenated. Interval construction is deliberately identical to NC-CSF's -- the same
bootstrap count, the same BCa, and the percentile interval alongside it -- because an
estimator comparison where the estimators get different interval machinery cannot separate
"different estimate" from "different uncertainty treatment".

SIGN. NC-CSF's ``survival.probability`` tau is S1-S0, so harm is NEGATIVE. AIPW and TMLE
return a RISK difference p1-p0, where harm is POSITIVE. They are negated here so a single
column reads one way throughout. ps_cox reports a hazard ratio, which cannot be put on that
scale without extra assumptions, so it is labelled ``hazard_ratio`` and left un-negated
(harm > 1).
"""
from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("baselines")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "pipeline"
for _p in (str(SCRIPTS_DIR), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASELINE_METHODS = ("aipw", "tmle", "ato")

COLUMNS = [
    "method", "scale", "estimand", "n", "n_ev", "n_treated",
    "point", "bs_mean", "ci_lo", "ci_hi", "pct_lo", "pct_hi",
    "n_reps", "risk0", "rr", "e_value", "e_value_ci", "excludes_zero", "uq", "note",
]


def _rt():
    """run_track's bca_ci / evalue_multi, so intervals and E-values match exactly."""
    import importlib
    return importlib.import_module("run_track")


# ---------------------------------------------------------------------------
# bootstrap driver
# ---------------------------------------------------------------------------
def _bootstrap(
    fn: Callable[[pd.DataFrame], float | None],
    df: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> tuple[float | None, np.ndarray]:
    """Point estimate on the full sample, plus ``n_boot`` row-resampled replicates.

    A replicate that raises is dropped rather than aborting the baseline: with rare
    outcomes some resamples have no events in an arm, and losing those is preferable to
    losing the estimator. The surviving count is reported so a thinned bootstrap is
    visible rather than silent.
    """
    point = fn(df)
    if point is None or not np.isfinite(point):
        return None, np.empty(0)
    rng = np.random.default_rng(seed)
    n = len(df)
    reps: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        try:
            v = fn(df.iloc[idx].reset_index(drop=True))
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            reps.append(float(v))
    return float(point), np.asarray(reps, dtype=float)


# tau on the survival-probability scale is S1(h) - S0(h), so it LIVES in [-1, 1]. A point
# sitting ON that bound is the estimator's own clip bound, not an effect. TMLE is the one
# that gets there: its clever covariate is A/e - (1-A)/(1-e), and with the propensity
# clipped at 0.02 the fluctuation step is multiplied by 1/0.02 = 50, so the logistic
# targeting saturates and the risk difference lands on exactly +/-1.
#
# In the rerun every saturated row came from a cohort with very poor overlap. Reported raw
# such a row reads as a 100-percentage-point effect, which is how a positivity failure gets
# mistaken for the largest finding in the table.
BOUNDED_SCALES = ("survival.probability",)
BOUNDARY_TOL = 0.99


def _row(
    method: str, scale: str, estimand: str, df: pd.DataFrame,
    point: float | None, reps: np.ndarray, *,
    risk0: float | None = None, note: str = "",
) -> dict[str, Any]:
    rt = _rt()
    n, n_ev, n_tx = len(df), int(df["event"].sum()), int(df["A"].sum())
    reps = np.asarray(reps, dtype=float)
    bounded = scale in BOUNDED_SCALES
    n_sat = int(np.sum(np.abs(reps) >= BOUNDARY_TOL)) if (bounded and reps.size) else 0
    at_bound = bool(bounded and point is not None and np.isfinite(point)
                    and abs(float(point)) >= BOUNDARY_TOL)
    if point is None or reps.size < 20 or at_bound:
        return dict(method=method, scale=scale, estimand=estimand, n=n, n_ev=n_ev,
                    n_treated=n_tx, point=(np.nan if at_bound else point),
                    bs_mean=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    pct_lo=np.nan, pct_hi=np.nan, n_reps=int(reps.size), risk0=risk0,
                    rr=np.nan, e_value=np.nan, e_value_ci=np.nan, excludes_zero=False,
                    uq="bca_bootstrap", n_boundary_reps=n_sat,
                    note=(note + "; " + ("NON-ESTIMABLE: |tau| reached the [-1, 1] bound "
                                         "of the scale, so the fit saturated (positivity) "
                                         "rather than measuring an effect" if at_bound
                                         else "too few usable replicates")).strip("; "))
    lo, hi = rt.bca_ci(reps, point)
    plo, phi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
    if n_sat:
        # A replicate at the bound is a saturated fit, not a draw from the sampling
        # distribution, and an interval built from a mixture of the two is not an interval.
        lo = hi = plo = phi = float("nan")
        note = (note + f"; {n_sat} of {reps.size} replicates saturated at the scale bound, "
                       "interval withheld").strip("; ")
    ev = evc = rr = np.nan
    # E-values are defined on the risk scale; only the survival-probability rows can carry
    # one, and only when the cell's untreated baseline risk is available -- and never off a
    # withheld interval.
    if (scale == "survival.probability" and risk0 is not None and np.isfinite(risk0)
            and risk0 > 0 and np.isfinite(lo) and np.isfinite(hi)):
        rep = rt.evalue_multi(point, lo, hi, float(risk0))
        ev, evc, rr = rep.get("e_value", np.nan), rep.get("e_value_ci", np.nan), rep.get("rr", np.nan)
    return dict(method=method, scale=scale, estimand=estimand, n=n, n_ev=n_ev, n_treated=n_tx,
                point=point, bs_mean=float(reps.mean()), ci_lo=lo, ci_hi=hi,
                pct_lo=plo, pct_hi=phi, n_reps=int(reps.size), risk0=risk0, rr=rr,
                e_value=ev, e_value_ci=evc,
                excludes_zero=bool(np.isfinite(lo) and np.isfinite(hi) and (hi < 0 or lo > 0)),
                uq="bca_bootstrap", n_boundary_reps=n_sat, note=note)


def _mat(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Numeric design matrix, median-filled. Missing columns are dropped loudly."""
    keep = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        LOGGER.warning("baselines: dropping %d absent covariate(s): %s", len(missing), missing)
    if not keep:
        return np.zeros((len(df), 1), dtype=float)
    M = df[keep].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return M.fillna(M.median()).fillna(0.0).to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# AIPW / TMLE
# ---------------------------------------------------------------------------
def _dr_rows(
    which: str, df: pd.DataFrame, x_cols: Sequence[str], horizon: float,
    *, n_boot: int, seed: int, risk0: float | None,
) -> list[dict[str, Any]]:
    import estimators as est

    ate_fn = {"aipw": est.aipw_risk_ate, "tmle": est.tmle_risk_ate}[which]
    att_fn = {"aipw": est.aipw_att_risk, "tmle": est.tmle_att_risk}[which]
    label = which.upper()

    def _make(fn):
        def _f(d: pd.DataFrame) -> float | None:
            X = _mat(d, x_cols)
            A = d["A"].to_numpy(dtype=float)
            if A.sum() < 5 or (1 - A).sum() < 5:
                return None
            out = fn(X, A, d["time"].to_numpy(dtype=float),
                     d["event"].to_numpy(dtype=float), horizon)
            # returned on the RISK scale (harm positive); negate onto S1-S0.
            return -float(out["risk_ate" if "risk_ate" in out else "risk_att"])
        return _f

    rows = []
    for estimand, fn in (("ATE", ate_fn), ("ATT", att_fn)):
        try:
            pt, reps = _bootstrap(_make(fn), df, n_boot=n_boot, seed=seed)
        except Exception as exc:  # noqa: BLE001 - one baseline must not sink the run
            LOGGER.warning("[%s/%s] failed: %s", label, estimand, exc)
            continue
        rows.append(_row(label, "survival.probability", estimand, df, pt, reps,
                         risk0=risk0, note="risk-scale estimator negated to S1-S0"))
    return rows


# ---------------------------------------------------------------------------
# ATO -- the overlap-weighted estimand, which is the one matched to NC-CSF
# ---------------------------------------------------------------------------
def _ato_rows(
    df: pd.DataFrame, x_cols: Sequence[str], horizon: float,
    *, n_boot: int, seed: int, risk0: float | None,
) -> list[dict[str, Any]]:
    """Overlap-weighted ATE (Li, Morgan & Zaslavsky) at the horizon.

    WHY THIS IS THE RIGHT COMPARATOR, AND THE IPW ATE IS NOT. NC-CSF does not identify the
    ATE. Prop. 3.3 gives tau^w(x) = E[(A-q)^2 tau | X=x] / E[(A-q)^2 | X=x], and Remark 3.4
    says in as many words that "the weighting is analogous to the OVERLAP WEIGHTING induced
    by an R-learner with omitted effect modifiers". So the conventional estimator that
    targets the same population is the overlap-weighted one, with w = 1-e for the treated
    and w = e for the controls -- not the IPW ATE, which targets the whole cohort including
    the region where no counterpart exists.

    This matters here more than it usually would: 26-94% of these patients sit at ps < 0.1
    or > 0.9. Against an IPW ATE the comparison is confounded by an estimand difference;
    against ATO it is not, and ATO is the estimand standard practice recommends when overlap
    is this poor, so the choice is defensible on its own terms rather than as a repair.

    The propensity model is `run_track._propensity_scores`, the SAME one the positivity
    report uses, so the weights here and the overlap figures quoted beside them cannot come
    from two different fits.
    """
    import estimators as est
    rt_mod = _rt()

    def _ato(d: pd.DataFrame) -> float | None:
        A = pd.to_numeric(d["A"], errors="coerce").to_numpy(dtype=float)
        if A.sum() < 5 or (1 - A).sum() < 5:
            return None
        cols = [c for c in x_cols if c in d.columns]
        _X, Aok, ps, ok = rt_mod._propensity_scores(d, cols, "A")
        # IPCW-weighted binary outcome by the horizon, on the same rows.
        Y, wc = est.ipcw_binary(
            pd.to_numeric(d["time"], errors="coerce").to_numpy(dtype=float)[ok],
            pd.to_numeric(d["event"], errors="coerce").to_numpy(dtype=float)[ok],
            float(horizon))
        Y = np.asarray(Y, dtype=float)
        wc = np.asarray(wc, dtype=float)
        # OVERLAP weights: 1-e for the treated, e for the controls.
        wo = np.where(Aok == 1, 1.0 - ps, ps)
        w = wc * wo
        t, c = (Aok == 1), (Aok == 0)
        if w[t].sum() <= 0 or w[c].sum() <= 0:
            return None
        risk1 = float(np.dot(w[t], Y[t]) / w[t].sum())
        risk0_ = float(np.dot(w[c], Y[c]) / w[c].sum())
        # risk scale -> S1 - S0, matching the AIPW/TMLE rows' convention.
        return float(risk0_ - risk1)

    try:
        pt, reps = _bootstrap(_ato, df, n_boot=n_boot, seed=seed)
    except Exception as exc:  # noqa: BLE001 - one baseline must not sink the run
        LOGGER.warning("[ATO] failed: %s", exc)
        return []
    return [_row("ATO", "survival.probability", "ATO", df, pt, reps, risk0=risk0,
                 note="overlap-weighted (w = 1-e treated, e control); the estimand matched "
                      "to NC-CSF's tau^w, not the cohort ATE")]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run_baselines(
    df: pd.DataFrame,
    *,
    x_cols: Sequence[str],
    w_cols: Sequence[str],
    z_cols: Sequence[str],
    horizon: float,
    targets: Sequence[str],
    out_dir: Path,
    methods: Sequence[str] = BASELINE_METHODS,
    n_boot: int = 250,  # match run_track.DEFAULT_N_BOOT
    seed: int = 42,
    risk0: float | None = None,
) -> pd.DataFrame:
    """Run the requested baselines and write ``baselines.csv`` under ``out_dir``."""
    rows: list[dict[str, Any]] = []
    for m in methods:
        if m not in BASELINE_METHODS:
            LOGGER.warning("unknown baseline %r; skipping", m)
            continue
        LOGGER.info("[baselines] %s ...", m)
        if m in ("aipw", "tmle"):
            rows += _dr_rows(m, df, x_cols, horizon, n_boot=n_boot, seed=seed, risk0=risk0)
        elif m == "ato":
            rows += _ato_rows(df, x_cols, horizon, n_boot=n_boot, seed=seed, risk0=risk0)

    out = pd.DataFrame(rows, columns=COLUMNS) if rows else pd.DataFrame(columns=COLUMNS)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "baselines.csv", index=False)
    LOGGER.info("[baselines] wrote %d row(s) -> %s", len(out), out_dir / "baselines.csv")
    return out
