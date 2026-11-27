#!/usr/bin/env python3
"""Serve per-patient tau from a fitted NC-CSF model, out-of-fold when asked.

Lives in DUET, not in the engine. `external/nccsf` is a separate repository pinned by
`nccsf_guard`, and a stale copy of it has already caused one silent wrong result, so this
does not patch it -- it reads what the engine already computed. That is an established
pattern here: `_feature_nuisance` is read the same way in four other DUET modules.

WHAT IT READS, and why each attribute is the right one:

  model._train_x_final
      The final-stage feature matrix EconML was handed at fit time. Its bridge columns are
      the stage-1 STRICT out-of-fold nuisance predictions -- `_crossfit` writes each fold's
      output only into that fold's held-out indices -- so row i's bridge was produced by a
      model that never saw row i. It is also, by construction, the exact matrix the final
      forest's splits were calibrated on, so serving it removes the train/serve skew as
      well as the leak.
  model._dml_model._ortho_learner_model_final
      The final-model wrapper. `.predict(x_final)` evaluates the forest on an
      already-built x_final, which is what we have.
  ..._base_model_final._model_final._model
      EconML's MultiOutputGRF. `oob_predict` uses only the trees that did not draw the row.
      It REQUIRES the exact training matrix, which is why `oof_oob` has the same
      row-alignment precondition as `oof`.

THE PRECONDITION, which the caller must establish and this module then verifies:
`_train_x_final` is indexed by TRAINING row. `oof`/`oof_oob` are therefore only defined
when the rows being predicted ARE the training rows, in the same order. The point fit
satisfies that. A bootstrap replicate satisfies it only under the `dirichlet` scheme, whose
resample index is `arange(n)`. Both the caller's claim and the row count are checked; a
mismatch raises instead of falling back, because falling back would relabel an in-sample
estimate as out-of-fold.
"""
from __future__ import annotations

import sys

import numpy as np

from protocol import resolve_prediction_mode


class PredictionModeUnavailable(RuntimeError):
    """The engine build does not expose what this mode needs."""


def clip_bound_for(target: str, horizon: float | None) -> float:
    """A survival-probability CATE is a difference of probabilities; an RMST CATE is bounded
    by the horizon. Same bounds the engine and the bootstrap driver already apply."""
    if str(target) == "survival.probability":
        return 1.0
    return 3.0 * float(horizon) if horizon else float("inf")


def _final_wrapper(model):
    dml = getattr(model, "_dml_model", None)
    fm = getattr(dml, "_ortho_learner_model_final", None)
    if fm is None or not hasattr(fm, "predict"):
        raise PredictionModeUnavailable(
            "this engine build does not expose _dml_model._ortho_learner_model_final with a "
            "predict(); out-of-fold serving needs it. Either run with "
            "--prediction-mode production or update external/nccsf.")
    return fm


def _grf(model):
    fm = _final_wrapper(model)
    wrap = getattr(getattr(fm, "_base_model_final", None), "_model_final", None)
    grf = getattr(wrap, "_model", None)
    if wrap is None or grf is None or not hasattr(grf, "oob_predict"):
        raise PredictionModeUnavailable(
            "this engine build does not expose the GRF with oob_predict() at "
            "_ortho_learner_model_final._base_model_final._model_final._model; "
            "--prediction-mode oof_oob needs it. Use --prediction-mode oof, which needs "
            "only the bridge and is the primary mode anyway, or production; or update "
            "external/nccsf.")
    return wrap, grf


def _training_x_final(model, n_expected: int) -> np.ndarray:
    xf = getattr(model, "_train_x_final", None)
    if xf is None:
        raise PredictionModeUnavailable(
            "the fitted model carries no _train_x_final, so the stage-1 out-of-fold bridge "
            "is not recoverable. Run with --prediction-mode production, or update "
            "external/nccsf.")
    xf = np.asarray(xf, dtype=float)
    if xf.ndim != 2 or xf.shape[0] != int(n_expected):
        raise ValueError(
            f"out-of-fold serving needs the prediction rows to BE the training rows, in "
            f"order, but _train_x_final has {xf.shape[0]} rows against {n_expected} rows to "
            f"predict. Two things cause this: an i.i.d. bootstrap replicate (its training "
            f"set is a resample, not the fixed cohort -- use --resample-scheme dirichlet), "
            f"or bridge sanitization dropping rows during this fit (the fallback chain in "
            f"fit_nccsf_model). Neither can be served out-of-fold, and falling back to the "
            f"in-sample path would relabel the estimate.")
    return xf


def predict_tau(model, matrices: dict, *, mode: str | None, target: str,
                horizon: float | None = None, training_rows: bool = False,
                n_expected: int | None = None) -> np.ndarray:
    """Per-patient tau under the named prediction mode.

    matrices      {"X","W","Z"} for the rows to predict (used by `production`).
    training_rows the caller's CLAIM that these rows are the fitted model's training rows,
                  in order. Required by `oof`/`oof_oob`; the row count is verified too, but
                  the claim has to be explicit so no call site acquires it by accident.
    n_expected    how many rows must come back (defaults to len(matrices["X"])).
    """
    key, spec = resolve_prediction_mode(mode)
    n = int(len(np.asarray(matrices["X"])) if n_expected is None else n_expected)

    if spec["requires_training_rows"]:
        if not training_rows:
            raise ValueError(
                f"prediction mode {key!r} serves the stage-1 out-of-fold bridge, which is "
                "indexed by training row, so the caller must declare that the rows being "
                "predicted are this model's training rows (training_rows=True). This call "
                "did not, so the rows are a different population and only "
                "--prediction-mode production is defined for them.")
        xf = _training_x_final(model, n)
        if spec["forest"] == "oob_trees":
            wrap, grf = _grf(model)
            raw = np.asarray(grf.oob_predict(wrap._combine(xf)), dtype=float)
            tau = raw.reshape(xf.shape[0], -1)[:, 0]
        else:
            tau = np.asarray(_final_wrapper(model).predict(xf), dtype=float).ravel()
    else:
        tau = np.asarray(
            model.effect_from_components(X=matrices["X"], W=matrices["W"], Z=matrices["Z"]),
            dtype=float).ravel()

    if len(tau) != n:
        raise RuntimeError(
            f"prediction mode {key!r} returned {len(tau)} tau for {n} rows.")
    bound = clip_bound_for(target, horizon)
    # oob_predict leaves NaN for a row that every tree happened to draw. It is rare at 500
    # trees and zero in our runs, but it must not become a silent zero: a NaN tau is a row
    # we cannot report, and the caller's own finite-check has to see it.
    if np.isfinite(bound):
        tau = np.clip(tau, -bound, bound)
    return tau
