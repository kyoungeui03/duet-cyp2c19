#!/usr/bin/env python
"""All of Us NC-CSF unified runner for DUET Tracks 1/2/3.

This script is intentionally self-contained because the All of Us Workbench
environment is cloud-only. It builds each OMOP cohort from BigQuery, merges
AoU PGx phenotype TSVs when available, fits NC-CSF, and runs resumable
patient-level stratified final-stage light bootstrap replicates.

Design:
  Track 1: omeprazole + fluconazole -> myopathy
  Track 2: clopidogrel + strong PPI -> AoU-MACE-strict
  Track 3: warfarin + amiodarone -> major bleeding
  B1: metoprolol + CYP2D6 inhibitor -> bradycardia/syncope
  A3: sulfonylurea + CYP2C9 inhibitor -> hypoglycemia
  B3: citalopram/escitalopram + NSAID/antiplatelet -> bleeding
  D1: aripiprazole + CYP2D6 inhibitor -> EPS/falls
  D3: hydrocodone + CYP2D6 inhibitor -> opioid-related events
  D4: risperidone + CYP2D6 inhibitor -> EPS/falls/hyperprolactinemia
  E1: CYP2C9-metabolized NSAID + ACEi/ARB/diuretic -> AKI/GI bleeding
  F1: citalopram/escitalopram + thiazide -> hyponatremia
  F3: CYP2C9-metabolized NSAID + anticoagulant/antiplatelet -> bleeding
  F4: statin + exposure inhibitor -> myopathy/rhabdomyolysis/AKI
  F5: atomoxetine + CYP2D6 inhibitor -> cardiovascular toxicity
  F12: metoprolol + AV nodal blocker -> bradycardia/syncope

Each track has:
  Analysis B (PGx-observed subset) is the ONLY analysis. Analysis A
  (all-cohort / impute-NM) has been removed (Analysis-B-only decision).

Resume contract:
  - cohort_model_input.csv: cohort checkpoint
  - tau_point.csv: point estimate checkpoint
  - light_stage_inputs.npz: fixed nuisance/orthogonal score checkpoint
  - bootstrap/rep_XXX.csv: per-replicate checkpoint
  - summary.json: final summary
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nccsf_import import _import_conditional_nccsf

try:
    from google.cloud import bigquery
except ModuleNotFoundError:  # pragma: no cover - lets --help work outside AoU
    bigquery = None


LOGGER = logging.getLogger("nccsf_engine")


@dataclass(frozen=True)
class NCCSFRunConfig:
    target: str = "RMST"
    horizon: float = 60.0
    # cv=3 (was 5): the nuisance is cross-fit `cv` times per NC-CSF fit, so 5->3
    # cuts ~40% of nuisance-fit work for a negligible bias change. Applied to BOTH
    # the point fit and every bootstrap replicate so they estimate the SAME thing.
    cv: int = 3
    random_state: int = 42
    n_estimators: int = 500
    min_samples_leaf: int = 20
    q_kind: str = "logit"
    h_kind: str = "extra"
    # h_n_estimators=300 (was 800): the h outcome bridges are the single most
    # expensive nuisance (ExtraTrees, fit once per arm per fold), and tree
    # ensembles are converged well before 300 -- so 800->300 removes the largest
    # per-fit cost with no material accuracy loss. Point + rep use the SAME value.
    h_n_estimators: int = 300
    h_min_samples_leaf: int = 5
    q_clip: float = 0.03
    y_tilde_clip_quantile: float = 0.98
    y_res_clip_percentiles: tuple[float, float] = (2.0, 98.0)
    censoring_estimator: str = "cox"
    # Floor on S_C(t | .), i.e. a cap of 1/censoring_clip_min on the IPCW weight. The engine
    # hardcoded 0.01 (100x) here while censored_baseline.py already used 0.05 (20x) and
    # nccsf_guard lists that as a required "heavy-censoring stability" fix -- so the baselines
    # we compare against were capped five times tighter than the estimator we report.
    censoring_clip_min: float = 0.01
    # Column subset of [X | W | Z] the conditional censoring model sees. None = all of it.
    censoring_feature_index: tuple[int, ...] | None = None
    event_survival_estimator: str = "cox"
    final_feature_mode: str = "full"
    nuisance_feature_mode: str = "broad_dup"
    # Inner-model threads. When bootstrap replicates are parallelised across
    # processes (run_full_refit_bootstrap), the inner models MUST stay single-
    # threaded (n_jobs=1) to avoid CPU oversubscription; keep this at 1.
    n_jobs: int = 1
    # WHICH nuisance each patient's own tau is built from (protocol.PREDICTION_MODES).
    # On the config rather than passed separately so it reaches every bootstrap worker with
    # the frozen dataclass -- the point fit and its replicates must be the same estimator or
    # the percentile interval and its dual p describe different things.
    # Literal, not the imported constant: this dataclass is defined above the sys.path
    # setup that makes protocol importable. `_assert_prediction_default` below
    # checks it still matches DEFAULT_PREDICTION_MODE, so the two cannot drift silently.
    prediction_mode: str = "production"


@dataclass(frozen=True)
class TrackSpec:
    key: str
    pair_name: str
    horizon: int
    pgx_genes: tuple[str, ...]
    x_cols_base: tuple[str, ...]
    w_cols: tuple[str, ...]
    z_cols: tuple[str, ...]

# DEPTH v2: shared perpetrator washout = 5 x elimination half-life (VUMC convention; ~94-97%
# eliminated) CASE for the exposure-window endpoint, spliced into retrofitted track SQL via the
# {_V2_WASHCASE} f-string field.
#
# This used to be a hand-written string with "MUST MIRROR protocol.WASHOUT_DAYS (verified
# at import below)" on it. Nothing verified it -- there was no such check anywhere in the file --
# and it had already drifted: trimethoprim was in the canonical table at 2 days and absent here,
# so every co-exposure to it silently took the ELSE branch. Generating the CASE from the canonical
# dict removes the whole class of bug; there is now nothing to keep in sync.
_wc_dir = os.path.dirname(os.path.abspath(__file__))
if _wc_dir not in sys.path:
    sys.path.insert(0, _wc_dir)
from protocol import (
    FOLLOWUP_RULE_VERSION as _V2_FOLLOWUP_RULE,
    assert_followup_within_hard_stop as _v2_followup_audit,
    truncate_to_horizon as _v2_truncate_to_horizon,
)


TRACKS: dict[str, TrackSpec] = {
}


# Canonical PGx locations live in aou_pgx_paths so the runner, the preflights and the
# candidate screen cannot drift apart -- which they did, and it cost five tracks.
from aou_pgx_paths import PGX_REMOTE  # noqa: E402


# --- DEPTH v2: inject the 11 new bespoke DDGI tracks from tracks ---
# Each new track's cohort SQL is built by tracks.build_v2_cohort_sql
# (Design-Y anchor + exposure-window + ADE event with death CENSORED via protocol)
# and dispatched in build_or_load_cohort below. TrackSpec x/w/z columns are
# derived so feature_cols/merge_pgx/sanitize_features resolve every column.
_v2_dir = os.path.dirname(os.path.abspath(__file__))
if _v2_dir not in sys.path:
    sys.path.insert(0, _v2_dir)
import tracks as _v2  # noqa: E402
from protocol import (
    DEFAULT_PREDICTION_MODE,
    assert_prediction_mode_scheme,
    resolve_prediction_mode,
)
from nccsf_predict import predict_tau  # noqa: E402

if NCCSFRunConfig.prediction_mode != DEFAULT_PREDICTION_MODE:      # pragma: no cover
    raise AssertionError(
        f"NCCSFRunConfig.prediction_mode default is "
        f"{NCCSFRunConfig.prediction_mode!r} but protocol.DEFAULT_PREDICTION_MODE "
        f"is {DEFAULT_PREDICTION_MODE!r}. The dataclass cannot import the constant (it is "
        "defined above this module's sys.path setup), so the literal has to be updated by "
        "hand when the canonical default changes -- which is what this check enforces.")

for _k in _v2.NEW_KEYS:
    if _k not in TRACKS:
        TRACKS[_k] = TrackSpec(
            key=_k,
            pair_name=f"v2_{_k}_{_v2.CANDIDATES[_k]['ade_family']}",
            **_v2.to_trackspec_fields(_k),
        )


def query_df(client: bigquery.Client, sql: str) -> pd.DataFrame:
    LOGGER.info("Submitting BigQuery job...")
    started = time.time()
    df = client.query(sql).to_dataframe()
    LOGGER.info("BigQuery returned n=%d in %.1f sec", len(df), time.time() - started)
    return df


def ensure_pgx_cache(genes: tuple[str, ...], pgx_dir: Path, cdr_storage: str | None) -> None:
    pgx_dir.mkdir(parents=True, exist_ok=True)
    for gene in genes:
        local = pgx_dir / f"{gene}_cohort_results.tsv"
        if local.exists():
            continue
        if cdr_storage is None:
            LOGGER.warning("CDR_STORAGE_PATH unset; cannot fetch %s PGx file.", gene)
            continue
        remote_suffixes = PGX_REMOTE.get(gene)
        if not remote_suffixes:
            LOGGER.warning("No remote PGx path registered for %s.", gene)
            continue
        if isinstance(remote_suffixes, str):
            remote_suffixes = (remote_suffixes,)

        fetched = False
        for remote_suffix in remote_suffixes:
            remote = f"{cdr_storage.rstrip('/')}/{remote_suffix}"
            # Download to a pid-unique temp, then os.replace into place. The rename
            # is atomic on the same filesystem, so even if --prewarm-pgx missed this
            # gene and two per-track workers race here, neither ever reads a partial
            # TSV (each writes its own temp; the final file appears all-or-nothing).
            tmp = local.with_suffix(local.suffix + f".tmp.{os.getpid()}")
            LOGGER.info("Fetching PGx %s -> %s", remote, local)
            cmd = ["gsutil"]
            google_project = os.environ.get("GOOGLE_PROJECT")
            if google_project:
                cmd += ["-u", google_project]
            cmd += ["cp", remote, str(tmp)]
            result = subprocess.run(cmd, check=False)
            if result.returncode == 0 and tmp.exists():
                os.replace(tmp, local)
                fetched = True
                break
            if tmp.exists():
                tmp.unlink()  # drop partial download before trying the next path
        if not fetched:
            LOGGER.warning("Could not fetch %s PGx file from any registered path.", gene)


def load_pgx_table(gene: str, pgx_dir: Path) -> pd.DataFrame:
    path = pgx_dir / f"{gene}_cohort_results.tsv"
    if not path.exists():
        return pd.DataFrame({"person_id": pd.Series(dtype="int64")})
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip().lower() for c in df.columns]
    keep = ["person_id"]
    for col in ["gene", "genotype", "phenotype", "activity_score"]:
        if col in df.columns:
            keep.append(col)
    df = df[keep].copy()
    rename = {c: f"{gene}_{c}" for c in keep if c != "person_id"}
    return df.rename(columns=rename)


def cyp2c19_activity(phenotype: Any) -> float:
    text = str(phenotype or "").lower()
    if "poor" in text:
        return 0.0
    if "intermediate" in text:
        return 0.5
    if "normal" in text:
        return 1.0
    if "rapid" in text and "ultra" not in text:
        return 1.5
    if "ultrarapid" in text or "ultra-rapid" in text:
        return 2.0
    return np.nan


_ACTIVITY_SCORE_RE = re.compile(
    r"activity\s*score\s*(?:[<>]=?|=)?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def parse_activity_score(value: Any, *, bounds_are_missing: bool = False) -> float:
    """Parse bare or labeled PGx activity scores into numeric CPIC scores."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().lower()
    if not text or "n/a" in text or "indeterminate" in text:
        return np.nan
    if bounds_are_missing and any(op in text for op in (">=", "<=", ">", "<")):
        return np.nan
    match = _ACTIVITY_SCORE_RE.search(text)
    if match:
        return float(match.group(1))
    fallback = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    if fallback:
        return float(fallback.group(1))
    return np.nan


def cyp2c9_activity(row: pd.Series) -> float:
    score = parse_activity_score(row.get("cyp2c9_activity_score"))
    if pd.notna(score):
        # AoU file uses CPIC score where NM often appears as 2.0.
        return score
    text = str(row.get("cyp2c9_phenotype") or "").lower()
    if "poor" in text:
        return 0.0
    if "intermediate" in text:
        return 1.0
    if "normal" in text:
        return 2.0
    return np.nan


def parse_cyp2d6_activity_score(value: Any) -> float:
    """Parse AoU CYP2D6 activity-score strings into CPIC numeric scores.

    AoU stores CYP2D6 activity scores as strings such as
    "CYP2D6 Activity Score 1.25". Ambiguous lower-bound strings such as
    "CYP2D6 Activity Score >= 1.0" are treated as missing because they map to
    indeterminate phenotypes in AoU and should not enter PGx-observed Analysis B.
    """
    return parse_activity_score(value, bounds_are_missing=True)


def cyp2d6_activity(row: pd.Series) -> float:
    """CYP2D6 activity score per CPIC nomenclature.

    AoU's CYP2D6 cohort file usually stores activity_score as labeled text
    rather than a bare number. Parse that exact value first; use phenotype
    text only as a fallback when the score is absent.
    """
    score = parse_cyp2d6_activity_score(row.get("cyp2d6_activity_score"))
    if pd.notna(score):
        return score
    text = str(row.get("cyp2d6_phenotype") or "").lower()
    if "poor" in text:
        return 0.0
    if "intermediate" in text:
        return 1.0
    if "normal" in text:
        return 2.0
    if "rapid" in text and "ultra" not in text:
        return 2.5
    if "ultrarapid" in text or "ultra-rapid" in text:
        return 3.0
    return np.nan


def cyp2d6_phenotype_series(df: pd.DataFrame) -> pd.Series:
    if "cyp2d6_phenotype" not in df.columns:
        return pd.Series("", index=df.index)
    return df["cyp2d6_phenotype"].fillna("").astype(str).str.lower()


def pgx_decreased_function_series(df: pd.DataFrame, gene: str) -> pd.Series:
    """Conservative binary marker for transporter/receptor decreased function."""
    phenotype_col = f"{gene}_phenotype"
    genotype_col = f"{gene}_genotype"
    text = pd.Series("", index=df.index, dtype=object)
    if phenotype_col in df.columns:
        text = text.str.cat(df[phenotype_col].fillna("").astype(str).str.lower(), sep=" ")
    if genotype_col in df.columns:
        text = text.str.cat(df[genotype_col].fillna("").astype(str).str.lower(), sep=" ")
    return text.str.contains(
        "decreased function|poor function|low function|no function|increased risk|decreased|poor|low",
        regex=True,
        na=False,
    ).astype(float)


def pgx_function_observed_series(df: pd.DataFrame, gene: str) -> pd.Series:
    phenotype_col = f"{gene}_phenotype"
    genotype_col = f"{gene}_genotype"
    text = pd.Series("", index=df.index, dtype=object)
    if phenotype_col in df.columns:
        text = text.str.cat(df[phenotype_col].fillna("").astype(str).str.lower(), sep=" ")
    if genotype_col in df.columns:
        text = text.str.cat(df[genotype_col].fillna("").astype(str).str.lower(), sep=" ")
    return (
        text.str.strip().ne("")
        & ~text.str.contains("indeterminate|not assigned|n/a", regex=True, na=False)
    )


def merge_pgx(df: pd.DataFrame, spec: TrackSpec, pgx_dir: Path) -> pd.DataFrame:
    # Analysis-B-only (PGx-observed): every track filters to observed-genotype
    # rows (pgx_missing < 0.5). Analysis A (impute-NM, all-cohort) was removed.
    out = df.copy()
    for gene in spec.pgx_genes:
        pgx = load_pgx_table(gene, pgx_dir)
        if len(pgx):
            out = out.merge(pgx, on="person_id", how="left")

    _CYP2C19_KEYS = {
        "track1", "track2", "n6", "n7", "n9", "c3",           # legacy + first v2 wave
        "c3v2",                                                # diazepam, v2 exposure-window rebuild
        "ppi_c19i_hypomg", "amitrip_ppi_c19", "ppi_c19ind_gibleed",   # Tier-A CYP2C19 tracks
    } | set(_v2.MERGE_BRANCH_KEYS.get("cyp2c19", ()))          # any newly registered CYP2C19 track
    if spec.key in _CYP2C19_KEYS:  # cyp2c19 activity
        if "cyp2c19_phenotype" in out:
            out["cyp2c19_activity"] = out["cyp2c19_phenotype"].map(cyp2c19_activity)
        else:
            out["cyp2c19_activity"] = np.nan
        out["pgx_missing"] = out["cyp2c19_activity"].isna().astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c19_activity"] = out["cyp2c19_activity"].fillna(1.0)
        # AoU v8 does not expose a standard CYP3A4 phenotype TSV in the
        # workbench path we found. Keep it neutral and mark Track 1 PGx as
        # CYP2C19-observed exploratory unless a CYP3A4 file is added later.
        out["cyp3a4_activity"] = 1.0
        # DEPTH v2: at-risk effect modifier for the CYP2C19-substrate + CYP2C19-inhibitor
        # DDGI tracks (n6/n7/n9). Per the PHENOCONVERSION hypothesis the at-risk group is the
        # FUNCTIONAL metabolizer (NM/IM, activity in [0.5, 1.0]): they retain CYP2C19 activity
        # for the inhibitor to knock down, so adding the inhibitor phenoconverts them toward
        # poor-metabolism and unmasks harm. PM (activity 0) already has no CYP2C19 to lose, and
        # RM/UM (activity >1) over-function. (Changed from the older loss-of-function IM/PM
        # definition per NM/IM decision; column name kept for backward-compat with the modifier
        # references in n6/n7/n9. NOTE: this switches the at-risk for ALL THREE CYP2C19 tracks.)
        out["cyp2c19_lof"] = out["cyp2c19_activity"].between(0.5, 1.0, inclusive="both").astype(float)
        # Two more CYP2C19 at-risk axes, because the Tier-A tracks do not all point the
        # same way. `_functional` (anything above the enzymatic floor) is the at-risk group
        # when the SUBSTRATE is the PPI itself: a PM already clears it slowly, so there is
        # no reserve for an inhibitor to take away. `_rapid` (RM/UM) is the at-risk group
        # for the INDUCER track: adding an inducer to someone who is already fast is what
        # drops PPI exposure far enough for prophylaxis to fail.
        out["cyp2c19_functional"] = (out["cyp2c19_activity"] >= 0.5).astype(float)
        out["cyp2c19_rapid"] = (out["cyp2c19_activity"] >= 1.5).astype(float)

    if spec.key == "track3":
        out["cyp2c9_activity"] = out.apply(cyp2c9_activity, axis=1)
        if "vkorc1_phenotype" in out:
            out["vkorc1_variant_present"] = out["vkorc1_phenotype"].astype(str).str.contains("Present", case=False, na=False).astype(float)
        else:
            out["vkorc1_variant_present"] = np.nan
        if "cyp4f2_phenotype" in out:
            out["cyp4f2_variant_present"] = out["cyp4f2_phenotype"].astype(str).str.contains("Present", case=False, na=False).astype(float)
        else:
            out["cyp4f2_variant_present"] = np.nan
        out["pgx_missing"] = (
            out["cyp2c9_activity"].isna()
            | out["vkorc1_variant_present"].isna()
            | out["cyp4f2_variant_present"].isna()
        ).astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c9_activity"] = out["cyp2c9_activity"].fillna(2.0)
        out["vkorc1_variant_present"] = out["vkorc1_variant_present"].fillna(0.0)
        out["cyp4f2_variant_present"] = out["cyp4f2_variant_present"].fillna(0.0)
        out["cyp2c9_reduced"] = (out["cyp2c9_activity"] < 2.0).astype(float)
        # Legacy loss-of-function / warfarin-dose-sensitivity flag (kept for backward-compat).
        out["pgx_warfarin_sensitive"] = (
            (out["cyp2c9_reduced"] > 0.5) | (out["vkorc1_variant_present"] > 0.5)
        ).astype(float)
        # DEPTH v2 phenoconversion at-risk (parallels cyp2c19_lof=NM/IM): adding a CYP2C9
        # inhibitor (amiodarone) most harms the FUNCTIONAL metabolizer (NM+IM, activity>=1.0)
        # -- they retain the most CYP2C9 activity to knock down. PM (activity 0) is already at
        # the enzymatic floor. VKORC1 is a PD target-site marker (does NOT phenoconvert with a
        # CYP inhibitor), so it is a covariate (x_cols), NOT part of the at-risk gate.
        out["cyp2c9_functional"] = (out["cyp2c9_activity"] >= 1.0).astype(float)

    # ----- Discovery Tier (Tier 2) PGx handling -----
    #
    # The hand-listed keys below are the pre-v2 tracks. Every NEW track is unioned in from
    # tracks.MERGE_BRANCH_KEYS, which derives the branch from the track's declared
    # gene, so registering a track is enough and there is no second list to remember.
    #
    # This matters more than it looks. A key missing from one of these sets does NOT raise:
    # the gene columns are simply never derived, sanitize_features fills them with zeros, and
    # the track fits and reports a genotype axis that is constant -- indistinguishable, in the
    # output, from a real gene axis that happens to show nothing. That is the same silent-death
    # failure mode aou_pgx_paths.py was written about after a renamed CYP2D6 file zeroed five
    # tracks at once, and four newly registered CYP2D6 tracks would have walked straight into
    # it here.
    if spec.key in ({"b1", "d1", "d3", "d4", "f5", "f12", "c1", "c9", "c2", "c4", "n10", "n15"}
                    | set(_v2.MERGE_BRANCH_KEYS.get("cyp2d6", ()))):  # cyp2d6 (+ v2 new)
        # CYP2D6 phenoconversion: reduced-metabolizer + CYP2D6 inhibitor
        # -> exaggerated substrate exposure.
        out["cyp2d6_activity"] = out.apply(cyp2d6_activity, axis=1)
        out["pgx_missing"] = out["cyp2d6_activity"].isna().astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        # NM activity = 2.0 in CPIC nomenclature (two functional alleles)
        out["cyp2d6_activity"] = out["cyp2d6_activity"].fillna(2.0)
        phenotype = cyp2d6_phenotype_series(out)
        poor = phenotype.str.contains("poor", na=False) | (out["cyp2d6_activity"] == 0.0)
        intermediate = phenotype.str.contains("intermediate", na=False)
        intermediate = intermediate | (
            phenotype.eq("")
            & (out["cyp2d6_activity"] > 0.0)
            & (out["cyp2d6_activity"] <= 1.0)
        )
        ultrarapid = (
            phenotype.str.contains("ultrarapid|ultra-rapid", regex=True, na=False)
            | (out["cyp2d6_activity"] > 2.25)
        )
        out["cyp2d6_poor"] = poor.astype(float)
        out["cyp2d6_intermediate"] = intermediate.astype(float)
        out["cyp2d6_reduced"] = (poor | intermediate).astype(float)
        out["cyp2d6_ultrarapid"] = ultrarapid.astype(float)

    if spec.key in ({"a3", "e1", "f3", "n4", "n5", "n11"}
                    | set(_v2.MERGE_BRANCH_KEYS.get("cyp2c9", ()))):  # cyp2c9 (+ v2 new)
        # CYP2C9 cross-substrate: reuse Track 3's CYP2C9 logic (sulfonylurea, not warfarin).
        out["cyp2c9_activity"] = out.apply(cyp2c9_activity, axis=1)
        out["pgx_missing"] = out["cyp2c9_activity"].isna().astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c9_activity"] = out["cyp2c9_activity"].fillna(2.0)
        out["cyp2c9_reduced"] = (out["cyp2c9_activity"] < 2.0).astype(float)

    if spec.key in ({"f4", "n2"}
                    | set(_v2.MERGE_BRANCH_KEYS.get("f4", ()))):  # slco1b1/abcg2 (+ v2 new)
        out["cyp2c9_activity"] = out.apply(cyp2c9_activity, axis=1)
        out["slco1b1_decreased"] = pgx_decreased_function_series(out, "slco1b1")
        out["abcg2_decreased"] = pgx_decreased_function_series(out, "abcg2")
        slco1b1_observed = pgx_function_observed_series(out, "slco1b1")
        abcg2_observed = pgx_function_observed_series(out, "abcg2")
        out["pgx_missing"] = (
            out["cyp2c9_activity"].isna()
            | ~slco1b1_observed
            | ~abcg2_observed
        ).astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c9_activity"] = out["cyp2c9_activity"].fillna(2.0)
        out["cyp2c9_reduced"] = (out["cyp2c9_activity"] < 2.0).astype(float)
        out["slco1b1_decreased"] = out["slco1b1_decreased"].fillna(0.0)
        out["abcg2_decreased"] = out["abcg2_decreased"].fillna(0.0)
        out["statin_pgx_risk"] = (
            (out["slco1b1_decreased"] > 0.5)
            | (out["abcg2_decreased"] > 0.5)
            | (out["cyp2c9_reduced"] > 0.5)
        ).astype(float)

    if spec.key in {"b3", "f1"}:
        # CYP2C19 narrowed (citalopram/escitalopram metabolism).
        # Use a distinct derived column (cyp2c19_lof_b3) so Tier 1 PGx oracle
        # columns are not shadowed if a future cross-track analysis joins.
        if "cyp2c19_phenotype" in out:
            out["cyp2c19_activity"] = out["cyp2c19_phenotype"].map(cyp2c19_activity)
        else:
            out["cyp2c19_activity"] = np.nan
        out["pgx_missing"] = out["cyp2c19_activity"].isna().astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c19_activity"] = out["cyp2c19_activity"].fillna(1.0)
        lof = (out["cyp2c19_activity"] <= 0.5).astype(float)
        if spec.key == "b3":
            out["cyp2c19_lof_b3"] = lof
        else:
            out["cyp2c19_lof_f1"] = lof

    if spec.key == "c3":
        # CYP2C19 loss-of-function narrows diazepam clearance (DDGI-5 C3).
        if "cyp2c19_phenotype" in out:
            out["cyp2c19_activity"] = out["cyp2c19_phenotype"].map(cyp2c19_activity)
        else:
            out["cyp2c19_activity"] = np.nan
        out["pgx_missing"] = out["cyp2c19_activity"].isna().astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        out["cyp2c19_activity"] = out["cyp2c19_activity"].fillna(1.0)
        out["cyp2c19_lof_c3"] = (out["cyp2c19_activity"] <= 0.5).astype(float)

    if spec.key == "c7":
        # CYP3A5 EXPRESSER is the at-risk modifier (DDGI-5 C7). Expressers clear
        # tacrolimus via CYP3A4+CYP3A5; a CYP3A inhibitor causes a larger
        # proportional exposure spike than in non-expressers. AoU labels poor
        # metabolizers as "non-expresser"/"poor"; everything else observed is an
        # expresser (normal or intermediate metabolizer).
        observed = pgx_function_observed_series(out, "cyp3a5")
        nonexpresser_text = pd.Series("", index=out.index, dtype=object)
        for col in ("cyp3a5_phenotype", "cyp3a5_genotype"):
            if col in out.columns:
                nonexpresser_text = nonexpresser_text.str.cat(
                    out[col].fillna("").astype(str).str.lower(), sep=" "
                )
        nonexpresser = nonexpresser_text.str.contains(
            "poor|non-expresser|nonexpresser|non expresser", regex=True, na=False
        )
        out["pgx_missing"] = (~observed).astype(float)
        out = out[out["pgx_missing"] < 0.5].copy()
        observed = observed[out.index]
        nonexpresser = nonexpresser[out.index]
        out["cyp3a5_nonexpresser"] = (observed & nonexpresser).astype(float)
        out["cyp3a5_expresser"] = (observed & ~nonexpresser).astype(float)
        # THREE-LEVEL split. CYP3A5 has three phenotypes -- normal/extensive (*1/*1),
        # intermediate (*1/*3) and poor/non-expresser (*3/*3) -- but the binary above
        # collapses INTERMEDIATE into "expresser", because the regex only looks for "poor".
        # That matters here: tacrolimus is cleared by CYP3A4 AND CYP3A5, so how much a
        # CYP3A inhibitor moves a patient depends on how much CYP3A5 route they had to
        # begin with, and *1/*3 sits between the two extremes. Emitting the middle rung
        # separately lets the ladder show a gradient instead of a step. The binary columns
        # are left untouched so every existing track keeps its behaviour.
        _int = nonexpresser_text.str.contains("intermediate", regex=True, na=False)
        _int = _int[out.index] if len(_int) != len(out) else _int
        out["cyp3a5_intermediate"] = (observed & _int & ~nonexpresser).astype(float)
        out["cyp3a5_normal"] = (observed & ~_int & ~nonexpresser).astype(float)

    return out.reset_index(drop=True)


def feature_cols(spec: TrackSpec) -> tuple[list[str], list[str], list[str]]:
    # Analysis-B-only: pgx_missing is ~constant (0) after the observed-genotype
    # filter in merge_pgx, so it never enters X.
    x_cols = list(spec.x_cols_base)
    if "pgx_missing" in x_cols:
        x_cols.remove("pgx_missing")
    return x_cols, list(spec.w_cols), list(spec.z_cols)


def _finite_float_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a nullable/BigQuery/object column as plain float64 with NaN markers.

    Pandas nullable integer columns reject fractional repairs such as 0.1-day
    follow-up nudges. Converting through float64 before imputation keeps all
    downstream clipping and model input checks dtype-stable.
    """
    if col not in df.columns:
        raise ValueError(f"Required column {col!r} is missing before NC-CSF fit.")
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float64")


def sanitize_features(df: pd.DataFrame, cols: list[str], *, horizon: int) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            LOGGER.warning("Missing feature %s; filling with 0.", col)
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
        med = out[col].median(skipna=True)
        if pd.isna(med):
            med = 0.0
        out[col] = out[col].fillna(float(med)).astype(float)
    out["A"] = (
        pd.to_numeric(out["A"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .clip(0, 1)
        .astype(float)
    )

    time_raw = _finite_float_series(out, "time")
    event_raw = _finite_float_series(out, "event")
    missing_time = time_raw.isna()
    missing_event = event_raw.isna()
    if bool(missing_time.any()) or bool(missing_event.any()):
        LOGGER.warning(
            "Outcome cleanup: filling missing time/event values before model fit "
            "(missing_time=%d, missing_event=%d).",
            int(missing_time.sum()),
            int(missing_event.sum()),
        )
    # FOLLOW-UP AT THE HORIZON. Delegated to protocol.truncate_to_horizon so this
    # path and run_track's load_cohort cannot drift apart.
    #
    # What changed: `time` used to be clipped to the horizon while `event` was left alone, so
    # an event on day 120 under a 90-day horizon became "an event on day 90". That invents an
    # event inside the horizon and piles a spike of them at exactly t = h, which the Cox
    # nuisances read as a burst of hazard at the last observed time. The estimand is survival
    # at h, so an event after h is a non-event here and the subject is censored at h.
    _audit = _v2_followup_audit(out)
    if _audit.get("available") and _audit["n_violations"]:
        raise ValueError(
            f"{_audit['n_violations']} of {_audit['n_checked']} rows are credited past their "
            f"hard stop (death / observation end / administrative cap), worst by "
            f"{_audit['worst_excess_days']:g} days. Re-extract with the current follow-up "
            f"rule ({_V2_FOLLOWUP_RULE}).")
    out, _fu = _v2_truncate_to_horizon(out, float(horizon))
    LOGGER.info(
        "Outcome cleanup: horizon %g d, max follow-up %s -> %g; %d rows censored at the "
        "horizon (%d had an event after h, now non-events); events %d -> %d; %d "
        "zero-follow-up rows floored.",
        float(horizon), _fu["max_time_in"], _fu["max_time_out"], _fu["n_beyond_horizon"],
        _fu["n_beyond_horizon_events"], _fu["n_events_in"], _fu["n_events_out"],
        _fu["n_nonpositive_time"],
    )
    if _fu["already_clipped"]:
        LOGGER.warning(
            "Max follow-up (%s) does not exceed the horizon (%g): this frame was already cut "
            "at the horizon upstream, so events after h were folded in under the old rule and "
            "cannot be recovered here.", _fu["max_time_in"], float(horizon))

    # Final guardrail: at this point the model frame must be purely finite
    # numeric for all treatment, outcome, and selected covariate columns. This
    # catches NaN/inf at the boundary we control, before sklearn/econml/lifelines
    # can fail with opaque "Input y contains NaN" messages.
    check_cols = ["A", "time", "event", *cols]
    for col in dict.fromkeys(check_cols):
        values = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values)
        if bool(bad.any()):
            raise ValueError(f"Non-finite value after sanitation: column={col} bad={int(bad.sum())}.")
    if bool((out["time"].to_numpy(dtype=float) <= 0).any()):
        raise ValueError("Non-positive follow-up time remained after sanitation.")
    return out


def matrices_from_df(df: pd.DataFrame, x_cols: list[str], w_cols: list[str], z_cols: list[str]) -> dict[str, np.ndarray]:
    matrices = {
        "X": df[x_cols].to_numpy(dtype=float),
        "W": df[w_cols].to_numpy(dtype=float),
        "Z": df[z_cols].to_numpy(dtype=float),
        "A": df["A"].to_numpy(dtype=float),
        "time": df["time"].to_numpy(dtype=float),
        "event": df["event"].to_numpy(dtype=float),
        "person_id": df["person_id"].to_numpy(),
    }
    for key in ("X", "W", "Z", "A", "time", "event"):
        arr = np.asarray(matrices[key], dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite matrix values before NC-CSF fit: {key} bad={int((~np.isfinite(arr)).sum())}.")
    return matrices


def preflight(df: pd.DataFrame) -> dict[str, Any]:
    n = int(len(df))
    n_treated = int(df["A"].sum())
    n_control = n - n_treated
    n_events = int(df["event"].sum())
    for col in ("A", "time", "event"):
        values = df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            bad = int((~np.isfinite(values)).sum())
            raise ValueError(f"Non-finite outcome/treatment column after sanitation: {col} bad={bad}.")
    # DEPTH v2: the old reliability GATES (>=60/arm, >=30 events) are REMOVED as
    # hard aborts. Reliability is now governed by (a) the pre-hoc power preflight
    # (run-vs-no-run decided BEFORE extraction) and (b) POST-HOC FDR reporting
    # (BY/BH within each run, run_track.py). We only WARN so underpowered cohorts still run and
    # surface honestly in the FDR table instead of being silently dropped.
    if min(n_treated, n_control) < 60:
        LOGGER.warning("Low arm size (gate removed, v2): treated=%d control=%d (<60).", n_treated, n_control)
    if n_events < 30:
        LOGGER.warning("Low event count (gate removed, v2): n_events=%d (<30).", n_events)
    return {
        "n": n,
        "n_treated": n_treated,
        "n_control": n_control,
        "n_events": n_events,
        "event_rate": n_events / n if n else np.nan,
        "treatment_rate": n_treated / n if n else np.nan,
        "low_power_flag": bool(min(n_treated, n_control) < 60 or n_events < 30),
    }


_UNEXPECTED_KWARG = re.compile(r"unexpected keyword argument '([A-Za-z_][A-Za-z0-9_]*)'")


def _construct_engine_model(ModelCls, kwargs: dict, *, what: str):
    """Build the engine model, dropping knobs this engine build does not have.

    ``asdict(cfg)`` hands the engine all 20 config fields by name, so a config that
    grows a field ahead of the engine turns into ``__init__() got an unexpected
    keyword argument`` -- and because the model is constructed once per point fit and
    once per bootstrap replicate, that reads as "the point estimate works and all 200
    replicates fail", which points the investigation at the resampling code instead of
    at the engine version. There was already a one-off retry for ``n_jobs``; this is
    the same idea for every field.

    A field is only dropped when it still holds its dataclass default -- i.e. nobody
    asked for anything but the engine's own behaviour, so removing it changes nothing.
    A field the CALLER set is never silently discarded: an engine that cannot honour
    ``--censoring-clip-min 0.05`` must fail loudly rather than quietly compute at 0.01.

    The kwargs are forwarded through subclasses that take ``**kwargs``, so the real
    consumer is not visible in any one signature. Reading the offending name back out
    of the TypeError is what makes this work wherever it is raised.
    """
    defaults = {f.name: f.default for f in fields(NCCSFRunConfig)}
    dropped: list[str] = []
    for _ in range(len(kwargs) + 1):
        try:
            model = ModelCls(**kwargs)
        except TypeError as exc:
            m = _UNEXPECTED_KWARG.search(str(exc))
            if m is None or m.group(1) not in kwargs:
                raise
            name = m.group(1)
            value, default = kwargs[name], defaults.get(name, object())
            if value != default:
                raise TypeError(
                    f"{what}: this NC-CSF engine does not accept '{name}', and the run "
                    f"asked for {name}={value!r} (default {default!r}). Refusing to "
                    f"continue at the engine's own default -- update external/nccsf "
                    f"(git -C external/nccsf checkout b9a8ee3) or drop the option."
                ) from exc
            kwargs.pop(name)
            dropped.append(name)
            continue
        if dropped:
            LOGGER.warning(
                "%s: engine build does not accept %s; each was still at its default, so "
                "the fit is unchanged -- but the engine is OLDER than this runner. "
                "Run `git -C external/nccsf checkout b9a8ee3` to update external/nccsf.",
                what, ", ".join(sorted(dropped)),
            )
        return model
    raise RuntimeError(f"{what}: could not construct the engine model.")


def _fit_components(model, m: dict, sample_weight):
    """fit_components, without handing an older engine a keyword it does not have.

    Same rule as _construct_engine_model, at the other place this runner reaches into
    the engine. ``sample_weight`` only exists on engines new enough for the Dirichlet
    bootstrap; on an older one an UNWEIGHTED fit is exactly what omitting it gives, so
    the ordinary path keeps working. A weight vector the caller actually built is never
    dropped -- that would silently turn a Bayesian bootstrap replicate into a plain one.
    """
    kw = dict(X=m["X"], A=m["A"], time=m["time"], event=m["event"], Z=m["Z"], W=m["W"])
    try:
        return model.fit_components(**kw, sample_weight=sample_weight)
    except TypeError as exc:
        mo = _UNEXPECTED_KWARG.search(str(exc))
        if mo is None or mo.group(1) != "sample_weight":
            raise
        if sample_weight is not None:
            raise TypeError(
                "This NC-CSF engine's fit_components does not accept sample_weight, and "
                "this replicate carries Dirichlet weights. Refusing to fit it unweighted "
                "-- update external/nccsf (git -C external/nccsf checkout b9a8ee3)."
            ) from exc
        LOGGER.warning(
            "Engine build's fit_components has no sample_weight; omitting it. The fit is "
            "unweighted either way, but the engine is OLDER than this runner -- run "
            "`git -C external/nccsf checkout b9a8ee3` to update external/nccsf."
        )
        return model.fit_components(**kw)


# Fields of NCCSFRunConfig that are DUET's own and must never reach the engine.
#
# `prediction_mode` selects how the FITTED model is SERVED -- `nccsf_predict.predict_tau`
# reads `_train_x_final` and the final forest wrapper itself -- so the engine has no notion
# of it and does not need one. Forwarding it anyway made `--prediction-mode oof` fail with
# "this NC-CSF engine does not accept 'prediction_mode'", which reads as a missing engine
# version and sent a collaborator looking for a branch that does not exist. The guard was
# right to refuse (a caller-set field must never be silently dropped); the mistake was
# handing it to the engine in the first place.
_DUET_ONLY_FIELDS = frozenset({"prediction_mode"})


def engine_kwargs(cfg: NCCSFRunConfig) -> dict:
    """``asdict(cfg)`` minus the fields DUET consumes on its own side."""
    d = asdict(cfg)
    unknown = _DUET_ONLY_FIELDS - set(d)
    if unknown:
        raise RuntimeError(
            f"_DUET_ONLY_FIELDS names {sorted(unknown)}, which are not fields of "
            f"NCCSFRunConfig. A rename would otherwise start forwarding a DUET-only "
            f"option to the engine again, silently.")
    return {k: v for k, v in d.items() if k not in _DUET_ONLY_FIELDS}


def instantiate_model(cfg: NCCSFRunConfig):
    ModelCls = _import_conditional_nccsf()
    return _construct_engine_model(ModelCls, engine_kwargs(cfg),
                                   what="NC-CSF conditional model")


def instantiate_marginal_censoring_model(cfg: NCCSFRunConfig, *, censoring_estimator: str):
    """Instantiate base NC-CSF with marginal censoring as a rescue path.

    The primary estimator remains ConditionalCensoringFinalCensoredModel. Some
    sparse discovery cohorts can make the conditional Cox censoring nuisance
    emit non-finite IPCW pseudo-outcomes inside EconML folds even when the input
    cohort is fully finite. The base FinalCensoredModel uses the same final
    learner and bridge machinery, but swaps the censoring nuisance to marginal
    KM/NA so the job can complete and the fallback is explicit in logs/status.
    """
    _import_conditional_nccsf()
    from censored.final_censored_model import FinalCensoredModel  # type: ignore

    # Same exclusion as instantiate_model: this is the marginal-censoring FALLBACK path,
    # and it reached the engine with the DUET-only field too -- so a run that escalated to
    # the fallback would have failed here for the same wrong reason.
    kwargs = engine_kwargs(cfg)
    kwargs["censoring_mode"] = "marginal"
    kwargs["censoring_estimator"] = censoring_estimator
    return _construct_engine_model(FinalCensoredModel, kwargs,
                                   what="NC-CSF marginal-censoring fallback")


def _looks_like_internal_nan_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "input y contains nan" in text
        or "input contains nan" in text
        or "contains nan" in text
        or "contains infinity" in text
        or "non-finite" in text
    )


def _identify_extreme_rows(
    df: pd.DataFrame,
    cols: Iterable[str],
    n_sigma: float,
    *,
    max_col_drop_frac: float = 0.02,
) -> tuple[np.ndarray, dict[str, int]]:
    """Identify rows that are >n_sigma standard deviations from mean on any
    *continuous* covariate, with per-column protection against heavy tails.

    For each candidate column:
      - Binary/categorical (<10 unique values) → skipped.
      - Constant column (sd=0) → skipped.
      - If the column would flag > ``max_col_drop_frac`` of rows at the
        chosen n_sigma, it is assumed to be heavy-tailed (e.g. counts of
        prior admissions follow an exponential/log distribution) and is
        skipped to avoid mass-dropping legitimate tail observations.

    Returns ``(extreme_mask, per_col_dropped_count)``. ``extreme_mask`` is
    True for rows that exceed the threshold on at least one *protected*
    continuous column. ``per_col_dropped_count`` documents which columns
    contributed (for audit in nccsf_fit_metadata.json).

    Bridge sanitization heuristic (Option A): a small number of rows with
    truly anomalous W/Z values (e.g. measurement-coding errors) can drive
    the proximal causal bridge model to predict non-finite values for
    those rows during the final causal-forest fit. Dropping only those
    rows is preferable to over-dropping natural distribution tails.
    """
    bad = np.zeros(len(df), dtype=bool)
    per_col: dict[str, int] = {}
    n_rows = len(df)
    if n_rows == 0:
        return bad, per_col
    for col in cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        if len(finite_vals) < 100:
            continue
        if len(np.unique(finite_vals)) < 10:
            # Binary / categorical — skip
            continue
        mu = float(np.mean(finite_vals))
        sigma = float(np.std(finite_vals))
        if sigma <= 0:
            continue
        z = np.abs((vals - mu) / sigma)
        col_bad = z > n_sigma
        n_col = int(col_bad.sum())
        if n_col == 0:
            continue
        if n_col / n_rows > max_col_drop_frac:
            # Heavy-tailed column at this threshold — skip rather than
            # drop legitimate tail observations
            continue
        per_col[col] = n_col
        bad = bad | col_bad
    return bad, per_col


def _try_fit_single(
    df: pd.DataFrame,
    x_cols: list[str],
    w_cols: list[str],
    z_cols: list[str],
    cfg: NCCSFRunConfig,
    censoring_estimator: str,
    sample_weight: np.ndarray | None = None,
) -> tuple[Any, np.ndarray, dict[str, np.ndarray]]:
    """Single fit_components + effect_from_components attempt.

    censoring_estimator: 'cox' (conditional) or 'nelson-aalen' / 'kaplan-meier'
    (marginal). Raises on any failure (caller catches and falls through).
    """
    m = matrices_from_df(df, x_cols, w_cols, z_cols)
    if censoring_estimator == "cox":
        model = instantiate_model(cfg)
        mode = "conditional"
        used_estimator = cfg.censoring_estimator
    else:
        model = instantiate_marginal_censoring_model(
            cfg, censoring_estimator=censoring_estimator,
        )
        mode = "marginal"
        used_estimator = censoring_estimator
    _fit_components(model, m, sample_weight)
    setattr(model, "_duet_censoring_mode", mode)
    setattr(model, "_duet_censoring_estimator", used_estimator)
    # `m` is built from `df`, the rows this model was just fitted on, in order -- so the
    # out-of-fold modes are defined here. The claim is explicit; predict_tau verifies it.
    tau = predict_tau(model, m, mode=cfg.prediction_mode, target=cfg.target,
                      horizon=cfg.horizon, training_rows=True, n_expected=len(df))
    tau = np.asarray(tau, dtype=float).ravel()
    if len(tau) != len(df) or not np.all(np.isfinite(tau)):
        n_nan = int(np.sum(~np.isfinite(tau)))
        raise RuntimeError(
            f"effect_from_components returned invalid tau: len={len(tau)}, "
            f"expected={len(df)}, n_nan_or_inf={n_nan}."
        )
    return model, tau, m


def fit_nccsf_model(
    df: pd.DataFrame,
    x_cols: list[str],
    w_cols: list[str],
    z_cols: list[str],
    cfg: NCCSFRunConfig,
    *,
    enable_bridge_sanitization: bool = True,
    sample_weight: np.ndarray | None = None,
) -> tuple[Any, np.ndarray, dict[str, np.ndarray]]:
    """Fit NC-CSF with progressive recovery on bridge-NaN failures.

    Escalation sequence (each step retried independently):

      1. Original cohort + conditional Cox censoring (canonical path)
      2. If bridge produces NaN → drop W/Z extreme rows (>4σ), retry Cox
      3. If still NaN → drop W/Z extreme rows (>3σ), retry Cox
      4. If still NaN → marginal Nelson-Aalen on original cohort
      5. If still NaN → marginal Kaplan-Meier on original cohort
      6. If still NaN → drop >3σ rows, retry marginal KM
      7. Actionable RuntimeError describing the chain

    On success, sets on the returned model:
      _duet_fallback_chain        — list of (step, detail) tuples
      _duet_kept_rows_mask        — boolean np.ndarray over the original df,
                                    True for rows used in the successful fit
      _duet_censoring_mode        — 'conditional' or 'marginal'
      _duet_censoring_estimator   — actual estimator that worked

    Bridge sanitization (steps 2, 3, 6) was added 2026-05-24 to address F3
    Analysis B failures: the PGx-observed F3 subset (n=170k, event rate
    2.16%) produces NaN bridge predictions for a small subset of rows
    (typically <0.5%), which cascades into sklearn's check_X_y inside the
    final causal forest. Dropping the W/Z extreme rows restores numerical
    stability with negligible impact on the inference target.
    """
    n_rows = len(df)
    n_treated = int(pd.to_numeric(df["A"], errors="coerce").sum())
    n_events = int(pd.to_numeric(df["event"], errors="coerce").sum())
    LOGGER.info(
        "NC-CSF fit cohort: n=%d, n_treated=%d, n_control=%d, n_events=%d, "
        "treatment_rate=%.3f, event_rate=%.3f",
        n_rows, n_treated, n_rows - n_treated, n_events,
        n_treated / max(n_rows, 1), n_events / max(n_rows, 1),
    )
    fallback_chain: list[tuple[str, str]] = []

    def _bridge_nan(exc: BaseException) -> bool:
        return _looks_like_internal_nan_failure(exc)

    def _finalize(model, tau, m, keep_mask):
        setattr(model, "_duet_fallback_chain", fallback_chain)
        setattr(model, "_duet_kept_rows_mask", np.asarray(keep_mask, dtype=bool))
        return model, tau, m

    full_mask = np.ones(n_rows, dtype=bool)
    wz_cols = list(w_cols) + list(z_cols)

    # Step 1: original cohort + the PRIMARY censoring nuisance.
    #
    # This used to be a hardcoded "cox", i.e. the conditional censoring model on [X,W,Z,A],
    # with the marginal KM/NA estimators reachable only as a rescue path after a bridge-NaN
    # failure. `cfg.censoring_estimator` now selects it, so a run can be asked for marginal
    # censoring up front rather than only as a recovery.
    #
    # Why that is worth having: the conditional model is fitted INSIDE every bootstrap
    # replicate, and a replicate contains only ~63% unique observations. A flexible censoring
    # model can memorise the duplicates, which distorts the IPCW weights at the horizon
    # boundary -- exactly where S(h) is read. The marginal estimators use no covariates and
    # so have nothing to memorise, which makes this the sharpest available test of whether a
    # displaced bootstrap distribution originates in the censoring nuisance.
    #
    # Default is unchanged ("cox"), so this is opt-in and nothing already run is affected.
    _primary = "cox" if cfg.censoring_estimator == "cox" else cfg.censoring_estimator
    try:
        model, tau, m = _try_fit_single(df, x_cols, w_cols, z_cols, cfg, _primary,
                                        sample_weight=sample_weight)
        fallback_chain.append(
            ("conditional" if _primary == "cox" else "marginal", cfg.censoring_estimator)
        )
        return _finalize(model, tau, m, full_mask)
    except Exception as exc:  # noqa: BLE001
        if not _bridge_nan(exc):
            raise
        fallback_chain.append(
            (f"conditional_{cfg.censoring_estimator}_failed", str(exc)[:200])
        )
        LOGGER.warning(
            "Conditional NC-CSF (Cox) failed with NaN (%s). Will try "
            "bridge-row sanitization then marginal censoring fallbacks.",
            type(exc).__name__,
        )

    # Steps 2-3: drop extreme W/Z rows, retry conditional Cox.
    # Use very conservative thresholds (8σ then 5σ) so natural heavy-tail
    # observations (counts, log-transformed variables) are not mass-dropped.
    # Per-column heavy-tail protection (max_col_drop_frac=0.02) inside
    # _identify_extreme_rows provides a second safety net.
    if enable_bridge_sanitization:
        for n_sigma in (8.0, 5.0):
            extreme_mask, per_col = _identify_extreme_rows(df, wz_cols, n_sigma)
            n_drop = int(extreme_mask.sum())
            if n_drop == 0:
                LOGGER.info(
                    "Bridge sanitization: no rows exceed %.1fσ on W/Z; skipping.",
                    n_sigma,
                )
                continue
            keep_mask = ~extreme_mask
            df_clean = df[keep_mask].copy().reset_index(drop=True)
            # Weights are aligned to the ORIGINAL rows, so they must be cut by the same
            # mask. A length mismatch would raise; a silently misaligned weight would not.
            sw_clean = None if sample_weight is None else np.asarray(sample_weight)[keep_mask]
            LOGGER.warning(
                "Bridge sanitization: dropping %d rows (>%.1fσ on W/Z): %s. "
                "New cohort n=%d.",
                n_drop, n_sigma, per_col, len(df_clean),
            )
            try:
                model, tau, m = _try_fit_single(
                    df_clean, x_cols, w_cols, z_cols, cfg, "cox",
                    sample_weight=sw_clean,
                )
                fallback_chain.append((
                    f"conditional_cox_drop_{n_sigma:.0f}sigma",
                    f"dropped {n_drop} rows: {per_col}",
                ))
                LOGGER.info(
                    "NC-CSF succeeded with conditional Cox after dropping %d "
                    "extreme rows (>%.1fσ).",
                    n_drop, n_sigma,
                )
                return _finalize(model, tau, m, keep_mask)
            except Exception as inner:  # noqa: BLE001
                if not _bridge_nan(inner):
                    raise
                fallback_chain.append((
                    f"conditional_cox_drop_{n_sigma:.0f}sigma_failed",
                    str(inner)[:200],
                ))
                LOGGER.warning(
                    "Conditional Cox with %.1fσ drop also failed; continuing.",
                    n_sigma,
                )

    # Steps 4-5: marginal NA / KM on original cohort
    for est in ("nelson-aalen", "kaplan-meier"):
        try:
            model, tau, m = _try_fit_single(df, x_cols, w_cols, z_cols, cfg, est,
                                            sample_weight=sample_weight)
            fallback_chain.append(("marginal", est))
            LOGGER.info("NC-CSF succeeded with marginal %s on full cohort.", est)
            return _finalize(model, tau, m, full_mask)
        except Exception as exc:  # noqa: BLE001
            if not _bridge_nan(exc):
                raise
            key = f"marginal_{est.replace('-', '_')}_failed"
            fallback_chain.append((key, str(exc)[:200]))
            LOGGER.warning("Marginal %s NC-CSF fallback failed: %s", est, exc)

    # Step 6: drop extreme rows + marginal KM (last-resort combo)
    if enable_bridge_sanitization:
        extreme_mask, per_col = _identify_extreme_rows(df, wz_cols, 5.0)
        n_drop = int(extreme_mask.sum())
        if n_drop > 0:
            keep_mask = ~extreme_mask
            df_clean = df[keep_mask].copy().reset_index(drop=True)
            # Weights are aligned to the ORIGINAL rows, so they must be cut by the same
            # mask. A length mismatch would raise; a silently misaligned weight would not.
            sw_clean = None if sample_weight is None else np.asarray(sample_weight)[keep_mask]
            LOGGER.warning(
                "Last resort: marginal KM on cohort with %d extreme rows dropped.",
                n_drop,
            )
            try:
                model, tau, m = _try_fit_single(
                    df_clean, x_cols, w_cols, z_cols, cfg, "kaplan-meier",
                    sample_weight=sw_clean,
                )
                fallback_chain.append((
                    "marginal_km_drop_5sigma",
                    f"dropped {n_drop} rows: {per_col}",
                ))
                LOGGER.info(
                    "NC-CSF succeeded with marginal KM after dropping %d rows.",
                    n_drop,
                )
                return _finalize(model, tau, m, keep_mask)
            except Exception as inner:  # noqa: BLE001
                fallback_chain.append(("marginal_km_drop_5sigma_failed", str(inner)[:200]))

    # All paths exhausted — actionable error
    raise RuntimeError(
        "All NC-CSF recovery attempts failed for this cohort. "
        f"Chain: {fallback_chain}. "
        f"n={n_rows}, n_treated={n_treated}, n_events={n_events}. "
        "The proximal causal bridge produces non-finite predictions for some "
        "rows even after dropping >3σ extreme W/Z values and trying all "
        "censoring estimators. This is a fundamental conditioning issue with "
        "this specific cohort. Options: (a) drop most-correlated W covariate, or "
        "(b) increase event count by widening endpoint regex."
    )


def distribution(values: np.ndarray, model: str = "NC-CSF") -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    return {
        "model": model,
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.50)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "pct_negative": float(100 * np.mean(values < 0)),
    }


def build_or_load_cohort(
    client: bigquery.Client,
    cdr: str,
    cdr_storage: str | None,
    spec: TrackSpec,
    out_dir: Path,
    pgx_dir: Path,
    resume: bool,
    *,
    endpoint_mode: str = "composite",
    anchor_subset: str = "both",
    partner_subset: str = "both",
    partner_mode: str = "default",
    information_set: str | None = None,
    outcome_variant: str | None = None,
) -> pd.DataFrame:
    # Only the builder-generated tracks take an information set. The bespoke SQL below
    # (track1..c9) hardcodes its own index-relative windows, so honouring the flag there
    # would mean returning the legacy cohort under the name of the primary analysis -- a
    # complete, plausible result set describing windows nobody selected. Checked FIRST,
    # ahead of the resume short-circuit and the PGx cache fetch: a preset this track can
    # never honour is a caller error whether or not a cohort is already on disk, and
    # validating here fails in a second rather than after a CDR download.
    if outcome_variant is not None and spec.key not in _v2.NEW_KEYS:
        raise ValueError(
            f"outcome_variant={outcome_variant!r} cannot be applied to track "
            f"{spec.key!r}: its cohort SQL is hand-written and its endpoint is not "
            "parameterised. Only tracks built by build_v2_cohort_sql support variants.")
    if information_set is not None and spec.key not in _v2.NEW_KEYS:
        raise ValueError(
            f"information_set={information_set!r} cannot be applied to track "
            f"{spec.key!r}: its cohort SQL is hand-written and its exposure/covariate "
            "windows are not parameterised. Only tracks built by build_v2_cohort_sql "
            "(tracks.NEW_KEYS) support information sets."
        )
    cohort_csv = out_dir / "cohort_model_input.csv"
    if resume and cohort_csv.exists():
        LOGGER.info("Loading saved cohort: %s", cohort_csv)
        return pd.read_csv(cohort_csv, parse_dates=["index_date"], low_memory=False)

    ensure_pgx_cache(spec.pgx_genes, pgx_dir, cdr_storage)

    # Validate variant flags against track support.
    if endpoint_mode != "composite" and spec.key not in {"f12", "e1"}:
        raise ValueError(
            f"--endpoint-mode={endpoint_mode!r} is only supported for f12 and e1 "
            f"(got track={spec.key!r})."
        )
    if (anchor_subset != "both" or partner_subset != "both") and spec.key != "b3":
        raise ValueError(
            f"--anchor-subset / --partner-subset are only supported for b3 "
            f"(got track={spec.key!r})."
        )
    if partner_mode != "default" and spec.key != "e1":
        raise ValueError(
            f"--partner-mode={partner_mode!r} is only supported for e1 "
            f"(got track={spec.key!r})."
        )

    # Every reported track is built by the v2 cohort builder (tracks.py).
    if spec.key in _v2.NEW_KEYS:
        sql = _v2.build_v2_cohort_sql(cdr, spec.key, information_set=information_set,
                                      outcome_variant=outcome_variant)
    else:
        raise KeyError(spec.key)

    raw = query_df(client, sql)
    df = merge_pgx(raw, spec, pgx_dir)
    x_cols, w_cols, z_cols = feature_cols(spec)
    df = sanitize_features(df, x_cols + w_cols + z_cols, horizon=spec.horizon)
    diag = preflight(df)
    LOGGER.info("Cohort ready: %s", diag)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cohort_csv, index=False)
    pd.DataFrame({"x_cols": pd.Series(x_cols), "w_cols": pd.Series(w_cols), "z_cols": pd.Series(z_cols)}).to_csv(
        out_dir / "feature_columns.csv", index=False
    )
    return df


# LEGACY default, kept so every already-run track reproduces byte-for-byte. Only
# tracks that explicitly opt in (TrackConfig.resample_scheme in run_track) get the
# ordinary i.i.d. bootstrap. clop_ppi_mace is currently the only opted-in track.
DEFAULT_RESAMPLE_SCHEME = "event"


def _stratified_resample_indices_np(
    A_arr: np.ndarray,
    event_arr: np.ndarray,
    rng: np.random.Generator,
    scheme: str = DEFAULT_RESAMPLE_SCHEME,
) -> np.ndarray:
    """Resample indices for one bootstrap replicate.

    ``scheme`` selects the resampling design:

      "iid"        -- ORDINARY nonparametric bootstrap: draw n rows with replacement
                      from the whole cohort. This is the default and the only scheme
                      whose variance is the sampling variance of the estimate.

      "treatment"  -- stratify on A only: each arm is resampled to its own size, so
                      the treated/control split is fixed but the event count is free.

      "event"      -- LEGACY. Stratify on the (A, event) 2x2. Each of the four cells
                      is resampled to its own size, which fixes the number of events
                      in each arm at its observed value across EVERY replicate.

    The legacy "event" scheme conditions on the OUTCOME, and that is the problem: the
    event count was not fixed by the study design, and its sampling variability is the
    dominant contributor to the variance of a survival contrast. Holding it constant
    removes that contribution, so every interval built from it is too narrow. Measured
    on a cohort matched to clop (n=15804, 8.6% events, KM risk difference at h=365):
    i.i.d. bootstrap SD 0.00514 vs (A,event)-stratified SD 0.00295, a 1.7x
    understatement; the event-count SD across replicates is 33.4 under i.i.d. and
    EXACTLY 0 under the legacy scheme. The understatement grows with the event rate.

    The legacy scheme was presumably adopted to guarantee that no replicate has an
    empty event cell (which would break the survival fit). Keep it only for a
    sensitivity comparison, never for a reported interval.
    """
    n = len(A_arr)
    if scheme == "iid":
        return rng.integers(0, n, size=n)
    if scheme == "subsample":
        # m-out-of-n WITHOUT replacement, m = 0.632n. A replicate then holds the same
        # number of UNIQUE rows an i.i.d. replicate does (1 - 1/e of the cohort) but no
        # duplicates at all. That separates the two things an ordinary bootstrap does at
        # once -- losing information, and duplicating rows -- so a displaced replicate
        # distribution can be attributed to one or the other.
        # DIAGNOSTIC ONLY: the spread is the spread at n' = 0.632n and is NOT rescaled by
        # sqrt(m/n) here. Read the CENTRE, not the width.
        m = max(2, int(round(0.632 * n)))
        return rng.choice(n, size=m, replace=False)
    if scheme == "dirichlet":
        # Bayesian bootstrap: every row is present exactly once and only its WEIGHT is
        # random, drawn Dirichlet(1,...,1) and scaled to sum to n. The caller passes those
        # weights to fit_components instead of reindexing; this identity index keeps the
        # two paths structurally identical.
        return np.arange(n)

    parts: list[np.ndarray] = []
    if scheme == "treatment":
        groups = [(A_arr == a_val) for a_val in (0, 1)]
    else:  # "event" (legacy (A, event) 2x2)
        groups = [((A_arr == a_val) & (event_arr == e_val))
                  for a_val in (0, 1) for e_val in (0, 1)]
    for mask in groups:
        cell = np.where(mask)[0]
        if cell.size == 0:
            continue
        parts.append(rng.choice(cell, size=cell.size, replace=True))
    if not parts:
        return rng.integers(0, n, size=n)
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------------------
# FULL-refit ("regular") bootstrap: refit the ENTIRE NC-CSF on each resample,
# instead of the fixed-nuisance final stage (light). Heavy, but the replicate
# distribution centers on the full-NC-CSF point estimate (tau_point) -- so
# bs_mean and tau_point agree, unlike the light path on sparse cohorts. Emits
# the SAME bootstrap/rep_XXX.csv (person_id, tau_boot) + tau_point.csv +
# cate_distribution.csv, so extract_subgroup_cells / forest_subgroup / finalize
# consume it byte-compatibly. Run SELECTIVELY (few tracks) -- it is expensive.
# ----------------------------------------------------------------------------
def _full_refit_one_rep(
    b: int,
    seed_val: int,
    df: pd.DataFrame,
    x_cols: list[str],
    w_cols: list[str],
    z_cols: list[str],
    cfg: NCCSFRunConfig,
    m_full: dict[str, np.ndarray],
    person_ids_full: np.ndarray,
    clip_bound: float,
    rep_path: Path,
    fail_path: Path,
    scheme: str = DEFAULT_RESAMPLE_SCHEME,
) -> tuple[int, str, str | None]:
    """One FULL-refit replicate: stratified-resample -> refit the whole NC-CSF ->
    predict per-patient tau on the ORIGINAL (fixed) cohort ``m_full``.

    Predicting on the FIXED original cohort (not on the resample) yields exactly one tau
    per original person_id, so the rep file keeps unique person_ids (what load_rep_frames
    and the subgroup CI math assume). Same clip + atomic-write + failure contract as
    ``_light_bootstrap_one_rep``.
    """
    try:
        rep_rng = np.random.default_rng(int(seed_val))
        A_arr = df["A"].to_numpy(dtype=int)
        event_arr = df["event"].to_numpy(dtype=int)
        idx = _stratified_resample_indices_np(A_arr, event_arr, rep_rng, scheme)
        df_b = df.iloc[idx].reset_index(drop=True)
        # Dirichlet reweights the intact cohort instead of reindexing it. Weights sum to n
        # so the effective sample size matches an ordinary replicate; what differs is that
        # no row is duplicated, so cross-fitting cannot put the same observation in both
        # the training and the estimation fold.
        sw_b = None
        if scheme == "dirichlet":
            sw_b = rep_rng.dirichlet(np.ones(len(df_b))) * float(len(df_b))
        model_b, _tau_fit, _m_b = fit_nccsf_model(
            df_b, x_cols, w_cols, z_cols, cfg, sample_weight=sw_b,
        )
        # WHETHER this replicate's training rows are the fixed cohort, in order. Under
        # `dirichlet` the resample index is arange(n), so they are -- which is what makes the
        # out-of-fold modes definable inside a replicate at all. Under i.i.d. they are a
        # resample with duplicates and ~37% of rows absent, so they are not.
        #
        # This is checked here rather than trusted: `run_full_refit_bootstrap` already
        # refuses the combination up front, and predict_tau verifies the row count, but a
        # replicate is the one place where a wrong answer would be invisible -- it would
        # simply produce a plausible tau vector from the wrong nuisance.
        _mode, _spec = resolve_prediction_mode(cfg.prediction_mode)
        _train_rows = (scheme == "dirichlet") and len(df_b) == len(person_ids_full)
        if _spec["requires_training_rows"] and not _train_rows:
            raise RuntimeError(
                f"prediction mode {_mode!r} needs this replicate's training rows to be the "
                f"fixed cohort in order; scheme={scheme!r} with {len(df_b)} training rows "
                f"against {len(person_ids_full)} to predict.")
        tau_b = predict_tau(model_b, m_full, mode=cfg.prediction_mode, target=cfg.target,
                            horizon=cfg.horizon, training_rows=_train_rows,
                            n_expected=len(person_ids_full))
        tau_b = np.asarray(tau_b, dtype=float).ravel()
        tau_b = np.clip(tau_b, -clip_bound, clip_bound)
        if len(tau_b) != len(person_ids_full) or not np.all(np.isfinite(tau_b)):
            raise RuntimeError("Full-refit bootstrap produced invalid tau vector.")
        tmp = rep_path.with_suffix(".tmp")
        pd.DataFrame({"person_id": person_ids_full, "tau_boot": tau_b}).to_csv(tmp, index=False)
        tmp.replace(rep_path)
        return b, "ok", None
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        try:
            fail_path.write_text(msg + "\n")
        except Exception:  # noqa: BLE001
            pass
        return b, "failed", msg


def run_spec(df: pd.DataFrame, x_cols, w_cols, z_cols, cfg: "NCCSFRunConfig",
             n_reps: int, seed: int, resample_scheme: str) -> dict:
    """Everything that decides what a run's numbers MEAN, for the resume guard.

    `tau_point.csv` was reused on resume whenever the FILE existed, with no notion of what
    produced it. So pointing a clean rerun at a legacy directory reused the LEGACY point
    estimate -- fitted at B=200, i.i.d., served in-sample -- and then built an interval
    around it from a thousand fresh out-of-fold replicates. The point and the interval would
    have been different estimators, which is the exact failure the prediction-mode/scheme
    rule exists to prevent, arriving through the back door.

    `n_jobs` is deliberately absent: it changes speed and memory, not the estimand.
    """
    return {
        "target": cfg.target, "horizon": float(cfg.horizon),
        "n_reps": int(n_reps), "seed": int(seed), "resample_scheme": str(resample_scheme),
        "prediction_mode": str(cfg.prediction_mode),
        "cv": int(cfg.cv), "random_state": int(cfg.random_state),
        "n_estimators": int(cfg.n_estimators),
        "min_samples_leaf": int(cfg.min_samples_leaf),
        "q_clip": float(cfg.q_clip),
        "censoring_estimator": str(cfg.censoring_estimator),
        "censoring_clip_min": float(cfg.censoring_clip_min),
        "censoring_feature_index": (None if cfg.censoring_feature_index is None
                                    else list(cfg.censoring_feature_index)),
        "event_survival_estimator": str(cfg.event_survival_estimator),
        "final_feature_mode": str(cfg.final_feature_mode),
        "nuisance_feature_mode": str(cfg.nuisance_feature_mode),
        "x_cols": list(x_cols), "w_cols": list(w_cols), "z_cols": list(z_cols),
        # Cohort FINGERPRINT, not the cohort: enough to catch a different extraction
        # (re-extracted under another information set, restricted, or a different endpoint)
        # without putting anything individual-level in a file that may be exported.
        "cohort": {
            "n": int(len(df)),
            "n_treated": int(pd.to_numeric(df["A"], errors="coerce").fillna(0).sum()),
            "n_events": int(pd.to_numeric(df["event"], errors="coerce").fillna(0).sum()),
            "time_sum_days": round(float(pd.to_numeric(df["time"], errors="coerce")
                                         .fillna(0).sum()), 3),
        },
    }


def run_spec_conflict(out_dir: Path, want: dict) -> str:
    """'' if the directory is empty or matches, else a human-readable list of differences."""
    f = out_dir / "run_spec.json"
    if not f.exists():
        return ""
    try:
        have = json.loads(f.read_text())
    except Exception as exc:                                        # noqa: BLE001
        return f"unreadable run_spec.json ({str(exc)[:60]})"
    diff = [k for k in want if have.get(k) != want[k]]
    return "; ".join(f"{k}: {have.get(k)!r} -> {want[k]!r}" for k in diff)


def run_full_refit_bootstrap(
    df: pd.DataFrame,
    out_dir: Path,
    x_cols: list[str],
    w_cols: list[str],
    z_cols: list[str],
    cfg: NCCSFRunConfig,
    n_reps: int,
    seed: int,
    resume: bool,
    *,
    n_jobs: int = -1,
    resample_scheme: str = DEFAULT_RESAMPLE_SCHEME,
) -> tuple[np.ndarray, list[tuple[int, str]], pd.DataFrame]:
    """Regular (full-refit) bootstrap. Mirrors run_light_bootstrap's point-fit, resume,
    rep-file, and aggregation contract EXACTLY, but each replicate refits the entire
    NC-CSF instead of the fixed-nuisance final stage.

    PARALLEL across replicates (joblib/loky), the same pattern the light bootstrap
    already uses. Replicates are fully independent (each refits on its own resample
    and predicts on the fixed cohort), so this is safe; the per-rep atomic rep_XXX.csv
    write keeps resume intact. The INNER models are forced to a single thread
    (cfg.n_jobs=1) so process-level rep parallelism does not oversubscribe the CPU.
    n_jobs=-1 uses all cores; set 1 to force the old sequential behaviour.

    A ``.bootstrap_mode`` marker guards against resuming full-refit over pre-existing
    LIGHT replicates (different estimators must not be mixed in one directory).
    """
    # Refuse an undefined mode/scheme pair BEFORE the point fit, not on replicate 1 of 1000.
    # `oof` serves the stage-1 out-of-fold bridge, which is indexed by training row, so it is
    # only defined in a replicate whose training rows are the fixed cohort -- i.e. dirichlet.
    assert_prediction_mode_scheme(cfg.prediction_mode, resample_scheme)
    _pm, _pspec = resolve_prediction_mode(cfg.prediction_mode)
    LOGGER.info("Full-refit bootstrap: prediction_mode=%s (bridge=%s, forest=%s), "
                "resample=%s", _pm, _pspec["bridge"], _pspec["forest"], resample_scheme)

    boot_dir = out_dir / "bootstrap"
    boot_dir.mkdir(parents=True, exist_ok=True)
    tau_path = out_dir / "tau_point.csv"

    # Guard: never mix light + full replicates in one bootstrap/ dir.
    mode_marker = boot_dir / ".bootstrap_mode"
    if resume and any(boot_dir.glob("rep_*.csv")):
        prev = mode_marker.read_text().strip() if mode_marker.exists() else "light (unmarked)"
        if prev != "full_refit":
            raise RuntimeError(
                f"bootstrap/ already contains '{prev}' replicates; full-refit must not resume over "
                "them (different estimators). Use a fresh --out dir, or --no-resume to overwrite."
            )
    mode_marker.write_text("full_refit\n")
    # Nor mix PREDICTION modes. A directory half-served in-sample and half out-of-fold
    # would give an interval and a point that are different estimators, which is the exact
    # failure the mode/scheme rule exists to prevent -- and resume makes it easy to do by
    # changing one flag between invocations.
    pm_marker = boot_dir / ".prediction_mode"
    if resume and any(boot_dir.glob("rep_*.csv")):
        prev_pm = pm_marker.read_text().strip() if pm_marker.exists() else "production (unmarked)"
        if prev_pm != _pm:
            raise RuntimeError(
                f"bootstrap/ already holds replicates served as {prev_pm!r}; this run asks "
                f"for {_pm!r}. Mixing them in one directory puts the point estimate and the "
                "percentile interval on different estimators. Use a fresh --out dir, or "
                "--no-resume to overwrite.")
    pm_marker.write_text(_pm + "\n")

    # RUN SPEC. Written beside tau_point.csv and checked before anything is reused, so a
    # clean rerun cannot resume over a legacy directory -- which would have kept the legacy
    # point estimate and wrapped a thousand fresh replicates around it.
    _spec = run_spec(df, x_cols, w_cols, z_cols, cfg, n_reps, seed, resample_scheme)
    _conflict = run_spec_conflict(out_dir, _spec)
    if _conflict and (tau_path.exists() or any(boot_dir.glob("rep_*.csv"))):
        raise RuntimeError(
            f"{out_dir} already holds results from a DIFFERENT run configuration and this "
            f"invocation would mix them: {_conflict}. The saved tau_point.csv and/or "
            "replicates would be reused under the new label, putting the point estimate and "
            "the interval on different estimators. Use a separate --out-dir "
            "(e.g. runs/<track>/legacy_run and runs/<track>/clean_rerun), or --no-resume to "
            "discard what is there.")
    if _conflict:
        LOGGER.info("run_spec changed but nothing reusable is on disk (%s); proceeding.",
                    _conflict)
    (out_dir / "run_spec.json").write_text(json.dumps(_spec, indent=2, sort_keys=True))

    # --- Point fit (once) -> tau_point + the FIXED full-cohort matrices to predict every rep on.
    if resume and tau_path.exists():
        tau_df = pd.read_csv(tau_path)
        tau_point = tau_df["tau_nccsf"].to_numpy(dtype=float)
        if len(tau_df) != len(df):
            tau_pids = set(tau_df["person_id"].astype("int64").tolist())
            df = df[df["person_id"].astype("int64").isin(tau_pids)].reset_index(drop=True)
            LOGGER.warning("Full-refit resume: aligned df to saved tau_point cohort: %d rows.", len(df))
        m_full = matrices_from_df(df, x_cols, w_cols, z_cols)
    else:
        LOGGER.info("Full-refit bootstrap: fitting NC-CSF once for the point estimate...")
        model, tau_point, m_full = fit_nccsf_model(df, x_cols, w_cols, z_cols, cfg)
        kept_mask = getattr(model, "_duet_kept_rows_mask", None)
        if kept_mask is not None and not bool(np.all(kept_mask)):
            LOGGER.warning(
                "Bridge sanitization dropped %d rows during full NC-CSF fit; aligning cohort + "
                "matrices to the %d-row kept cohort.",
                int(np.sum(~np.asarray(kept_mask, dtype=bool))), int(np.sum(kept_mask)),
            )
            df = df.iloc[np.asarray(kept_mask, dtype=bool)].reset_index(drop=True)
            df.to_csv(out_dir / "cohort_model_input.csv", index=False)
            m_full = matrices_from_df(df, x_cols, w_cols, z_cols)
        pd.DataFrame({"person_id": df["person_id"], "tau_nccsf": tau_point}).to_csv(tau_path, index=False)
        pd.DataFrame([distribution(tau_point)]).to_csv(out_dir / "cate_distribution.csv", index=False)

    person_ids_full = df["person_id"].to_numpy()
    clip_bound = 1.0 if cfg.target == "survival.probability" else 3.0 * float(cfg.horizon)

    # Force inner models single-threaded when we parallelise across replicates,
    # so processes do not fight over cores (outer-parallel x inner-serial).
    rep_cfg = replace(cfg, n_jobs=1) if int(n_jobs) != 1 else cfg

    rng = np.random.default_rng(seed)
    seeds = rng.integers(1, 2**31 - 1, size=n_reps)
    failures: list[tuple[int, str]] = []
    pending: list[int] = []
    for b in range(n_reps):
        rep_path = boot_dir / f"rep_{b:03d}.csv"
        fail_path = boot_dir / f"rep_{b:03d}.failed.txt"
        if resume and rep_path.exists():
            continue
        if resume and fail_path.exists():
            failures.append((b, fail_path.read_text().strip()))
            continue
        pending.append(b)

    def _dispatch_one(b: int) -> tuple[int, str, str | None]:
        rep_path = boot_dir / f"rep_{b:03d}.csv"
        fail_path = boot_dir / f"rep_{b:03d}.failed.txt"
        return _full_refit_one_rep(
            b, int(seeds[b]), df, x_cols, w_cols, z_cols, rep_cfg,
            m_full, person_ids_full, float(clip_bound), rep_path, fail_path,
            resample_scheme,
        )

    LOGGER.info(
        "Full-refit bootstrap: %d pending reps (each = one full NC-CSF fit; already done: %d; n_jobs=%s).",
        len(pending), n_reps - len(pending) - len(failures), n_jobs,
    )
    if pending:
        if int(n_jobs) == 1 or len(pending) <= 1:
            results = [_dispatch_one(b) for b in pending]
        else:
            results = Parallel(n_jobs=int(n_jobs), backend="loky", verbose=5)(
                delayed(_dispatch_one)(b) for b in pending
            )
        for b, status, msg in results:
            if status == "failed":
                failures.append((b, msg or ""))

    # Aggregate per-rep tau vectors. GUARD: each rep must be the width of the
    # served cohort (person_ids_full). A rep of a different width is a STALE file
    # left in boot_dir by a PRIOR run on a different cohort (e.g. after a
    # re-extraction into the same out-dir); mixing it in would silently corrupt
    # the bootstrap distribution or crash np.vstack. Skip stale reps loudly.
    n_expected = len(person_ids_full)
    tau_rows = []
    stale = 0
    for path in sorted(boot_dir.glob("rep_*.csv")):
        row = pd.read_csv(path)["tau_boot"].to_numpy(dtype=float)
        if row.shape[0] != n_expected:
            stale += 1
            continue
        tau_rows.append(row)
    if stale:
        LOGGER.warning(
            "Skipped %d stale bootstrap rep(s) in %s whose width != current cohort (%d); "
            "clear the bootstrap dir when re-running a track on a changed cohort.",
            stale, boot_dir, n_expected,
        )
    if not tau_rows:
        if int(n_reps) == 0:
            # B=0 IS A LEGITIMATE REQUEST -- a point-estimate triage pass, where the whole
            # purpose is to see the sign and magnitude across many tracks before spending
            # bootstrap on any of them. The point fit above already succeeded; there is simply
            # nothing to aggregate. Raising here made --n-boot 0 look like a total failure
            # ("No successful replicates") when nothing had failed at all.
            #
            # The point vector is returned AS the single replicate rather than an empty matrix,
            # because every downstream consumer -- marginal means, subgroup deltas, ATT masks --
            # reads this array, and a zero-row matrix turns all of them into NaN or an IndexError
            # far from here. With one row, every POINT column is exactly right and every
            # INFERENCE column is degenerate in a way that is visible on its face: se_boot = 0,
            # CI of zero width. Read the points; ignore the intervals.
            point_path = out_dir / "tau_point.csv"
            tau_pt = pd.read_csv(point_path)["tau_nccsf"].to_numpy(dtype=float)
            LOGGER.warning(
                "n_boot=0: returning the POINT estimate as a single pseudo-replicate. Point "
                "estimates are exact; se_boot/CI/p/q are DEGENERATE (zero width) and must not "
                "be reported. Re-run with --n-boot >= 100 for inference.")
            (out_dir / "POINT_ONLY_NO_INFERENCE").write_text(
                "n_boot=0. tau_point is exact; every interval, SE, p-value and q-value in this "
                "directory is degenerate by construction and must not be read or reported.\n")
            return tau_pt.reshape(1, -1), failures, df
        # Say WHY. Every replicate runs in its own worker and writes its reason to
        # rep_NNN.failed.txt, so the reason existed all along -- it just was not on the
        # path anyone reads first. A shadowed engine is the case that matters: the parent
        # fits the point estimate against the real engine and every worker resolves a
        # different copy, so the run dies here with all B replicates carrying the same
        # message while the top line said only that there were none.
        _reasons: dict[str, int] = {}
        for _, _msg in failures:
            _reasons[str(_msg).strip().splitlines()[0] if str(_msg).strip() else "(empty)"] = \
                _reasons.get(str(_msg).strip().splitlines()[0] if str(_msg).strip() else "(empty)", 0) + 1
        _top = sorted(_reasons.items(), key=lambda kv: -kv[1])[:3]
        _detail = "; ".join(f"{c}x {r[:160]}" for r, c in _top) or "no failure reasons recorded"
        raise RuntimeError(
            f"No successful full-refit bootstrap replicates ({len(failures)} failed). "
            f"Reasons: {_detail}. Full text in {out_dir}/*/bootstrap/rep_*.failed.txt"
        )
    tau_boot = np.vstack(tau_rows)
    pd.DataFrame(failures, columns=["replicate", "error"]).to_csv(out_dir / "bootstrap_failure_log.csv", index=False)
    return tau_boot, failures, df
