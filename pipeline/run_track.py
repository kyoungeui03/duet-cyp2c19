#!/usr/bin/env python3
"""DUET v2 — the single unified track pipeline.

ONE path for every track, present and future:

    site extract (v2 endpoint)  ->  NC-CSF  ->  ATE + ATT + @risk (with CI)  ->  subgroup / DiD

The old fixed-horizon endpoint (any event in (index+7, index+horizon], both arms
followed to the horizon regardless of exposure) no longer exists in the codebase.
The DEPTH-v2 exposure-window endpoint is the ONLY endpoint: an ADE counts only
inside the patient's own exposure window (substrate span, capped for co-exposed
patients by the inhibitor span plus that inhibitor's washout) plus a 14-day
ascertainment buffer, with death censoring. It is emitted by ``v2_endpoint_cte``
/ ``v2_event_time_sql`` in ``nccsf_engine.py``. This pipeline still
guards against pre-v2 extracts (CSVs dumped before the v2 migration) and refuses
to run on them, so stale fixed-horizon data fails loudly instead of silently.

Why a single pipeline: earlier extracts of the two positive controls used two
different endpoint definitions, so their numbers were not comparable. Everything
now flows through one definition, one estimator, and one reporting contract.

Both ATE and ATT are always reported (plus @risk when an at-risk column is
given). All three come from the SAME full-refit bootstrap, so their intervals
are mutually consistent.

Usage
-----
    # the paper's primary analysis (registry defaults: B = 1,000, Bayesian bootstrap)
    python pipeline/run_track.py --track ppi_c19i_hypomg --information-set pre_index \
        --prediction-mode oof \
        --cohort aou_cohorts_v2/ppi_c19i_hypomg__pre_index/cohort_model_input.csv \
        --out-dir runs/ppi_c19i_hypomg/primary

Track keys follow <substrate>_<perpetrator>_<ade>: ssri_c19i_qt, diaz_c19i_sed and
ppi_c19i_hypomg, plus the two check settings clop_ppi_mace and amitrip_ppi_conduction.
Each config keeps `legacy_key`, the key of its cohort builder in tracks.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import (  # noqa: E402
    FDR_FAMILY_INCLUDES_GENOTYPE,
    P_PRIMARY,
    P_PRIMARY_CHOICES,
    P_PRIMARY_RULE_VERSION,
    p_floor,
    resolve_p_primary,
    DEFAULT_PREDICTION_MODE,
    PREDICTION_MODES,
    PREDICTION_RULE_VERSION,
    PRIMARY_PREDICTION_MODE,
    assert_prediction_mode_scheme,
    prediction_mode_note,
    resolve_prediction_mode,
    FDR_ALPHA,
    FDR_METHOD_LABELS,
    FDR_METHODS,
    FDR_PRIMARY,
    FDR_RULE_VERSION,
    FOLLOWUP_RULE_VERSION,
    INFORMATION_SETS,
    INFORMATION_SET_VERSION,
    assert_followup_within_hard_stop,
    fdr_rule_note,
    resolve_fdr_primary,
    resolve_information_set,
    truncate_to_horizon,
)

LOGGER = logging.getLogger("duet.v2")

_HERE = Path(__file__).resolve().parent

# Ordinary (nonparametric, i.i.d. row-resample) bootstrap replicate count.
# Every reported interval and p-value is built from these SAME draws, so the
# subgroup / cell / DiD contrasts keep the correlation between their components.
#
# NOTE the resolution limit this imposes. A percentile-bootstrap p with +1
# smoothing cannot fall below 2/(B+1) = 0.0080 at B=250, while Benjamini-Hochberg
# needs the rank-1 p to reach alpha/m. For the clop family sizes (m=14 DiD axes,
# m=56 cells) that threshold is 0.0036 and 0.0009, so a percentile p can NEVER
# clear BH there. `p_norm` (normal approximation on the bootstrap SE) has no such
# floor and is what q is computed from; `p_perc` is reported alongside as the
# exact dual of the percentile interval. See bootstrap_pvalues().
DEFAULT_N_BOOT = 250
# B for the clean rerun. FROZEN 2026-09-26 at 1,000, the planned replicate count
# (2,000 if affordable). It is a named constant rather than a literal on each track
# because the percentile p's resolution floor is 2/(B+1) and every multiplicity threshold is
# read against it -- 0.00995 at B=200, 0.00200 at B=1000 -- so B and the primary p are one
# decision, not two. protocol.p_floor() computes the floor from it.
CLEAN_RERUN_N_BOOT = 1000
# And the scheme the clean rerun uses. `--prediction-mode oof` serves the stage-1
# out-of-fold bridge, which is row-aligned to the TRAINING rows, so it is only definable in
# a replicate whose training rows are the fixed cohort -- which is what `dirichlet`
# (arange(n), weights random) gives and `iid` (duplicates, ~37% absent) does not. Declared
# on the tracks being rerun so the clean run is one flag, and `--resample-scheme iid`
# reproduces the legacy rung of the comparison ladder.
CLEAN_RERUN_RESAMPLE_SCHEME = "dirichlet"


def _load_engine():
    """Import the NC-CSF engine module (nccsf_engine).

    Import it under its REAL module name (with this pipeline/ dir on sys.path)
    rather than a synthetic importlib name. run_full_refit_bootstrap parallelises
    with the loky backend, and its worker processes must be able to RE-IMPORT the
    module that defines the dispatched functions. A synthetic name (e.g.
    'duet_nccsf_engine') is not importable in a fresh worker -> the whole bootstrap
    dies with BrokenProcessPool ("No module named 'duet_nccsf_engine'"). Importing
    by the real file-stem name lets loky workers (which inherit the parent's
    sys.path/PYTHONPATH) reconstruct it.

    ``src`` goes on the path too. The engine's first import is
    ``from duet.pipeline.nccsf_wrapper import ...``, so on a plain checkout with no
    ``pip install`` the engine raises ModuleNotFoundError('duet') -- and it does so at
    FIT time, long after the track registry imported cleanly and the operator concluded
    the environment was fine. Adding it here costs nothing and removes that trap.
    """
    scripts_dir = str(_HERE)
    src_dir = str(_HERE.parent / "src")
    for p in (scripts_dir, src_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        return importlib.import_module("nccsf_engine")
    except Exception as exc:  # pragma: no cover - defensive
        raise ImportError(
            f"cannot import NC-CSF engine nccsf_engine from {scripts_dir}: {exc}"
        ) from exc


def _verify_engine_or_die() -> None:
    """Abort unless external/nccsf carries the required fixes (see pipeline/nccsf_guard.py).

    Fail-closed on the fixes themselves, fail-OPEN if the guard module is somehow
    unavailable: a missing guard must not block a correct engine, but a stale
    engine must never run.
    """
    scripts_dir = str(_HERE)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        from nccsf_guard import verify_nccsf  # type: ignore
    except Exception as exc:  # noqa: BLE001 -- guard absent: warn, do not block
        LOGGER.warning("NC-CSF engine version guard unavailable (%s); skipping the check. "
                       "Run `python pipeline/nccsf_guard.py` to verify manually.", exc)
        return
    report = verify_nccsf()          # raises RuntimeError with instructions if stale
    LOGGER.info("NC-CSF engine verified (commit %s): all required fixes present.",
                report.get("commit") or "unknown")


# ---------------------------------------------------------------------------
# Track configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackConfig:
    """Everything the unified pipeline needs to run one track."""

    key: str
    label: str
    horizon: int
    substrate: tuple[str, ...]
    inhibitors: tuple[str, ...]
    x_cols: tuple[str, ...]
    w_cols: tuple[str, ...]
    z_cols: tuple[str, ...]
    # Naming convention: <substrate_short>_<perpetrator_short>_<ade_short>.
    # `legacy_key` keeps the old internal id so historical profiles/results
    # (profile_track3.json, vumc_result/track3/, NCCSF_*_CI.csv) stay traceable.
    legacy_key: str = ""
    # at-risk genotype indicator column (1 = at-risk). Drives the @risk estimand,
    # the genotype subgroup CATE and the gene axis of the DiD.
    at_risk_col: str | None = None
    # pre-treatment clinical-state columns (1/0) for context subgroups + DiD.
    context_cols: tuple[str, ...] = ()
    # ORDERED metaboliser levels, reported as their own subgroup rows in Table B.
    # (label, axis-spec) where the spec is resolved by derive_context_axis.
    #
    # The binary at_risk_col alone cannot express this. For clop at_risk = NM+IM, so
    # its complement -- the "reference" arm -- pools POOR metabolisers with RAPID and
    # ULTRARAPID ones. Those two groups sit at OPPOSITE ends of the enzyme-activity
    # scale and the phenoconversion hypothesis makes opposite predictions for them
    # (a PM has no CYP2C19 left for the PPI to inhibit; an RM/UM has the most), so
    # pooling them makes the reference arm uninterpretable. Reporting the levels
    # separately keeps the binary DiD contrast intact while showing the reader where
    # each genotype actually sits.
    gene_levels: tuple[tuple[str, str], ...] = ()
    # Which gene_levels label is the MECHANISTIC NULL stratum -- the falsification
    # battery's `nc_population` arm.
    #
    # This must be named here rather than left to prose, because the obvious answer is
    # wrong for a prodrug. The battery's documentation said "restrict to NORMAL
    # metabolizers", which is correct only under the old loss-of-function reading. Under
    # the phenoconversion hypothesis this track actually runs on, NM is INSIDE the
    # at-risk group (cyp2c19_lof = NM+IM), so restricting to NM would have pointed the
    # negative control at the very stratum where the effect is supposed to concentrate,
    # and a "passing" null there would have been evidence AGAINST our own hypothesis.
    # The mechanistic null is POOR metabolism: a PM has no CYP2C19 activity left, so
    # adding a CYP2C19 inhibitor cannot phenoconvert them further and the add-on effect
    # must be ~0. RM_UM is the secondary, weaker null (excess reserve absorbs the
    # inhibition) and is reported by the same three-level split.
    nc_population_level: str = ""
    # ADE family, consumed by pipeline/proxy_rules.py to enforce the negative-control
    # exclusion restrictions. Each family names the measurements that lie on the causal path to
    # that outcome; declaring it is what lets the pipeline REFUSE a W or Z column that sits on
    # that path, instead of leaving the check to review. "none" disables the family rule and
    # must be justified in `notes`.
    ade_family: str = "none"
    # Whether to build the genotype x context 2x2 cells, the DiD contrasts and RERI.
    # OFF for the Discovery tracks: they carry genotype as a COVARIATE and report ONE axis
    # at a time -- a gene ladder or a clinical-context split, never their interaction. The
    # saving is not just runtime. A 2x2 partition costs 4 rows per axis in the cell family
    # plus one DiD test per axis in its own family, and every one of those is multiplicity
    # the subgroup claims then have to pay for. Dropping tests we do not intend to
    # interpret makes the ones we do interpret easier to clear.
    report_did: bool = True
    # Which estimands the SUBGROUP tables carry. The marginal table always reports both.
    subgroup_estimands: tuple[str, ...] = ("CATE", "CATT")
    # A non-empty waiver lets a track run despite failing pipeline/proxy_rules, and records the
    # reason in run_manifest.json so every output carries it. This exists because the rules
    # were written AFTER several tracks had already produced results: blocking them outright
    # would make those results irreproducible, while exempting them silently would hide a
    # defect that changes how the estimate should be read. The waiver text must say what is
    # violated and what it costs.
    proxy_waiver: str = ""
    # estimands to run; both scales are reported when available.
    targets: tuple[str, ...] = ("RMST", "survival.probability")
    # Bootstrap resampling design. "event" is the LEGACY (A, event) 2x2 stratification
    # every existing track was run under, kept as the default so their results
    # reproduce. "iid" is the ordinary nonparametric bootstrap. See
    # nccsf_engine._stratified_resample_indices_np for why the legacy
    # scheme understates every interval: it holds the event count fixed across
    # replicates, which conditions the variance on the outcome.
    resample_scheme: str = "event"
    # Bootstrap replicates for THIS track when --n-boot is not given. Left at the
    # historical 100 for every track whose committed results were produced at 100;
    # clop_ppi_mace is raised to 250. Per-track rather than global so re-running an
    # untouched track still reproduces its published numbers.
    n_boot: int = 100
    notes: str = ""


# Registry. EVERY track -- existing and future -- is declared here and runs
# through the same code path. Adding a track = adding one entry.
TRACKS: dict[str, TrackConfig] = {
    "clop_ppi_mace": TrackConfig(
        key="clop_ppi_mace",
        ade_family="mace",
        legacy_key="n9",
        label="clopidogrel + PPI -> MACE (CYP2C19)",
        horizon=180,
        substrate=("clopidogrel",),
        inhibitors=("omeprazole", "esomeprazole"),
        # X, W and Z were rebuilt after profiling the v9 All of Us extract; see the n9
        # entry in tracks for the evidence behind each change. Summary:
        #   * prior_mi / prior_stroke removed -- both 100% constant, because the
        #     new-onset filter excludes prior MACE and those two ARE MACE components.
        #   * gerd_dx / prior_peptic_ulcer added, so the acid-related indication is
        #     conditioned on and prior H2-blocker use can serve as a Z rather than as
        #     confounding by indication.
        #   * visit_inpatient now comes from visit_occurrence. Declared as a condition
        #     flag it matched nothing and was 100% zero.
        x_cols=(
            "age", "sex", "race_white", "ckd", "cad", "diabetes", "heart_failure", "atrial_fibrillation",
            "gerd_dx", "prior_peptic_ulcer", "aspirin_concurrent", "nsaid_concurrent", "statin_concurrent", "liver_disease", "cyp2c19_activity",
        ),
        # W: chronic-care and screening CONTACTS, not chemistry. The four baseline labs
        # this replaces were 17-36% placeholder, unit-mixed, and carried |corr(W,Y)|
        # under 0.012 -- no information about the confounder, which makes the proximal
        # correction vacuous no matter how clean the values are.
        # Chosen by pipeline/select_proxies.py from the universal panel, on the
        # pre-stated rule: ranked by |corr(W, A | X)| -- outcome-free, and a lower bound
        # on coupling to the unmeasured confounder, since under W1 that association can
        # only travel through U -- then rejected on |corr(W, Y | X, A)| > 0.05, the
        # endpoint family, and prevalence. influenza_vaccine_prior actually ranked FIRST
        # (0.0566) and is excluded on mechanism, not on its number: randomised trials show
        # influenza vaccination reduces cardiovascular events, so it has a direct path to
        # this endpoint. It is now in the `mace` family so the rule rejects it by itself.
        w_cols=("prior_hearing_loss_dx", "prior_cataract_dx", "prior_back_pain_dx"),
        # Z: the one proxy that demonstrably moved treatment (index_year_centered, corr
        # 0.114 given X), the care setting now that it is actually populated, and prior
        # H2-blocker use. Dropped: admit_dow_weekend, which failed to move treatment
        # (0.006) while predicting the outcome (0.091) -- a Z2 violation feeding bias
        # into the bridge; and index_quarter, which moved nothing (0.010).
        # Selected by pipeline/select_proxies.py, ranked by |corr(Z, A | X)| and rejected
        # on |corr(Z, Y | X, A)| > 0.05, both thresholds fixed before the numbers were
        # seen. What survived says something about All of Us: it is Z-poor, and every
        # rejection is instructive.
        #   index_fill_ge90d      REJECTED at 0.0575. Its circular predecessor
        #                         (substrate_supply_ge90, which read the end of all
        #                         coverage) passed at 0.0348 -- the honest index-time
        #                         version fails, because a 90-day fill marks a stable
        #                         chronic patient and that predicts MACE. A confounder,
        #                         not an instrument.
        #   admit_dow_weekend     REJECTED at 0.0922 while moving treatment by 0.001.
        #   index_year_centered   strongest at 0.116, and cleared the screen at 0.0491
        #                         against the 0.05 threshold. Report that margin: it is
        #                         the weakest link in the whole design, because secular
        #                         MACE decline is real and is exactly a Z2 violation.
        #   insurance_medicaid    the one NON-CALENDAR instrument that survives, and the
        #                         cleanest exclusion screen of any candidate (0.0058).
        #                         Only ~38% of the cohort answered the survey, so a 0
        #                         means "not Medicaid OR never asked". That
        #                         misclassification is non-differential, which ATTENUATES
        #                         the measured association rather than manufacturing one
        #                         -- the true Z1 is larger than 0.0435, not smaller. A
        #                         responders-only re-run is a required sensitivity
        #                         analysis; survey_answered is emitted for it.
        # Dropping it would leave all three Z as calendar or enrolment timing, which walks
        # straight into the strongest objection available to a reviewer.
        z_cols=("index_year_centered", "insurance_medicaid", "obs_years_before_index_log"),
        at_risk_col="cyp2c19_lof",
        # CYP2C19 activity scale: PM 0.0, IM 0.5, NM 1.0, RM 1.5, UM 2.0. NM_IM is
        # exactly cyp2c19_lof. Phenoconversion predicts a NON-MONOTONE shape -- PM has no
        # CYP2C19 left for a PPI to take away (the falsification stratum), IM/NM have the
        # most to lose, RM/UM have reserve. Confounding by indication cannot produce that
        # shape; it produces a flat line, which is what the first v9 run showed while its
        # proxies were broken.
        gene_levels=(
            ("PM",    "cyp2c19_activity:[0,0.25]"),
            ("IM",    "cyp2c19_activity:[0.26,0.75]"),
            ("NM",    "cyp2c19_activity:[0.76,1.25]"),
            ("RM_UM", "cyp2c19_activity>=1.5"),
            ("NM_IM", "cyp2c19_lof"),
        ),
        nc_population_level="PM",
        context_cols=(
            "cad", "heart_failure", "atrial_fibrillation", "diabetes", "ckd",
            "gerd_dx", "prior_peptic_ulcer", "aspirin_concurrent", "nsaid_concurrent",
            "visit_inpatient", "visit_emergency", "race_white",
            "sex", "age>=75",
            # Added to satisfy the axis rule: every clinical binary covariate in X is
            # an axis, and age enters through both pre-fixed cut-points.
            "statin_concurrent", "liver_disease", "age>=65",
        ),
        report_did=False,
        resample_scheme="iid",
        n_boot=DEFAULT_N_BOOT,          # 250
        notes=("Chronic: DAPT runs ~12 months, so h=365. Proxies rebuilt from the v9 AoU "
               "profile -- see pipeline/profile_cohort_xwz.py."),
    ),
    "diaz_c19i_sed": TrackConfig(
        key="diaz_c19i_sed",
        ade_family="sedation_falls",
        legacy_key="c3v2",
        label="diazepam + CYP2C19 inhibitor -> oversedation/falls (CYP2C19)",
        # h_cap 60 d, so the horizon is 2/3 of it. It CANNOT equal h_cap: the
        # extraction hard-clips `time` at h_cap, so 0.0% of subjects have follow-up
        # beyond it and the survival.probability CATE collapses to a silent ~0 while
        # RMST carries on looking fine. Measured on the extracted cohort, 59.7% are
        # The horizon IS the estimand and is fixed by the pharmacology, so it does not
        # move; h_cap is the administrative follow-up window and is set to 1.5x it.
        # They must never be EQUAL: the extraction clips `time` at h_cap, so nobody
        # has follow-up beyond the cap and a horizon sitting on it makes the
        # survival.probability CATE a structural ~0 while RMST still looks fine.
        # h_cap=90 d here -- raising the cap rather than lowering the horizon
        # keeps "survival lost over 60 d" as the reported quantity.
        horizon=60,
        substrate=('diazepam',),
        inhibitors=('omeprazole', 'esomeprazole', 'fluvoxamine', 'fluconazole'),
        # COHORT DESIGN v3: |X| = 20 on every CYP2C19 track = fixed 12 + track 8.
# The fixed block is identical across the four; the track block is the endpoint's
# own clinical set plus the labs its physiology names. See tracks._C19_FIXED.
        # The `*_measured` indicators are appended by the extraction for every continuous lab
# and MUST be modelled: sanitize_features median-imputes a missing value, so without
# the flag the model cannot tell a genuinely normal magnesium from one nobody drew --
# and in this cohort most were never drawn. They are not counted toward |X| = 20
# because they are mechanical companions to their lab, not separate constructs.
        # |X| = 20 on every track: a fixed block of 12 plus 8 the endpoint chooses. `*_measured`
# indicators follow their lab and are not counted -- mechanical companions, not constructs.
        x_cols=(
            "age",
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "prior_med_count_log",
            "prior_visit_count_log",
            "cyp2c19_activity",
            "other_benzodiazepine_concurrent",
            "opioid_concurrent",
            "z_hypnotic_concurrent",
            "dementia",
            "gerd_dx",
            "depression_dx",
            "alt_baseline_log",
            "albumin_baseline",
            "alt_baseline_log_measured",
            "albumin_baseline_measured",
        ),
        w_cols=(
            "screening_mammography_prior", "prior_dermatitis_dx", "dental_visit_prior",
        ),
        z_cols=(
            "index_year_centered", "index_fill_ge90d", "language_english",
        ),
        at_risk_col="cyp2c19_lof",
        gene_levels=(
            ("PM", "cyp2c19_activity:[0,0.25]"),
            ("IM", "cyp2c19_activity:[0.26,0.75]"),
            ("NM", "cyp2c19_activity:[0.76,1.25]"),
            ("RM_UM", "cyp2c19_activity>=1.5"),
            ("NM_IM", "cyp2c19_lof"),
        ),
        nc_population_level="PM",
        # Context axes are a SUBSET OF X by construction, both directions: every clinical
# binary in X becomes an axis (no selective reporting), and no axis sits outside X
# (an unadjusted stratum cannot separate effect modification from confounding).
        # Context axes are a SUBSET OF X in both directions: every clinical binary in X becomes an
# axis, and no axis sits outside X, because an unadjusted stratum cannot separate effect
# modification from confounding. Potency tier is NOT here -- see --perp-tier.
        context_cols=(
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "other_benzodiazepine_concurrent",
            "opioid_concurrent",
            "z_hypnotic_concurrent",
            "dementia",
            "gerd_dx",
            "depression_dx",
            "age>=65",
            "age>=75",
        ),
        # CATE only in the subgroup tables: a stratum CATT here is 30-100 people.
        subgroup_estimands=("CATE",),
        report_did=False,
        resample_scheme=CLEAN_RERUN_RESAMPLE_SCHEME,
        n_boot=CLEAN_RERUN_N_BOOT,   # clean rerun; the legacy runs used 200
        notes=(
            "AoU/VUMC-buildable design. `fall_fracture_history` is NOT a context axis: the v2 SQL "
            "excludes prior-ADE patients, so a history-of-falls axis would be constant."),
    ),
    "ssri_c19i_qt": TrackConfig(
        key="ssri_c19i_qt",
        ade_family="qt_cardiac",
        legacy_key="n6",
        label="citalopram/escitalopram + CYP2C19 inhibitor -> QT prolongation/torsade (CYP2C19)",
        # 60, with h_cap back at 90 (180 was tried and reverted -- see screen_candidates). The
        # horizon must sit INSIDE follow-up: at the cap, both arms pin to the KM tail and the
        # survival.probability CATE collapses to a silent ~0, which is what "S(90) degenerate"
        # meant. RMST and survival.probability read this same number; one horizon, never two.
        horizon=60,
        substrate=("citalopram", "escitalopram"),
        inhibitors=("omeprazole", "esomeprazole", "fluvoxamine", "fluconazole"),
        # COHORT DESIGN v3: |X| = 20 on every CYP2C19 track = fixed 12 + track 8.
# The fixed block is identical across the four; the track block is the endpoint's
# own clinical set plus the labs its physiology names. See tracks._C19_FIXED.
        # The `*_measured` indicators are appended by the extraction for every continuous lab
# and MUST be modelled: sanitize_features median-imputes a missing value, so without
# the flag the model cannot tell a genuinely normal magnesium from one nobody drew --
# and in this cohort most were never drawn. They are not counted toward |X| = 20
# because they are mechanical companions to their lab, not separate constructs.
        # |X| = 20 on every track: a fixed block of 12 plus 8 the endpoint chooses. `*_measured`
# indicators follow their lab and are not counted -- mechanical companions, not constructs.
        x_cols=(
            "age",
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "prior_med_count_log",
            "prior_visit_count_log",
            "cyp2c19_activity",
            "cardiac_comorbidity",
            "electrolyte_disturbance",
            "diuretic_concurrent",
            "qt_drug_concurrent",
            "gerd_dx",
            "potassium_baseline",
            "calcium_baseline",
            "magnesium_baseline",
            "potassium_baseline_measured",
            "calcium_baseline_measured",
            "magnesium_baseline_measured",
        ),
        # W is UNDER-SPECIFIED at one column after the move, and the track carries a
        # waiver saying so. A QT endpoint needs proxies with no repolarisation pathway
        # at all; request from the site: incident_cataract_dx, incident_osteoarthritis_dx,
        # incident_hearing_loss_dx, screening_colonoscopy_receipt, dental_visit_prior.
        w_cols=(
            "prior_dermatitis_dx", "screening_colonoscopy_prior", "screening_mammography_prior",
        ),
        z_cols=(
            "index_year_centered", "language_english", "insurance_private",
        ),
        at_risk_col="cyp2c19_lof",
        # The four already-wired axes are the classical torsade risk factors and they
        # are the strongest signal in the whole program; the rest are added because the
        # extract carries them and a referee will ask whether the effect is specific to
        # the repolarisation-reserve axes or just tracks general illness.
        # Context axes are a SUBSET OF X by construction, both directions: every clinical
# binary in X becomes an axis (no selective reporting), and no axis sits outside X
# (an unadjusted stratum cannot separate effect modification from confounding).
        # Context axes are a SUBSET OF X in both directions: every clinical binary in X becomes an
# axis, and no axis sits outside X, because an unadjusted stratum cannot separate effect
# modification from confounding. Potency tier is NOT here -- see --perp-tier.
        context_cols=(
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "cardiac_comorbidity",
            "electrolyte_disturbance",
            "diuretic_concurrent",
            "qt_drug_concurrent",
            "gerd_dx",
            "age>=65",
            "age>=75",
            "substrate_citalopram",
        ),
        gene_levels=(
            ("PM",    "cyp2c19_activity:[0,0.25]"),
            ("IM",    "cyp2c19_activity:[0.26,0.75]"),
            ("NM",    "cyp2c19_activity:[0.76,1.25]"),
            ("RM_UM", "cyp2c19_activity>=1.5"),
            ("NM_IM", "cyp2c19_lof"),
        ),
        nc_population_level="PM",
        notes="Dose-dependent QT/torsade from CYP2C19-mediated (es)citalopram accumulation; acute, so h=90. NOTE: torsade is a rare event -> at-risk cells are likely thin (power-limited).",
        # Unified with every other track: ordinary i.i.d. bootstrap at B=250. The legacy
        # (A, event) scheme held the event count fixed across replicates, computing the
        # variance conditional on the outcome and understating the SD 1.74x on a cohort
        # this size. Expect every interval here to WIDEN relative to the published run.
        # CATE only in the subgroup tables: a stratum CATT here is 30-100 people.
        subgroup_estimands=("CATE",),
        report_did=False,
        resample_scheme=CLEAN_RERUN_RESAMPLE_SCHEME,
        n_boot=CLEAN_RERUN_N_BOOT,   # clean rerun; the legacy runs used 200
    ),
    "ppi_c19i_hypomg": TrackConfig(
        key="ppi_c19i_hypomg",
        ade_family="electrolyte",
        legacy_key="ppi_c19i_hypomg",
        label="PPI + CYP2C19 inhibitor -> hypomagnesemia (CYP2C19)",
        # h=90, h_cap=135 (was 180/270) -- see notes for the sweep that moved it.
        # horizon and h_cap must never be EQUAL: the extraction hard-clips `time` at h_cap,
        # so nobody has follow-up past it and a horizon sitting on the cap makes the
        # survival.probability CATE a structural ~0 while RMST still looks fine.
        horizon=90,
        substrate=('omeprazole', 'esomeprazole', 'lansoprazole', 'pantoprazole'),
        inhibitors=('fluvoxamine', 'fluoxetine', 'fluconazole', 'voriconazole', 'cimetidine', 'ticlopidine', 'modafinil', 'felbamate'),
        # COHORT DESIGN v3: |X| = 20 on every CYP2C19 track = fixed 12 + track 8.
# The fixed block is identical across the four; the track block is the endpoint's
# own clinical set plus the labs its physiology names. See tracks._C19_FIXED.
        # The `*_measured` indicators are appended by the extraction for every continuous lab
# and MUST be modelled: sanitize_features median-imputes a missing value, so without
# the flag the model cannot tell a genuinely normal magnesium from one nobody drew --
# and in this cohort most were never drawn. They are not counted toward |X| = 20
# because they are mechanical companions to their lab, not separate constructs.
        # |X| = 20 on every track: a fixed block of 12 plus 8 the endpoint chooses. `*_measured`
# indicators follow their lab and are not counted -- mechanical companions, not constructs.
        x_cols=(
            "age",
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "prior_med_count_log",
            "prior_visit_count_log",
            "cyp2c19_activity",
            "diabetes",
            "diarrhea_ibd_shortbowel",
            "loop_diuretic_concurrent",
            "thiazide_concurrent",
            "h2_concurrent",
            "magnesium_baseline",
            "potassium_baseline",
            "egfr_baseline",
            "magnesium_baseline_measured",
            "potassium_baseline_measured",
            "egfr_baseline_measured",
        ),
        # Colonoscopy came out of W: bowel prep is an osmotic purge and a documented cause of
        # hypomagnesaemia, so it has a direct arrow into this endpoint.
        #
        # The replacement is NOT osteoarthritis, which was the obvious-looking choice and is
        # wrong here: OA is treated with NSAIDs and an NSAID is why a large share of this
        # cohort is on a PPI at all, so on THIS track it is an indication for the substrate
        # and select_proxies rejects it. Nor glaucoma, whose treatment includes carbonic
        # anhydrase inhibitors, and those cause hypokalaemia and acidosis -- an electrolyte
        # arrow. Mammography is a screening procedure rather than a disease, so it has no
        # pathophysiology to connect to magnesium at all, and it still carries the
        # healthcare-contact signal that is the confounding channel a W exists to proxy.
        #
        # This note sits OUTSIDE the tuple on purpose: write_back_proxies rewrites the whole
        # parenthesised span of the W and Z fields, so anything placed inside one is erased
        # the next time selection runs.
        w_cols=(
            "prior_cataract_dx", "dental_visit_prior", "screening_mammography_prior",
        ),
        z_cols=(
            "obs_years_before_index_log", "language_english", "index_year_centered",
        ),
        at_risk_col="cyp2c19_functional",
        gene_levels=(
            ("PM", "cyp2c19_activity:[0,0.25]"),
            ("IM", "cyp2c19_activity:[0.26,0.75]"),
            ("NM", "cyp2c19_activity:[0.76,1.25]"),
            ("RM_UM", "cyp2c19_activity>=1.5"),
            ("NM_IM", "cyp2c19_lof"),
        ),
        nc_population_level="PM",
        # EVERY clinical column this cohort carries, not a chosen six. The selection was
        # the risk: picking six axes in advance is a bet on which context unmasks the harm,
        # and a wrong bet is invisible -- the run simply never estimates the stratum. Since
        # cell_report suppresses a thin cell and add_fdr counts only finite p-values, an
        # axis that turns out too small costs nothing and does not enlarge the FDR family,
        # so there is no reason to leave any out. What stays out are the baseline LABS:
        # unmeasured values are median-imputed, so a threshold on one splits on who got a
        # panel, not on who was hypomagnesaemic.
        # Context axes are a SUBSET OF X by construction, both directions: every clinical
# binary in X becomes an axis (no selective reporting), and no axis sits outside X
# (an unadjusted stratum cannot separate effect modification from confounding).
        # Context axes are a SUBSET OF X in both directions: every clinical binary in X becomes an
# axis, and no axis sits outside X, because an unadjusted stratum cannot separate effect
# modification from confounding. Potency tier is NOT here -- see --perp-tier.
        context_cols=(
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "diabetes",
            "diarrhea_ibd_shortbowel",
            "loop_diuretic_concurrent",
            "thiazide_concurrent",
            "h2_concurrent",
            "age>=65",
            "age>=75",
            "substrate_omeprazole",
        ),
        # CATE only in the subgroup tables: a stratum CATT here is 30-100 people.
        subgroup_estimands=("CATE",),
        report_did=False,
        resample_scheme=CLEAN_RERUN_RESAMPLE_SCHEME,
        n_boot=CLEAN_RERUN_N_BOOT,   # clean rerun; the legacy runs used 200
        notes=(
            "h=90, h_cap=135, lowered from 180/270 on the h_cap sweep. Hypomagnesaemia is a "
            "chronic endpoint and the natural history argues for months, but the EXPOSURE is "
            "not chronic: the treated window has a median of 55 days, closed by the end of "
            "co-exposure rather than by the cap, and the cap does not move it (55 d at every "
            "cap from 60 to 270). Sweeping h_cap 60->270 moved treated events 82 -> 88, so a "
            "180-day horizon buys about five events while evaluating survival more than three "
            "times past the median treated window, on the ~12% of the arm still under "
            "observation there, against a control arm running the full 270. h=90 sits just "
            "past the median window and keeps 84 of the 88 events that exist at any cap. "
            "The >=90-day continuous-PPI requirement from the VUMC spec is NOT imposed by the "
            "builder; apply it at analysis time or accept a broader cohort."),
    ),
    "amitrip_ppi_conduction": TrackConfig(
        key="amitrip_ppi_conduction",
        ade_family="anticholinergic",
        legacy_key="amitrip_ppi_c19",
        label="tertiary-amine TCAs + CYP2C19 inhibitor -> anticholinergic / CNS / falls",
        horizon=90,  # WAS 90 == h_cap, which makes survival.probability degenerate BY
                     # CONSTRUCTION: the extraction clips `time` at h_cap, so nobody has
                     # follow-up past it and the guard raises. This track could never have
                     # run. h_cap stays 90, so 60 restores the 2/3 ratio the other three use
                     # -- and is right on mechanism too (amitriptyline t1/2 10-28h plus
                     # nortriptyline 18-44h reach a new steady state in about a week).
        substrate=('amitriptyline',),
        inhibitors=('omeprazole', 'esomeprazole'),
        # COHORT DESIGN v3: |X| = 20 on every CYP2C19 track = fixed 12 + track 8.
# The fixed block is identical across the four; the track block is the endpoint's
# own clinical set plus the labs its physiology names. See tracks._C19_FIXED.
        # The `*_measured` indicators are appended by the extraction for every continuous lab
# and MUST be modelled: sanitize_features median-imputes a missing value, so without
# the flag the model cannot tell a genuinely normal magnesium from one nobody drew --
# and in this cohort most were never drawn. They are not counted toward |X| = 20
# because they are mechanical companions to their lab, not separate constructs.
        # |X| = 20 on every track: a fixed block of 12 plus 8 the endpoint chooses. `*_measured`
# indicators follow their lab and are not counted -- mechanical companions, not constructs.
        x_cols=(
            "age",
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "prior_med_count_log",
            "prior_visit_count_log",
            "cyp2c19_activity",
            "anticholinergic_concurrent",
            "opioid_concurrent",
            "benzodiazepine_concurrent",
            "dementia",
            "depression_dx",
            "gerd_dx",
            "cyp2d6_inhibitor_concurrent",
            "egfr_baseline",
            "egfr_baseline_measured",
        ),
        w_cols=(
            "prior_dermatitis_dx", "screening_mammography_prior", "prior_cataract_dx",
        ),
        # PLACEHOLDER pending selection. visit_emergency moved into the v3 fixed covariate
        # block, so X and Z overlap and _assert_proxy_rules raises on R1. NOTE for future
        # edits: prepare_tracks rewrites these tuples with `^ {8}z_cols=\([^)]*\),`, so a
        # comment placed INSIDE the tuple containing a close-paren silently defeats the
        # write-back -- which is exactly what happened on the first v3 run.
        z_cols=(
            "language_english", "insurance_private", "education_college",
        ),
        at_risk_col="cyp2c19_lof",
        gene_levels=(
            ("PM", "cyp2c19_activity:[0,0.25]"),
            ("IM", "cyp2c19_activity:[0.26,0.75]"),
            ("NM", "cyp2c19_activity:[0.76,1.25]"),
            ("RM_UM", "cyp2c19_activity>=1.5"),
            ("NM_IM", "cyp2c19_lof"),
        ),
        nc_population_level="PM",
        # Context axes are a SUBSET OF X by construction, both directions: every clinical
# binary in X becomes an axis (no selective reporting), and no axis sits outside X
# (an unadjusted stratum cannot separate effect modification from confounding).
        # Context axes are a SUBSET OF X in both directions: every clinical binary in X becomes an
# axis, and no axis sits outside X, because an unadjusted stratum cannot separate effect
# modification from confounding. Potency tier is NOT here -- see --perp-tier.
        context_cols=(
            "sex",
            "race_white",
            "ckd",
            "liver_disease",
            "fungal_infection_dx",
            "alcohol_use_disorder",
            "visit_inpatient",
            "visit_emergency",
            "anticholinergic_concurrent",
            "opioid_concurrent",
            "benzodiazepine_concurrent",
            "dementia",
            "depression_dx",
            "gerd_dx",
            "cyp2d6_inhibitor_concurrent",
            "age>=65",
            "age>=75",
            "substrate_amitriptyline",
        ),
        report_did=False,
        resample_scheme=CLEAN_RERUN_RESAMPLE_SCHEME,
        # BOTH OF THESE WERE INHERITED DEFAULTS AND BOTH WERE WRONG FOR THIS TRACK. The other
        # three set them explicitly, so this one silently ran at B=250 with a CATT it does not
        # report. B enters the percentile-p floor 2/(B+1) and the BCa headroom rule was checked
        # at 200, so one track at 250 makes those two numbers track-specific for no gain; and
        # ATT is not reported anywhere, while carrying it means every report has to filter the
        # rows back out by hand -- which is how clop's marginal row came out as CATT and left
        # its Overall table empty.
        n_boot=CLEAN_RERUN_N_BOOT,
        subgroup_estimands=("CATE",),
        notes=(
            "PRIMARY endpoint at VUMC is QRS>120ms / QTc>500ms on ECG; AoU carries very few ECG "
            "measurements, so the diagnosis proxy is what this builds. CYP2D6 is on the causal path "
            "(it clears nortriptyline) and enters as a concomitant-inhibitor flag."),
    ),
}


# ---------------------------------------------------------------------------
# Load + validate (v2 endpoint is mandatory)
# ---------------------------------------------------------------------------
REQUIRED_BASE = ("person_id", "A", "event", "time")


class NaiveEndpointError(RuntimeError):
    """Raised when a cohort was not built with the DEPTH-v2 endpoint."""


def _provenance(cfg: TrackConfig, *, n_boot: int, seed: int, resample_scheme: str,
                cohort_path: Path, followup_diag: dict | None,
                information_set: str | None = None,
                fdr_primary: str | None = None,
                restrict_diag: dict | None = None,
                endpoint_variant: dict | None = None,
                prediction_mode: str | None = None,
                p_primary: str | None = None) -> dict:
    """Everything needed to tie a result file back to the code and data that made it.

    The supplement to the first submission had to say that execution provenance "must connect
    the cohort definitions, historical vocabularies, phenotype inputs, engine version and
    aggregate exports" and that "this connection is incomplete". It was incomplete because
    nothing recorded it at run time. This does.

    `code_dirty` is not decoration. A commit hash on a dirty working tree names a commit the
    run did not use, which is worse than no hash at all: it looks reproducible and is not.
    """
    import datetime as _dt
    import subprocess as _sp

    def _git(*args: str, cwd: Path | None = None) -> str | None:
        try:
            return _sp.run(("git", *args), cwd=str(cwd or _HERE), capture_output=True,
                           text=True, timeout=10, check=True).stdout.strip()
        except Exception:  # noqa: BLE001  (git absent, or not a repo -- record None)
            return None

    engine_root = os.environ.get("NCCSF_ROOT") or str(_HERE.parent / "external" / "nccsf")
    engine_dir = Path(engine_root)
    cohort = Path(cohort_path)
    try:
        st = cohort.stat()
        cohort_meta = {"path": cohort.name, "bytes": int(st.st_size),
                       "mtime_utc": _dt.datetime.fromtimestamp(
                           st.st_mtime, _dt.timezone.utc).isoformat()}
    except OSError:
        cohort_meta = {"path": str(cohort), "bytes": None, "mtime_utc": None}

    dirty = _git("status", "--porcelain")
    _iset, _ioff = resolve_information_set(information_set)
    _fdr_pri, _fdr_sec = resolve_fdr_primary(fdr_primary)
    _pm, _pms = resolve_prediction_mode(prediction_mode)
    _p_pri, _p_sec = resolve_p_primary(p_primary)
    return {
        "run_date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "code_hash": _git("rev-parse", "HEAD"),
        "code_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # None = git unavailable; True = uncommitted changes were present AT RUN TIME.
        "code_dirty": None if dirty is None else bool(dirty),
        "engine_hash": _git("rev-parse", "HEAD", cwd=engine_dir) if engine_dir.exists() else None,
        "engine_path": str(engine_dir),
        "python": sys.version.split()[0],
        "seed": int(seed),
        "n_boot": int(n_boot),
        "resample_scheme": resample_scheme,
        "cohort": cohort_meta,
        "exposure_definition": {
            "substrate": list(cfg.substrate),
            "inhibitors": list(cfg.inhibitors),
            # The window is NO LONGER a constant. This field said "index +/- 10 d"
            # unconditionally, which under a pre-index information set would have described
            # a definition the cohort was not built with.
            "information_set": _iset,
            "information_set_version": INFORMATION_SET_VERSION,
            "window_offsets_days": {k: int(v) for k, v in sorted(_ioff.items())},
            "note": (f"A = qualifying inhibitor interval with start_date <= index"
                     f"{_ioff['exposure_start_max']:+d}d AND end_date >= index"
                     f"{_ioff['exposure_end_min']:+d}d. Concomitant-drug covariates active "
                     f"between index{_ioff['drug_end_min']:+d}d and index"
                     f"{_ioff['drug_start_max']:+d}d; care-setting covariates from a visit "
                     f"starting index{_ioff['visit_start_lo']:+d}d .. index"
                     f"{_ioff['visit_start_hi']:+d}d. The authoritative ingredient list and "
                     "windows are the ones the extraction SQL rendered; this field is the "
                     "fit-side registry copy."),
        },
        "outcome_definition": {
            "horizon_days": float(cfg.horizon),
            "h_cap_days": _track_h_cap(cfg),
            "ascertainment_buffer_days": 14,
            "death": "censors (not a competing event)",
            "followup_rule": FOLLOWUP_RULE_VERSION,
            "followup_rule_note": (
                "followup_end = LEAST(soft_stop + buffer, hard_stop); "
                "hard_stop = LEAST(index + h_cap, death, observation end); "
                "soft_stop = co_active_end + washout. Event dates are used as recorded and "
                "an event after the horizon is a non-event for that analysis."),
        },
        "followup_diagnostics": followup_diag,
        # The multiplicity rule is part of the result, not of the reader's interpretation.
        # It was previously stated only inside a prose string in `inference.q`, which the
        # manuscript and three downstream scripts each read differently.
        # A DECLARED restriction changes the population, so a result file has to carry it.
        # `None` means the full analysed cohort.
        "cohort_restriction": restrict_diag,
        # A REBUILT ENDPOINT CHANGES WHAT THE NUMBER MEANS, so it is recorded next to the
        # rule that produced it. Without this a --followup itt run and the primary run are
        # two files with the same shape and no way to tell them apart.
        "endpoint_variant": endpoint_variant,
        # WHICH nuisance every reported tau was built from. Not a detail: under
        # `production` two thirds of each patient's own bridge is in-sample, so tau_hat(x_i)
        # depends on y_i. A result file has to say which it is.
        "prediction": {
            "mode": _pm,
            "bridge": _pms["bridge"],
            "forest": _pms["forest"],
            "rule_version": PREDICTION_RULE_VERSION,
            "required_resample_scheme": _pms["requires_scheme"],
            "note": prediction_mode_note(prediction_mode),
        },
        "multiplicity": {
            "primary": _fdr_pri,
            "primary_label": FDR_METHOD_LABELS[_fdr_pri],
            "sensitivity": _fdr_sec,
            "sensitivity_label": FDR_METHOD_LABELS[_fdr_sec],
            "alpha": float(FDR_ALPHA),
            "rule_version": FDR_RULE_VERSION,
            "note": fdr_rule_note(fdr_primary),
            # WHICH p the corrections are applied to, and what that p can resolve at this B.
            # The floor is not a footnote: below 2/(B+1) the percentile p cannot go however
            # strong the effect, so it bounds what any correction can return.
            "p_primary": _p_pri,
            "p_secondary": _p_sec,
            "p_primary_rule_version": P_PRIMARY_RULE_VERSION,
            "p_perc_floor_at_this_B": float(p_floor(n_boot)),
            "family_includes_genotype": bool(FDR_FAMILY_INCLUDES_GENOTYPE),
        },
    }


def _track_h_cap(cfg: TrackConfig) -> float:
    """The extraction's administrative cap for this track, read from the candidate registry.

    `TrackConfig` carries the reporting `horizon`; `h_cap` lives in tracks.CANDIDATES
    because it belongs to the extraction rather than the fit. Only used for a diagnostic
    message, so a missing registry must not stop a run.
    """
    try:
        import tracks as _dt  # noqa: PLC0415  (optional, diagnostic only)
        return float(_dt.CANDIDATES[getattr(cfg, "legacy_key", "") or cfg.key]["h_cap"])
    except Exception:  # noqa: BLE001
        return float("nan")


def _assert_information_set(path: Path, cfg: TrackConfig,
                            information_set: str | None) -> None:
    """Refuse a cohort that was extracted under a different information set.

    The preset changes WHO is treated and WHAT the baseline covariates say, but it changes
    no column name, no row count contract and nothing else this loader inspects -- so a
    cohort built under `legacy_pm10` fits perfectly well while a run labelled `pre_index`
    writes it up as the primary analysis. Nothing downstream could detect that. The
    extraction records its preset in `cohort_spec.json` beside the CSV, so compare.

    A missing spec file is a WARNING, not a failure: the VUMC extract arrives as a bare CSV
    from the enclave and has no spec beside it. The SQL that produced it carries the preset
    as a header comment, and that header identifies it.
    """
    want, want_off = resolve_information_set(information_set)

    # THE DIRECTORY NAME IS EVIDENCE. prepare_tracks writes `<track>__<preset>[__<variant>]`,
    # so a preset in the path is a claim about the cohort -- and for a bare enclave extract
    # with no spec file it is the ONLY claim there is, which is why the warning below was not
    # enough on its own: a CSV sitting in a `__pre_index` directory, fitted with the flag
    # omitted, would be written up as legacy_pm10 with nothing downstream able to show it.
    # Paths with no preset segment (a run directory, a scratch copy) are unaffected.
    from_name = next((part for part in path.parent.name.split("__")[1:]
                      if part in INFORMATION_SETS), None)
    if from_name and from_name != want:
        raise ValueError(
            f"[{cfg.key}] information-set MISMATCH: the cohort directory is named "
            f"{path.parent.name!r}, which says {from_name!r}, but this fit was asked for "
            f"{want!r}. Fit with --information-set {from_name}, or point --cohort at the "
            f"{want!r} extraction.")

    spec_f = path.parent / "cohort_spec.json"
    if not spec_f.exists():
        LOGGER.warning(
            "[%s] no cohort_spec.json beside %s, so the information set cannot be verified. "
            "This run is LABELLED %r; confirm the extraction SQL's header comment says the "
            "same before reporting it.", cfg.key, path.name, want)
        return
    try:
        have = json.loads(spec_f.read_text())
    except Exception as exc:                                        # noqa: BLE001
        LOGGER.warning("[%s] unreadable cohort_spec.json (%s); information set unverified.",
                       cfg.key, str(exc)[:80])
        return
    got = have.get("information_set")
    if got is None:
        LOGGER.warning(
            "[%s] cohort_spec.json predates information sets (no `information_set` key), so "
            "this cohort was extracted under the %s windows. It is being fitted as %r.",
            cfg.key, "+-10d/+-7d (legacy_pm10)", want)
        return
    if got != want:
        raise ValueError(
            f"[{cfg.key}] information-set MISMATCH: the cohort at {path} was extracted under "
            f"{got!r} but this fit was asked for {want!r}. The two differ in who is treated "
            f"and in what the baseline covariates say, and nothing downstream would show it "
            f"-- the run would complete and report {want!r} windows it does not have. "
            f"Re-extract with --information-set {want}, or fit with --information-set {got}.")
    got_off = have.get("information_set_offsets")
    if got_off is not None:
        norm = {k: int(v) for k, v in got_off.items()}
        if norm != {k: int(v) for k, v in want_off.items()}:
            raise ValueError(
                f"[{cfg.key}] information set {want!r} names the same preset in the cohort "
                f"spec and in the current code, but its OFFSETS differ: cohort {norm} vs "
                f"code {want_off}. A preset was edited in place after this cohort was "
                f"extracted. Re-extract, or restore the offsets.")


def load_cohort(path: Path, cfg: TrackConfig, *, manifest: Path | None = None,
                information_set: str | None = None,
                restrict: str | None = None,
                followup: str = "as_treated",
                drop_ade_components: tuple[str, ...] = ()) -> pd.DataFrame:
    """Load a site extract and refuse anything that is not a v2 endpoint."""
    # Accept a str as well as a Path. Every guard below navigates the cohort's DIRECTORY
    # (cohort_spec.json, the preset token in the folder name), so a bare string used to die
    # on `.parent` several frames in, with an AttributeError that said nothing about cohorts.
    path = Path(path)
    _assert_information_set(path, cfg, information_set)
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_BASE if c not in df.columns]
    if missing:
        raise ValueError(f"cohort is missing required columns: {missing}")

    feature_cols = list(cfg.x_cols) + list(cfg.w_cols) + list(cfg.z_cols)
    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError(
            f"cohort is missing {len(missing_feats)} X/W/Z columns required by track "
            f"'{cfg.key}': {missing_feats}"
        )
    # The at-risk genotype column is REQUIRED, not optional. It was previously
    # unchecked (it is not an x_col for every track), and run_track degrades to
    # at_risk=None on a single warning -- so an extract that lost the genotype call
    # would still produce headline_estimands.csv and run_manifest.json looking
    # completely normal, while the @risk estimand, every genotype subgroup, all the
    # 2x2 cells, the DiD and the RERI silently vanished. Fail loudly instead: the
    # gene axis IS the study.
    # Context axes are part of the frozen design: the FDR family is the overall row plus the
    # live axes, so an axis that is quietly absent changes m and therefore every q. A skipped
    # axis leaves a warning in a log nobody reads; refuse instead.
    ctx_base = []
    for spec in cfg.context_cols:
        base = re.split(r"[<>=!]", str(spec), maxsplit=1)[0].strip()
        if base and base not in df.columns:
            ctx_base.append((spec, base))
    if ctx_base:
        raise ValueError(
            f"cohort is missing {len(ctx_base)} context-axis column(s) required by track "
            f"'{cfg.key}': {[b for _, b in ctx_base]}. The FDR family is the overall row plus "
            f"the live axes, so a missing axis silently changes m and every q. Supply the "
            f"column, or remove the axis from the registry deliberately."
        )
    if cfg.at_risk_col and cfg.at_risk_col not in df.columns:
        raise ValueError(
            f"cohort is missing the at-risk genotype column '{cfg.at_risk_col}' required "
            f"by track '{cfg.key}'. Without it there is no gene axis, so no @risk "
            f"estimand, no genotype subgroup, no 2x2 cells, no DiD and no RERI."
        )

    _assert_v2_endpoint(df, cfg, manifest=manifest)
    _assert_proxy_rules(df, cfg)

    n0 = len(df)
    df = df.dropna(subset=list(REQUIRED_BASE)).reset_index(drop=True)
    if len(df) < n0:
        LOGGER.warning("dropped %d rows with missing person_id/A/event/time", n0 - len(df))
    if restrict:
        # A DECLARED cohort restriction, e.g. --restrict "mg_test_post90_any == 1" for the
        # restrict-to-tested sensitivity: an endpoint that can only be diagnosed by a lab is
        # ascertained only in people who get the lab. Applied BEFORE median imputation so the
        # medians are those of the analysed cohort, and before the follow-up audit so the
        # diagnostics describe the rows that were actually fitted.
        n_before = len(df)
        ev_before = int(pd.to_numeric(df["event"], errors="coerce").fillna(0).sum())
        try:
            keep = df.eval(restrict)
        except Exception as exc:                                    # noqa: BLE001
            raise ValueError(
                f"[{cfg.key}] --restrict {restrict!r} could not be evaluated against this "
                f"cohort ({type(exc).__name__}: {str(exc)[:120]}). It must be a pandas "
                f"`eval` expression over emitted columns.") from exc
        keep = pd.Series(keep).fillna(False).astype(bool)
        df = df.loc[keep.to_numpy()].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"[{cfg.key}] --restrict {restrict!r} kept 0 of {n_before} rows.")
        ev_after = int(pd.to_numeric(df["event"], errors="coerce").fillna(0).sum())
        LOGGER.warning(
            "[%s] COHORT RESTRICTED by %r: %d -> %d rows (%.1f%% kept), events %d -> %d. "
            "This is a SENSITIVITY analysis on a different population and must not be "
            "pooled with the unrestricted run.",
            cfg.key, restrict, n_before, len(df), 100 * len(df) / max(n_before, 1),
            ev_before, ev_after)
        df.attrs["restrict"] = {
            "expr": restrict, "n_before": int(n_before), "n_after": int(len(df)),
            "n_events_before": ev_before, "n_events_after": ev_after,
            "frac_kept": round(len(df) / max(n_before, 1), 6),
        }
    # ENDPOINT VARIANTS, both from the co-author robustness review and both derivable from this
    # extract: intention-to-treat follow-up, and the composite with a component removed
    # (QT without syncope, the largest component of the composite). Applied after --restrict so
    # the rebuild describes the analysed population, and before imputation so the medians
    # and the follow-up audit describe the rows actually fitted.
    if followup != "as_treated" or drop_ade_components:
        from endpoint_variants import redefine
        df, _ep = redefine(df, horizon=int(cfg.horizon), followup=followup,
                           drop_components=tuple(drop_ade_components))
        LOGGER.warning(
            "[%s] ENDPOINT REBUILT: followup=%s dropped=%s -- events %d -> %d, mean "
            "follow-up %.1f -> %.1f d. This is a DIFFERENT endpoint and must be reported "
            "beside the primary, never pooled with it.",
            cfg.key, _ep["followup"], _ep["dropped_components"] or "none",
            _ep["events_before"], _ep["events_after"],
            _ep["mean_time_before"], _ep["mean_time_after"])
        df.attrs["endpoint_variant"] = _ep
    df = _impute_feature_medians(df, cfg)
    return df


def _impute_feature_medians(df: pd.DataFrame, cfg: TrackConfig) -> pd.DataFrame:
    """Median-impute X/W/Z so a site's raw extract reaches the model like AoU's does.

    The cohort SQL emits a lab that was never ordered as a raw NULL -- deliberately, so the
    value column is not a fabricated default and the companion ``*_measured`` flag carries
    the missingness as its own covariate. On All of Us that NULL never survives to disk:
    ``build_or_load_cohort`` in the engine calls ``sanitize_features`` and only *then* writes
    ``cohort_model_input.csv``, so the AoU extract this runner reads is already imputed. A
    second site runs the rendered SQL directly and writes the CSV itself, and
    that step does not exist there -- the NULLs arrive intact, ``matrices_from_df`` refuses
    any non-finite X, and the only way to start the fit is to drop the offending columns.
    That is exactly how the VUMC ssri run came to fit 17 X columns against All of Us' 23.

    Imputing here closes that gap at the one point both sites pass through, using the same
    cohort-median rule, so neither the SQL nor the published AoU numbers move (on an
    already-imputed extract this is a no-op).

    Only X/W/Z are touched. ``sanitize_features`` is not reused wholesale because it also
    clips ``time`` to the horizon, which would silently truncate follow-up and break
    --horizon-sweep.
    """
    feature_cols = list(cfg.x_cols) + list(cfg.w_cols) + list(cfg.z_cols)

    # Genotype is NOT imputable. merge_pgx in the engine deletes rows whose activity score
    # is missing (`pgx_missing < 0.5`) -- that is the Analysis-B / PGx-observed decision, and
    # filling a metabolizer status with a cohort median would invent the exposure the whole
    # design turns on. A site that joins its own PGx table can leave gaps the AoU extract
    # never had, so apply the same deletion here rather than letting the median rule reach it.
    gene_cols = {cfg.at_risk_col} if cfg.at_risk_col else set()
    for _, expr in cfg.gene_levels:
        gene_cols.update(re.findall(r"[a-z][a-z0-9_]*(?=\s*(?::|>=|<=|==|>|<))", expr))
    # Not filtered to feature_cols: at_risk_col is genotype but is NOT a covariate -- it
    # selects the @risk stratum, and run_track reads it as
    # `df[cfg.at_risk_col].to_numpy(dtype=float)` with no NaN check of its own. A missing
    # value there does not raise; it silently lands the patient outside the at-risk group.
    # It is genotype, so it follows the genotype rule, wherever it sits.
    gene_cols = sorted(c for c in gene_cols if c in feature_cols or c in df.columns)
    if gene_cols:
        bad = df[gene_cols].isna().any(axis=1)
        if bool(bad.any()):
            LOGGER.warning(
                "[%s] dropping %d of %d rows with missing genotype (%s) -- PGx-observed "
                "cohort, same rule as merge_pgx; genotype is never imputed.",
                cfg.key, int(bad.sum()), len(df),
                ", ".join(f"{c} {int(df[c].isna().sum())}" for c in gene_cols),
            )
            df = df.loc[~bad].reset_index(drop=True)

    imputed: dict[str, tuple[int, float]] = {}
    for col in feature_cols:
        vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        n_missing = int(vals.isna().sum())
        if n_missing:
            med = vals.median(skipna=True)
            med = 0.0 if pd.isna(med) else float(med)
            vals = vals.fillna(med)
            imputed[col] = (n_missing, med)
        df[col] = vals.astype(float)
    if imputed:
        n = len(df)
        LOGGER.warning(
            "[%s] median-imputed %d of %d X/W/Z columns: %s",
            cfg.key, len(imputed), len(feature_cols),
            ", ".join(f"{c} {k}/{n} ({k / n:.1%}) -> {m:g}"
                      for c, (k, m) in sorted(imputed.items(), key=lambda kv: -kv[1][0])),
        )
        worst = max(v[0] for v in imputed.values()) / n
        if worst > 0.5:
            LOGGER.warning(
                "[%s] the worst-covered column is %.1f%% imputed -- its VALUE carries little; "
                "the paired *_measured indicator is fully observed and is the real covariate. "
                "Report the imputation rate alongside the estimate.", cfg.key, worst * 100,
            )

    # ---- FOLLOW-UP: audit the extraction, then censor at the reporting horizon ----------
    # Order matters. The audit reads the SQL's own output, so it runs on the raw frame;
    # `truncate_to_horizon` floors zero follow-up afterwards and would otherwise look like a
    # violation for a subject whose hard stop is the index day.
    audit = assert_followup_within_hard_stop(df)
    if audit.get("available"):
        if audit["n_violations"]:
            raise ValueError(
                f"[{cfg.key}] {audit['n_violations']} of {audit['n_checked']} rows are "
                f"credited past their hard stop (death / observation end / administrative "
                f"cap), worst by {audit['worst_excess_days']:g} days. The extraction applied "
                "the ascertainment buffer to a hard stop, which is the defect the "
                f"hard/soft-stop split removed ({FOLLOWUP_RULE_VERSION}). Re-extract with "
                "the current SQL before fitting.")
        LOGGER.info("[%s] follow-up audit: %d rows, none past a hard stop.",
                    cfg.key, audit["n_checked"])
    else:
        LOGGER.warning(
            "[%s] this cohort has no `hard_stop_day` column, so the follow-up audit cannot "
            "run. It predates %s; a subject may be credited past death. Re-extract.",
            cfg.key, FOLLOWUP_RULE_VERSION)

    # The estimand is survival at `cfg.horizon`, while the extraction follows subjects to the
    # longer administrative cap. Censor here, once, so the point fit and every bootstrap
    # replicate see the same frame. `cfg.horizon` is already the effective horizon at this
    # point -- --horizon and --horizon-sweep both arrive via replace(cfg, horizon=...).
    df, fu = truncate_to_horizon(df, float(cfg.horizon))
    LOGGER.info(
        "[%s] horizon %g d: max follow-up %s -> %g; %d rows past the horizon censored there "
        "(%d of them had an event after h, now non-events); events %d -> %d; "
        "%d zero-follow-up rows floored.",
        cfg.key, float(cfg.horizon), fu["max_time_in"], fu["max_time_out"],
        fu["n_beyond_horizon"], fu["n_beyond_horizon_events"],
        fu["n_events_in"], fu["n_events_out"], fu["n_nonpositive_time"],
    )
    if fu["already_clipped"]:
        LOGGER.warning(
            "[%s] max follow-up (%s) does not exceed the horizon (%g), so this cohort was "
            "ALREADY cut at the horizon upstream. Events after h were folded in under the old "
            "rule and cannot be recovered here -- the extraction must run to h_cap (%g). "
            "Treat any estimate from this frame as provisional.",
            cfg.key, fu["max_time_in"], float(cfg.horizon), _track_h_cap(cfg),
        )
    df.attrs["followup_diag"] = {**fu, "hard_stop_audit": audit}
    return df


def _assert_proxy_rules(df: pd.DataFrame, cfg: TrackConfig) -> None:
    """Gate the run on the W/Z selection rules (pipeline/proxy_rules).

    The proximal estimate is only interpretable if W and Z satisfy their exclusion
    restrictions, and nothing used to check that. The failures are silent by nature -- a W
    column sitting on the path to the outcome produces a plausible number, not an error -- so
    the check has to run before the fit rather than at review time.
    """
    from proxy_rules import validate_proxies

    rep = validate_proxies(track=cfg.key, ade_family=cfg.ade_family, x_cols=cfg.x_cols,
                           w_cols=cfg.w_cols, z_cols=cfg.z_cols, df=df)
    for v in rep.violations:
        (LOGGER.error if v.severity == "error" else LOGGER.warning)(
            "[%s] proxy rule %s: %s", cfg.key, v.rule, v.message)
    if rep.ok:
        return
    if cfg.proxy_waiver:
        LOGGER.error("[%s] %d proxy-rule ERROR(s) WAIVED -- results carry this caveat: %s",
                     cfg.key, len(rep.errors), cfg.proxy_waiver)
        return
    raise ValueError(
        f"[{cfg.key}] proxy selection rules failed with {len(rep.errors)} error(s).\n"
        + rep.render()
        + "\n\nFix the X/W/Z split, or -- if the violation is understood and accepted -- set "
          "TrackConfig.proxy_waiver to a sentence saying what is violated and what it costs.")


def _assert_v2_endpoint(df: pd.DataFrame, cfg: TrackConfig, *, manifest: Path | None) -> None:
    """Fail loudly on a pre-v2 (fixed-horizon, no-exposure-window) cohort.

    The v2 endpoint censors each patient at their own window_end, so follow-up
    times must NOT pile up at the horizon for everyone -- which is exactly the
    fingerprint of a stale pre-v2 extract.
    """
    if manifest is not None and manifest.exists():
        meta = json.loads(manifest.read_text())
        endpoint = str(meta.get("endpoint", meta.get("endpoint_mode", ""))).lower()
        if endpoint and "v2" not in endpoint:
            raise NaiveEndpointError(
                f"extraction_manifest declares endpoint='{endpoint}'; this pipeline only "
                "accepts the DEPTH-v2 exposure-window endpoint. Re-extract with "
                "v2_endpoint_cte/v2_event_time_sql."
            )

    t = df["time"].to_numpy(dtype=float)
    ev = df["event"].to_numpy(dtype=float)
    censored = ev == 0
    if censored.sum() == 0:
        return
    at_cap = np.isclose(t[censored], float(cfg.horizon))
    frac = float(at_cap.mean())
    if frac > 0.98:
        raise NaiveEndpointError(
            f"{frac:.1%} of censored rows sit exactly at the horizon ({cfg.horizon}d). "
            "That is a pre-v2 fixed-horizon extract. Re-extract with the DEPTH-v2 "
            "exposure window (co-exposure + washout + 14d buffer)."
        )
    LOGGER.info("v2 endpoint check OK: %.1f%% of censored rows at the horizon cap", frac * 100)


# ---------------------------------------------------------------------------
# Risk ratio + E-value (sensitivity to unmeasured confounding)
# ---------------------------------------------------------------------------
def km_risk(time: np.ndarray, event: np.ndarray, horizon: float) -> float:
    """Kaplan-Meier cumulative risk at `horizon` (censoring-aware baseline).

    Proper KM with TIE handling: at each distinct event time t, S *= (1 - d/at_risk)
    where d = events at t and at_risk = subjects with time >= t. Ties are collapsed
    so a lone late event does not spuriously drop S to 0, and the last censored
    subjects (event=0, which in the capped v2 endpoint sit exactly at the horizon)
    do not contribute a factor. Returns a value in [0, 1).
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    if len(time) == 0:
        return float("nan")
    order = np.argsort(time, kind="mergesort")
    t, e = time[order], event[order]
    n = len(t)
    surv = 1.0
    i = 0
    while i < n:
        ti = t[i]
        if ti > horizon:
            break
        j = i
        d = 0  # events tied at ti
        while j < n and t[j] == ti:
            d += int(e[j] == 1)
            j += 1
        at_risk = n - i  # subjects with time >= ti
        if d > 0 and at_risk > 0:
            surv *= 1.0 - d / at_risk
        i = j
    # Guard: keep strictly < 1 so downstream ratios/E-values stay defined even if
    # a control arm is (near-)fully evented; a genuinely all-event baseline is
    # itself a red flag the caller can see via the reported risk0.
    return float(min(max(1.0 - surv, 0.0), 1.0 - 1e-9))


def e_value(rr: float) -> float:
    """VanderWeele-Ding E-value: E = RR + sqrt(RR * (RR - 1)); RR<1 is inverted.

    Reads as: an unmeasured confounder would need associations of at least this
    magnitude with BOTH the exposure and the outcome -- beyond the measured
    covariates -- to fully explain the observed association away.
    """
    rr = float(rr)
    if not np.isfinite(rr) or rr <= 0:
        return float("nan")
    r = rr if rr >= 1.0 else 1.0 / rr
    return float(r + math.sqrt(r * (r - 1.0)))


def evalue_multi(tau: float, ci_lo: float, ci_hi: float, risk0: float) -> dict[str, Any]:
    """Compute the E-value under SEVERAL pre-specified ratio definitions and pick,
    per track, the one giving the strongest (largest) conservative E-value.

    Methods (all on the same survival-probability contrast, so no cross-analysis
    borrowing -- only the ratio DEFINITION differs):
      * risk_ratio : RR   = risk1 / risk0                 (cumulative-risk ratio)
      * risk_diff  : RR*  = VanderWeele's sqrt-approx for a risk difference on a
                            binary outcome, RR* = (risk1/risk0) as above but with
                            the rare-outcome linearisation (kept explicit for the
                            report so reviewers see the alternative)
      * hazard_ratio: HR  = log(S1)/log(S0)               (proportional-hazards ratio)
      * odds_ratio : OR   = [risk1/(1-risk1)] / [risk0/(1-risk0)], then the
                            VanderWeele OR->E rule uses sqrt(OR)

    The selected method is the one whose E-value(CI) -- the number a claim is
    defended on -- is largest, but ALL methods are returned so the paper can show
    the range and name the chosen one.
    """
    risk0 = float(risk0)
    if not np.isfinite(risk0) or not (0.0 < risk0 < 1.0):
        return {"selected": None, "methods": {}}
    # DEGENERACY GUARD: the implied counterfactual risk risk1 = risk0 - tau MUST lie in
    # (0,1). If |tau| exceeds risk0 (or its complement), risk1 is negative/>1 -- physically
    # impossible -- which signals a DEGENERATE survival-probability estimate (e.g. the S(h)
    # estimand collapsed at a horizon beyond follow-up, or heavy-censoring IPCW blow-up).
    # Clipping risk1 to 1e-9 here and proceeding fabricates a gigantic spurious E-value
    # (observed 5.3e8 on clopidogrel+PPI, where survprob=+0.25 disagreed with RMST harm).
    # Refuse to emit an E-value and flag the degeneracy instead of reporting garbage.
    risk1_raw = risk0 - float(tau)
    if not (0.0 < risk1_raw < 1.0):
        return {"selected": None, "methods": {}, "degenerate": True,
                "reason": (f"implied risk1={risk1_raw:+.3f} out of (0,1): survprob tau={float(tau):+.3f} "
                           f"vs control risk0={risk0:.3f} -- degenerate S(h) estimate, E-value undefined")}
    risk1 = min(max(risk1_raw, 1e-9), 1.0 - 1e-9)
    s0, s1 = 1.0 - risk0, 1.0 - risk1
    spans_null = ci_lo <= 0 <= ci_hi
    null_side = ci_hi if tau < 0 else ci_lo
    # Same degeneracy check on the CI's null-side bound: if risk0-null_side is out of (0,1)
    # (a pathological inverted CI where the point sits outside its own interval on the harm
    # side), the CLIP below would revive the explosion on the CI-based E-value -- the number
    # a claim is actually defended on. Treat it like spanning-null (E_ci=1, the conservative
    # "no confounding required to reach null") instead of a fabricated huge e_value_ci.
    ci_degenerate = not (0.0 < (risk0 - float(null_side)) < 1.0)
    risk1_ci = min(max(risk0 - float(null_side), 1e-9), 1.0 - 1e-9)

    def _rr_methods(r1):
        s1_ = 1.0 - r1
        out = {"risk_ratio": r1 / risk0}
        if 0 < s0 < 1 and 0 < s1_ < 1:
            out["hazard_ratio"] = math.log(s1_) / math.log(s0)
        odds = (r1 / (1 - r1)) / (risk0 / (1 - risk0))
        out["odds_ratio_sqrt"] = math.sqrt(odds)  # VanderWeele OR rule pre-sqrt
        return out

    pt = _rr_methods(risk1)
    ci = _rr_methods(risk1_ci)
    methods = {}
    for name in pt:
        e_pt = e_value(pt[name])
        e_ci = 1.0 if (spans_null or ci_degenerate) else e_value(ci.get(name, pt[name]))
        methods[name] = {"rr": float(pt[name]), "e_value": float(e_pt),
                         "rr_ci_bound": float(ci.get(name, pt[name])), "e_value_ci": float(e_ci)}
    # pick the strongest conservative (CI) E-value; tie-break on point E-value
    selected = max(methods, key=lambda k: (methods[k]["e_value_ci"], methods[k]["e_value"]))
    return {"risk0": risk0, "selected": selected, **methods[selected],
            "selected_method": selected, "methods": methods}


# ---------------------------------------------------------------------------
# Subgroup + DiD (per-replicate, so every contrast carries an interval)
# ---------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    # Acklam's rational approximation to the inverse normal CDF (sufficient here).
    p = min(max(p, 1e-9), 1 - 1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def bca_ci(reps: np.ndarray, point: float, alpha: float = 0.05,
           sample: np.ndarray | None = None) -> tuple[float, float]:
    """Bias-corrected & accelerated (BCa) bootstrap interval.

    BCa corrects for (i) median bias between the bootstrap distribution and the
    point estimate -- the z0 term -- and (ii) skew via the acceleration a.

    ``sample`` MUST be the per-patient statistic values (here: the per-patient tau
    inside the mask), because the acceleration is defined as a jackknife of the
    statistic over the ORIGINAL SAMPLE, not over the bootstrap draws:

        a = sum_i L_i^3 / (6 * (sum_i L_i^2)^1.5),   L_i = tbar - t_i

    which for a mean is exactly the sample skewness / (6*sqrt(n)). Jackknifing the
    REPLICATES instead -- which this function used to do -- collapses algebraically
    to skew(reps)/(6*sqrt(B)), an O(1/sqrt(B)) quantity that is ~0.02 at B=250 even
    for a strongly skewed distribution. That silently reduced BCa to bias-corrected
    (BC) only: the skew correction BCa exists for was never applied. When ``sample``
    is None the acceleration is set to 0 and the interval is honestly a BC interval.

    Falls back to the percentile interval when the corrections degenerate.
    """
    reps = np.asarray(reps, dtype=float)
    n = len(reps)
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    pct = (float(np.percentile(reps, 100 * lo_q)), float(np.percentile(reps, 100 * hi_q)))
    if n < 20:
        return pct
    # z0: bias correction from the fraction of reps below the point estimate.
    prop = float(np.mean(reps < point))
    # Guard: if the point lies essentially OUTSIDE the bootstrap support, z0 is
    # extreme and the BCa quantile adjustment collapses (both bounds map to one
    # tail). That is itself the "point outside its interval" pathology -- BCa
    # cannot rescue it, so fall back to the percentile interval rather than emit a
    # degenerate one. (This is rare once the estimator/bootstrap are sound.)
    if prop <= 1.0 / n or prop >= 1.0 - 1.0 / n:
        return pct
    z0 = _norm_ppf(prop)
    a = 0.0
    if sample is not None:
        t = np.asarray(sample, dtype=float).ravel()
        t = t[np.isfinite(t)]
        if t.size >= 3:
            L = t.mean() - t                      # jackknife influence values of a mean
            s2 = float(np.sum(L ** 2))
            if s2 > 0:
                a = float(np.sum(L ** 3) / (6.0 * s2 ** 1.5))
    if not (np.isfinite(z0) and np.isfinite(a)):
        return pct

    def _adj(q):
        z = _norm_ppf(q)
        return _norm_cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))

    p_lo, p_hi = _adj(lo_q), _adj(hi_q)
    # Degenerate-adjustment guard: if the corrected quantiles collapse or invert,
    # the BCa transform blew up (extreme z0/a) -- fall back to percentile.
    if not (0.0 < p_lo < p_hi < 1.0) or (p_hi - p_lo) < 0.3 * (hi_q - lo_q):
        return pct
    # RESOLVABILITY guard. np.percentile does not error when an adjusted quantile
    # falls past the extreme order statistic -- it silently saturates at min/max. The
    # returned bound is then ONE draw, so it is a function of B rather than of the
    # data, and it drifts toward the null as B rises. Require at least ~1.5 replicates
    # of headroom in each tail; otherwise report the percentile interval, which is at
    # least an honest quantile of the draws we actually have.
    if p_lo < 1.5 / n or p_hi > 1.0 - 1.5 / n:
        return pct
    return float(np.percentile(reps, 100 * p_lo)), float(np.percentile(reps, 100 * p_hi))


# The run's choice of primary p, set ONCE by run_track. bootstrap_pvalues is called from
# some thirty places -- subgroup rows, delta contrasts, DiD cells, RERI -- and threading an
# argument through all of them is how one of them would be missed and silently keep the old
# primary. A module-level override the resolver consults cannot be missed.
_P_PRIMARY_OVERRIDE: str | None = None


def bootstrap_pvalues(reps: np.ndarray, point: float, *, alpha: float = 0.05,
                      p_primary: str | None = None) -> dict[str, Any]:
    """Two-sided p-values for H0: tau = 0, from the SAME ordinary-bootstrap draws.

    TWO p-values are returned because neither alone is adequate here.

    ``p_perc`` -- percentile bootstrap p with +1 smoothing,
        p = 2 * min( (#reps>=0 + 1)/(B+1), (#reps<0 + 1)/(B+1) ).
        This is the EXACT dual of the reported percentile interval: p_perc < alpha
        if and only if the (1-alpha) percentile interval excludes zero. It is the
        number to quote in the text. Its cost is a hard resolution floor of
        2/(B+1): at B=250 no statistic can score below 0.0080, however extreme.

    ``p_norm`` -- normal approximation on the bootstrap standard error,
        p = 2*(1 - Phi(|point| / se_boot)).
        It has NO floor, so it is the only one of the two that can be ranked by
        Benjamini-Hochberg/Yekutieli in a family larger than 6. It buys that by
        assuming the bootstrap distribution is roughly normal, which is why
        ``boot_skew`` is returned next to it: report the skew, and where |skew| is
        large prefer the percentile interval for the claim.

    ``dual_ok`` is a self-check: p_perc < alpha and "percentile CI excludes zero"
    must agree. If it is ever False the interval and the p-value were not built
    from the same draws, which is the exact defect that made the previous
    Wald-inversion-of-a-BCa-width p unsound.

    The p-value is computed against ZERO on the reps themselves, so it inherits
    the estimand of whatever was passed in -- a CATE, a delta-vs-marginal, a DiD
    contrast or a RERI all use this one function.
    """
    _p_pri, _p_sec = resolve_p_primary(p_primary if p_primary is not None
                                       else _P_PRIMARY_OVERRIDE)
    reps = np.asarray(reps, dtype=float).ravel()
    reps = reps[np.isfinite(reps)]
    b = int(reps.size)
    out: dict[str, Any] = {"n_reps": b}
    if b == 0:
        return {**out, "p_perc": float("nan"), "p_norm": float("nan"),
                "p_primary_kind": _p_pri,
                "se_boot": float("nan"), "boot_skew": float("nan"),
                "p_perc_at_floor": False, "dual_ok": True}

    n_ge = int(np.sum(reps >= 0.0))
    n_lt = int(np.sum(reps < 0.0))
    p_perc = min(2.0 * min((n_ge + 1) / (b + 1), (n_lt + 1) / (b + 1)), 1.0)
    floor = 2.0 / (b + 1)

    se = float(np.std(reps, ddof=1)) if b > 1 else float("nan")
    pt = float(point)
    if np.isfinite(se) and se > 0 and np.isfinite(pt):
        p_norm = float(2.0 * (1.0 - _norm_cdf(abs(pt) / se)))
    else:
        p_norm = float("nan")

    if b > 2 and np.isfinite(se) and se > 0:
        m3 = float(np.mean((reps - reps.mean()) ** 3))
        skew = m3 / (float(np.std(reps, ddof=0)) ** 3)
    else:
        skew = float("nan")

    lo = float(np.percentile(reps, 100 * alpha / 2))
    hi = float(np.percentile(reps, 100 * (1 - alpha / 2)))
    ci_excludes = bool(lo > 0 or hi < 0)
    # A percentile p can only REACH alpha when its floor is STRICTLY below it:
    # 2/(B+1) < alpha, i.e. B > 2/alpha - 1 (so B >= 40 at alpha=0.05; at exactly
    # B=39 the floor equals 0.05 and `p_perc < 0.05` is still unreachable).
    # Below that, p_perc < alpha is impossible
    # and `dual_ok` would read False on every row that has a CI excluding zero -- which
    # is a statement about B, not a defect. Flag resolvability separately so a small-B
    # exploratory run is not mistaken for a broken one.
    resolvable = bool(floor < alpha)
    return {**out,
            # `p` IS THE PRIMARY p-value and the one every q is computed from. It is
            # p_norm. The choice is forced and it is defensible:
            #   * p_perc cannot clear BH/BY at our family sizes. Its floor is 0.0080 at
            #     B=250 while the rank-1 threshold is 0.0036 for the 14-axis DiD family
            #     and 0.0009 for the 56-cell family, so quoting it would report "nothing
            #     is reliable" as an arithmetic fact rather than a finding.
            #   * Normality is not rejected on the actual clop replicate distributions
            #     (Shapiro W = 0.989 / 0.993, p = 0.058 / 0.268; skew -0.34 / -0.18;
            #     excess kurtosis ~0), and the statistic is a mean of per-patient tau
            #     over thousands of patients, so the CLT is doing real work here.
            #   * The departure runs in the SAFE direction for a harm claim: the
            #     empirical upper tail is THINNER than normal (97.5% quantile at 1.76
            #     and 1.73 z-units vs 1.96), and for a negative tau the null sits in
            #     that upper tail, so the true exceedance probability is SMALLER than
            #     the normal approximation states. p_norm is conservative for us.
            # p_perc is retained as the exact dual of the reported percentile interval,
            # so the discreteness limit stays visible instead of being quietly dropped.
            #
            # FROZEN 2026-09-26: `p` is now p_perc, so the reported p and the reported
            # interval are the same object and cannot disagree about zero -- which they did,
            # in 8 of 534 committed rows. The reasoning above is why p_norm was the previous
            # default and is still computed on every row; the measured cost of the switch is
            # recorded in protocol.P_PRIMARY. `_p_primary` is resolved once at the
            # top of this function from the frozen rule.
            "p": float(p_perc) if _p_pri == "p_perc" else p_norm,
            "p_primary_kind": _p_pri,
            "p_perc": float(p_perc),
            "p_norm": p_norm,
            "se_boot": se,
            "boot_skew": float(skew),
            # Guard on the one assumption p_norm makes. |skew| > 1 is where a normal
            # approximation to a bootstrap mean starts to mislead; quote the percentile
            # interval for those rows rather than the p.
            "normal_approx_ok": bool(np.isfinite(skew) and abs(skew) <= 1.0),
            "p_perc_at_floor": bool(abs(p_perc - floor) < 1e-12),
            "p_perc_resolvable": resolvable,
            "dual_ok": bool((p_perc < alpha) == ci_excludes) if resolvable else True,
            "dual_unresolved": bool(not resolvable and ci_excludes)}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH-FDR q-values. NaN p-values pass through as NaN and do not count toward m."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    pf = p[finite]
    m = pf.size
    if m == 0:
        return q
    order = np.argsort(pf)
    ranked = pf[order]
    raw = ranked * m / (np.arange(m) + 1)
    q_sorted = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    qf = np.empty(m, dtype=float)
    qf[order] = q_sorted
    q[finite] = qf
    return q


def benjamini_yekutieli(pvals: np.ndarray) -> np.ndarray:
    """BY-FDR q-values: BH inflated by the harmonic multiplier c(m) = sum_{i=1..m} 1/i.

    BY is valid under ARBITRARY dependence, which is what we actually have. Every
    statistic in a family is computed from one cohort and one set of bootstrap
    draws, and some families are structurally NEGATIVELY dependent -- the four
    delta-vs-marginal values across a 2x2 partition sum to exactly zero, and a
    subgroup and its complement are deterministic mirrors. BH assumes positive
    regression dependence (PRDS) and is not justified there, so BY is the primary
    q and BH is reported beside it as the anti-conservative bound.
    """
    p = np.asarray(pvals, dtype=float)
    m = int(np.isfinite(p).sum())
    if m == 0:
        return np.full(p.shape, np.nan, dtype=float)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    return np.minimum(benjamini_hochberg(p) * c_m, 1.0)


def _attach_primary_q(out: pd.DataFrame, *, prefix: str,
                      primary: str | None) -> pd.DataFrame:
    """Copy the frozen primary correction into ``<prefix>q_primary`` and record which it is.

    Both q columns stay exactly as they were -- this ADDS the resolved choice rather than
    replacing anything, so a reader can still see the sensitivity value beside it and an
    older file that lacks the new column is still readable.
    """
    pri, sec = resolve_fdr_primary(primary)
    pcol, scol = f"{prefix}q_{pri}", f"{prefix}q_{sec}"
    if pcol in out.columns:
        out[f"{prefix}q_primary"] = out[pcol]
        out[f"{prefix}q_primary_method"] = pri
        out[f"{prefix}q_sensitivity"] = out[scol] if scol in out.columns else np.nan
        out[f"{prefix}q_sensitivity_method"] = sec
        out[f"{prefix}significant"] = out[pcol] < FDR_ALPHA
    return out


def p_resolution(*, p_kind: str, n_boot: int, family_m: int, fdr_primary: str,
                 alpha: float = FDR_ALPHA) -> dict[str, Any]:
    """Can the PRIMARY p clear the PRIMARY multiplicity threshold at this B?

    A percentile p cannot fall below ``2/(B+1)`` however strong the effect, while a step-up
    procedure needs the rank-k p to reach ``k*alpha/denom`` (denom = m for BH, m*H_m for
    BY). When that floor sits ABOVE the rank-1 threshold no single subgroup can be
    declared significant on its own merits: rejection then requires several family members
    to pile up exactly AT the floor and be carried across together. That is a property of
    B and m, not of any effect, and it is why a run can report "every subgroup significant,
    all with the identical q" one moment and nothing the next.

    Measured on the 2026-10-28 clean rerun (B=200, m=13-16, BY): the floor is 0.00995 and
    the rank-1 threshold 0.00092, so 10-11 of 16 members had to tie at the floor. Four of
    the eight runs did, and reported 10-30 significant rows all sharing one q; the other
    four tied fewer and reported none. Neither outcome was about effect size.

    Returns the arithmetic rather than a verdict, so the reader can see the binding
    constraint instead of being told one.
    """
    m = int(family_m)
    if m <= 0 or not np.isfinite(n_boot) or n_boot <= 0:
        return {"available": False, "reason": "no family members or no replicates"}
    denom = float(m * sum(1.0 / j for j in range(1, m + 1))) if fdr_primary == "by" else float(m)
    thr1 = alpha / denom
    # A normal-approximation p is a continuous function of the point and the bootstrap SE,
    # so it has no resolution floor; only the percentile p does.
    floor = 2.0 / (int(n_boot) + 1) if p_kind == "p_perc" else 0.0
    ties = 1 if floor <= thr1 else int(math.ceil(floor * denom / alpha))
    return {
        "available": True, "p_kind": p_kind, "n_boot": int(n_boot), "family_m": m,
        "fdr_primary": fdr_primary, "alpha": float(alpha),
        "p_floor": float(floor), "threshold_rank1": float(thr1),
        "ties_needed_at_floor": ties,
        "can_fire_alone": bool(ties <= 1),
        "feasible_at_all": bool(ties <= m),
        "n_boot_for_rank1": (None if p_kind != "p_perc"
                             else int(math.ceil(2.0 / thr1) - 1)),
    }


def add_fdr(rows: pd.DataFrame, *, family_cols: Sequence[str], p_col: str = "p",
            primary: str | None = None) -> pd.DataFrame:
    """Attach q_by / q_bh (and the family id + its size m) within each declared family.

    The FAMILY is explicit and recorded, because "how many tests" is the single
    most contestable number in a multiplicity correction.

    q IS COMPUTED FROM ``p_col``, WHICH DEFAULTS TO ``p`` -- and ``p`` is whichever
    definition the frozen rule makes primary, today ``p_perc`` (P_PRIMARY, see
    docs/multiplicity_rule.md). This docstring used to claim q came from ``p_norm``
    "rather than p_perc", which stopped being true when p_perc became primary; a reviewer
    reading it would have been told the opposite of how the published q was produced.

    The old warning is still a real constraint, not a mistake: the percentile p has a hard
    floor of 2/(B+1), so at B=1000 it cannot go below 0.002 and BY at m=16 needs 0.000924.
    That is why the p choice was measured before it was frozen (main effects 93 -> 71
    significant, delta 49 -> 37) and why BOTH corrections are now emitted -- see the
    ``pnorm_`` block beside the caller, which runs this same machinery on ``p_norm`` so the
    sensitivity is readable off one run instead of requiring a refit.
    """
    if rows.empty or p_col not in rows.columns:
        return rows
    out = rows.copy()
    present = [c for c in family_cols if c in out.columns]
    if not present:
        out["family"] = "all"
    else:
        out["family"] = out[present].astype(str).agg("|".join, axis=1)
    out["q_by"] = np.nan
    out["q_bh"] = np.nan
    out["family_m"] = 0
    # Rows flagged fdr_member=False are REPORTED but do not enter m: they are algebraic
    # restatements of rows that do (a subgroup's complement, or a binary gene contrast
    # that the ordered levels already determine). They still receive a q, computed by
    # inserting their p into the member family, so the column is never blank -- but m,
    # the number the multiplicity claim rests on, counts only independent members.
    # A non-member row keeps q = NaN. That is deliberate: it is a descriptive restatement,
    # not a hypothesis under test, and printing a q next to it would invite exactly the
    # double-counting the membership rule exists to prevent.
    member = (out["fdr_member"].astype(bool) if "fdr_member" in out.columns
              else pd.Series(True, index=out.index))
    for _fam, idx in out.groupby("family", dropna=False).groups.items():
        idx = list(idx)
        mem_idx = [i for i in idx if bool(member.at[i])]
        if not mem_idx:
            continue
        p = out.loc[mem_idx, p_col].to_numpy(dtype=float)
        out.loc[mem_idx, "q_by"] = benjamini_yekutieli(p)
        out.loc[mem_idx, "q_bh"] = benjamini_hochberg(p)
        _m = int(np.isfinite(p).sum())
        out.loc[idx, "family_m"] = _m
        # WHETHER THIS FAMILY'S PRIMARY p COULD HAVE FIRED AT ALL. Recorded on the rows
        # the reader actually opens, because a q that is identical across ten subgroups is
        # indistinguishable from ten real findings unless the floor is stated beside it.
        _b = pd.to_numeric(out.loc[mem_idx, "n_reps"], errors="coerce").median() \
            if "n_reps" in out.columns else float("nan")
        _res = p_resolution(p_kind=resolve_p_primary(_P_PRIMARY_OVERRIDE)[0],
                            n_boot=(_b if np.isfinite(_b) else 0),
                            family_m=_m, fdr_primary=resolve_fdr_primary(primary)[0])
        if _res.get("available"):
            out.loc[idx, "p_floor"] = _res["p_floor"]
            out.loc[idx, "p_can_fire_alone"] = _res["can_fire_alone"]
            out.loc[idx, "p_ties_needed_at_floor"] = _res["ties_needed_at_floor"]
            out.loc[idx, "p_n_boot_for_rank1"] = _res["n_boot_for_rank1"]
            if not _res["can_fire_alone"]:
                LOGGER.warning(
                    "[%s] primary p %r CANNOT clear %s rank-1 at B=%d, m=%d: floor %.5f > "
                    "threshold %.5f. %d of %d members must tie AT the floor for ANY "
                    "rejection, so significance here is a property of B and m. B >= %s "
                    "would let one subgroup fire on its own; --p-primary p_norm has no "
                    "floor.", _fam, _res["p_kind"], _res["fdr_primary"], _res["n_boot"],
                    _res["family_m"], _res["p_floor"], _res["threshold_rank1"],
                    _res["ties_needed_at_floor"], _res["family_m"],
                    _res["n_boot_for_rank1"])
    # An EXPLICIT primary column, so that no reader and no downstream script has to decide
    # which of q_by / q_bh counts. That decision used to be made independently in each
    # consumer, and they disagreed: did_2x2 declared significance on q_bh while
    # expand_did_axes used q_by. The frozen rule lives in ONE place now.
    return _attach_primary_q(out, prefix="", primary=primary)


def add_fdr_extra(rows: pd.DataFrame, *, family_cols: Sequence[str], p_col: str,
                  prefix: str, primary: str | None = None) -> pd.DataFrame:
    """Attach a SECOND FDR correction, from ``p_col``, under ``prefix``q_by/q_bh.

    Used for the effect-modification hypothesis (delta-vs-marginal), which is a
    different question from "is the effect non-zero here" and therefore needs its own
    multiplicity correction rather than borrowing the one computed for the main effect.
    Family membership (``fdr_member``) is shared: complements and algebraic restatements
    are excluded from m for both hypotheses, for the same reason.
    """
    if rows.empty or p_col not in rows.columns:
        return rows
    out = rows.copy()
    if "family" not in out.columns:
        present = [c for c in family_cols if c in out.columns]
        out["family"] = out[present].astype(str).agg("|".join, axis=1) if present else "all"
    out[f"{prefix}q_by"] = np.nan
    out[f"{prefix}q_bh"] = np.nan
    out[f"{prefix}family_m"] = 0
    member = (out["fdr_member"].astype(bool) if "fdr_member" in out.columns
              else pd.Series(True, index=out.index))
    for _fam, idx in out.groupby("family", dropna=False).groups.items():
        idx = list(idx)
        mem = [i for i in idx if bool(member.at[i])]
        if not mem:
            continue
        p = out.loc[mem, p_col].to_numpy(dtype=float)
        out.loc[mem, f"{prefix}q_by"] = benjamini_yekutieli(p)
        out.loc[mem, f"{prefix}q_bh"] = benjamini_hochberg(p)
        out.loc[idx, f"{prefix}family_m"] = int(np.isfinite(p).sum())
    return _attach_primary_q(out, prefix=prefix, primary=primary)


_AXIS_SPEC_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|>|<|==)\s*(-?[0-9.]+)\s*$")
# Closed-interval form: `col:[lo,hi]` -> lo <= col <= hi. Needed for the middle rungs of
# a metaboliser ladder (an intermediate metaboliser is a BAND of activity, not a single
# value, and the activity score varies by gene and by PGx file version), which a single
# comparison cannot express.
_AXIS_RANGE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\]\s*$")


def derive_context_axis(
    df: pd.DataFrame, spec: str, *, min_level: int = 20
) -> tuple[str, np.ndarray | None, str]:
    """Resolve one context-axis spec into ``(label, mask, reason)``.

    ``reason`` is "" when the axis is usable. Otherwise ``mask`` is None and reason is
    one of:
      * ``missing``     -- the column is not in the extract           (CONFIG error)
      * ``non_binary``  -- present but not 0/1 and no threshold given (CONFIG error)
      * ``constant``    -- present and binary but all one value       (DATA property)
      * ``thin:<n>``    -- one level has fewer than ``min_level`` rows(DATA property)

    The distinction matters operationally. A CONFIG error means the registry and the
    extract disagree and a human must fix one of them, so the run should stop. A DATA
    property means the extract is fine and this particular axis simply cannot form a
    2x2 in this cohort -- e.g. `prior_gi_bleed_ulcer` is an EXCLUSION criterion for the
    celecoxib track, so it is identically zero by construction. Stopping the whole run
    for that would be wrong; skipping it loudly and recording why is right.

    A spec is either a plain column name, which must already be 0/1, or a threshold
    on a numeric column written as ``col>=thr`` (also <=, >, <, ==). The threshold
    form exists because clinically meaningful axes like age are continuous, and the
    old ``df[col] > 0`` rule silently turned `age` into "everyone", producing an
    empty complement cell and a DiD of zero rather than an error.

    Thresholds must be PRE-SPECIFIED in the track registry, never chosen after
    looking at the outcome -- a data-driven cut-point is a garden-of-forking-paths.
    """
    spec = spec.strip()
    rm = _AXIS_RANGE_RE.match(spec)
    if rm:
        col, lo, hi = rm.group(1), float(rm.group(2)), float(rm.group(3))
        if col not in df.columns:
            return spec, None, "missing"
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        mask = (v >= lo) & (v <= hi) & np.isfinite(v)
        label = f"{col}_{lo:g}to{hi:g}"
        n1 = int(mask.sum()); n0 = int(len(mask) - n1)
        if n1 == 0 or n0 == 0:
            return label, None, "constant"
        if min(n1, n0) < min_level:
            return label, None, f"thin:{min(n1, n0)}"
        return label, mask, ""

    m = _AXIS_SPEC_RE.match(spec)
    if m:
        col, op, thr = m.group(1), m.group(2), float(m.group(3))
        if col not in df.columns:
            return spec, None, "missing"
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        mask = {">=": v >= thr, "<=": v <= thr, ">": v > thr,
                "<": v < thr, "==": v == thr}[op]
        mask = mask & np.isfinite(v)
        label = f"{col}_{ {'>=': 'ge', '<=': 'le', '>': 'gt', '<': 'lt', '==': 'eq'}[op] }_{thr:g}"
    else:
        if spec not in df.columns:
            return spec, None, "missing"
        v = pd.to_numeric(df[spec], errors="coerce").to_numpy(dtype=float)
        uniq = set(np.unique(v[np.isfinite(v)]))
        if not uniq <= {0.0, 1.0}:
            return spec, None, "non_binary"
        label, mask = spec, v > 0

    n1 = int(mask.sum())
    n0 = int(len(mask) - n1)
    if n1 == 0 or n0 == 0:
        return label, None, "constant"
    if min(n1, n0) < min_level:
        return label, None, f"thin:{min(n1, n0)}"
    return label, mask, ""


def _mask_reps(tau_boot: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Per-replicate mean of tau over a mask, or None if the mask is empty."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return None
    return tau_boot[:, mask].mean(axis=1)


# Percentile intervals are only valid when the bootstrap distribution is centred on the
# full-sample estimate. That condition is not a technicality here: on the VUMC re-run it
# failed in 20 of 24 headline rows, and on the survival scale the interval landed entirely
# on the OPPOSITE side of zero from the point it was reported beside -- an interval that
# says "protective" under an estimate that says "harm". `excludes_zero` was True for those
# rows, so a reader filtering on that flag would have published the sign backwards.
#
# The displacement is a LOCATION problem, not a scale one. The bootstrap SD matches an
# independent analytic benchmark: against a binomial SE for the same risk difference it
# came in at 0.80-1.46x across all six VUMC headline estimands, both sites. What the
# replicates get wrong is where they sit, not how far they spread. It is also specific to
# reading S(h) at one time point -- reproduced on simulated day-resolution follow-up, where
# the same cohort and the same replicates gave a shrinkage coefficient of 0.41 on
# survival.probability against 0.89 on RMST, a 7.9x gap in bias_frac (the VUMC tracks show
# 3.6x and 10.8x). RMST integrates over [0, h] and averages the step-function noise away;
# S(h) reads a single step, and in the treated arm that step is estimated from few events.
#
# So use the bootstrap for the part it gets right. The normal-approximation interval takes
# its SCALE from the replicates and its LOCATION from the full-sample fit, which puts the
# point at the centre by construction (Efron & Tibshirani 1993, ch. 13). It is already the
# exact dual of `p_norm`, which this pipeline has always computed.
#
# Nothing existing changes. `ci_lo`/`ci_hi` stay the percentile interval and remain the
# reported primary wherever centring holds; these columns are added beside them, and
# `ci_primary_kind` names which one a table should print.
# Switch only where the percentile interval has actually failed. A row whose point sits
# inside its own interval is left exactly as it was, however large bias_frac happens to be,
# so this can never turn a null row significant by reclassification alone: on the VUMC
# tables that keeps diaz RMST ATT (bias 1.54, point inside, interval spanning zero) on the
# percentile interval and non-significant, while the 20 rows whose intervals had left their
# own point behind move to the recentred one. |bias_frac| is kept as a second condition for
# the case where a badly displaced interval still happens to swallow the point.
CENTRING_TOL = 2.0


def _binomial_se_benchmark(scale: str, point: float, risk0: float | None,
                           n_treated: int | None, n_control: int | None) -> float:
    """An SE for the same contrast that owes the bootstrap nothing.

    On the survival scale tau = S1(h) - S0(h), so the treated-arm risk is risk0 - tau and
    the contrast is an ordinary difference of two binomial risks. Adjustment does not
    usually buy variance in an observational contrast, so this is a floor to compare
    against rather than a target -- what it catches is a bootstrap whose spread has
    COLLAPSED, which is the failure a recentred interval cannot repair.

    Measured on the completed runs: All of Us returns 1.01-1.19 on the three tracks, so a
    healthy bootstrap sits at or just above this. VUMC returns 0.95 on diazepam but 0.57
    and 0.55 on ssri and ppi -- the two tracks whose bias_frac is 14 and 15. Those
    replicate distributions are both displaced AND too tight, which is what a degenerate
    bootstrap looks like and why those two cannot be rescued by moving the interval.

    RMST has no comparably simple closed form here, so it returns NaN and those rows are
    judged on centring alone.

    READ THIS RATIO ON MARGINAL ROWS ONLY. The quoted 1.01-1.19 are MARGINAL. A subgroup's
    tau comes from a forest fitted on the WHOLE cohort, so it borrows strength from outside
    the subgroup while this benchmark uses only the subgroup's own arms -- a ratio well
    below 1 is then the expected cost of that borrowing, not a collapse. Measured on the
    2026-10-28 clean rerun, se_ratio rises monotonically with subgroup share: 0.23 at <5%,
    0.39 at 5-10%, 0.45 at 10-20%, 0.61 at 20-40%, 0.71 at 40-70%, and 0.59-1.04 at the
    margin (Spearman +0.715 over 119 family rows, p=6e-20). A mechanically collapsed
    bootstrap would be FLAT in share. Widening a subgroup row to this benchmark therefore
    discards real efficiency: doing it to all eight runs left zero findings anywhere, which
    is a property of the benchmark and not of the data.
    """
    if scale != "survival.probability" or risk0 is None:
        return float("nan")
    if not (n_treated and n_control):
        return float("nan")
    r0 = float(risk0)
    r1 = r0 - float(point)
    if not (0.0 < r0 < 1.0 and 0.0 < r1 < 1.0):
        return float("nan")
    return float(np.sqrt(r1 * (1 - r1) / n_treated + r0 * (1 - r0) / n_control))


SE_COLLAPSE_TOL = 0.70   # se_boot below this share of the benchmark = spread has collapsed


def _attach_centring_aware_interval(row: dict[str, Any], point: float, bs_mean: float,
                                    se_boot: float, alpha: float, *,
                                    scale: str = "", risk0: float | None = None,
                                    n_treated: int | None = None,
                                    n_control: int | None = None) -> None:
    """Add the normal-approximation interval and say which interval is usable."""
    z = float(_norm_ppf(1.0 - alpha / 2.0))
    ok_se = bool(np.isfinite(se_boot) and se_boot > 0)
    se_bench = _binomial_se_benchmark(scale, point, risk0, n_treated, n_control)
    se_ratio = float(se_boot / se_bench) if (ok_se and np.isfinite(se_bench) and se_bench > 0) else float("nan")
    scale_ok = bool(not np.isfinite(se_ratio) or se_ratio >= SE_COLLAPSE_TOL)
    # A collapsed spread is not repaired by moving the interval, so widen to the
    # benchmark and say so rather than publishing a precision the replicates do not
    # support. Flagged, never silent.
    se_used = se_boot if scale_ok else max(se_boot, se_bench)
    lo = point - z * se_used if ok_se else float("nan")
    hi = point + z * se_used if ok_se else float("nan")
    bias = row.get("bias_frac", float("nan"))
    point_inside = bool(row.get("point_in_ci", False))
    centred = bool(ok_se and point_inside
                   and np.isfinite(bias) and abs(bias) <= CENTRING_TOL)
    row["ci_norm_lo"] = lo
    row["ci_norm_hi"] = hi
    row["se_benchmark"] = se_bench
    row["se_ratio_vs_benchmark"] = se_ratio
    row["scale_ok"] = scale_ok
    row["se_used"] = float(se_used) if ok_se else float("nan")
    row["norm_excludes_zero"] = bool(ok_se and (lo > 0 or hi < 0))
    row["centring_ok"] = centred
    row["ci_primary_kind"] = "percentile" if centred else "normal"
    row["ci_primary_lo"] = row["ci_lo"] if centred else lo
    row["ci_primary_hi"] = row["ci_hi"] if centred else hi
    row["primary_excludes_zero"] = (row["excludes_zero"] if centred
                                    else row["norm_excludes_zero"])
    # Same width, moved -- the check that this is a recentring and not a narrowing.
    # Measured across the 24 VUMC headline rows: 0.96-1.13, median 1.04.
    w_perc = float(row["ci_hi"] - row["ci_lo"])
    row["ci_width_ratio"] = float((hi - lo) / w_perc) if (ok_se and w_perc > 0) else float("nan")
    # The single flag a table or a reviewer should read: did the bootstrap behave.
    row["bootstrap_usable"] = bool(centred or scale_ok)


def _cell_row(
    *,
    scale: str,
    estimand: str,
    reps: np.ndarray,
    n: int,
    n_ev: int,
    marginal_reps: np.ndarray | None,
    risk0: float | None,
    horizon: float,
    alpha: float,
    point: float | None = None,
    marginal_point: float | None = None,
    sample: np.ndarray | None = None,
    n_treated: int | None = None,
    n_control: int | None = None,
    complement_reps: np.ndarray | None = None,
    complement_point: float | None = None,
    complement_n: int | None = None,
    complement_n_ev: int | None = None,
    complement_kind: str | None = None,
    complement_suppress_reason: str | None = None,
) -> dict[str, Any]:
    """One reporting row: bs_mean/CI (+ Delta-vs-marginal, + E-value on the surv scale).

    CIs are BCa (bias-corrected & accelerated): faster-converging and more accurate
    than percentile, so fewer replicates suffice, and its median-bias correction is
    the principled fix for a point estimate landing outside a percentile interval.
    The Delta is computed WITHIN each replicate (reps - marginal_reps) so its
    interval accounts for the correlation between the subgroup and its marginal.
    E-value is attached only on the survival-probability scale.
    """
    bs_mean = float(np.mean(reps))
    pt = bs_mean if point is None else float(point)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    # PRIMARY interval = ordinary percentile bootstrap, so it is the exact dual of
    # p_perc. BCa is kept alongside (it costs nothing, the draws are already here)
    # as the skew-corrected check; where the two disagree materially, boot_skew says
    # why. The previous code reported ONLY BCa and no p at all, which is how a
    # Wald-inverted-BCa-width p elsewhere in the tree ended up non-dual.
    ci_lo, ci_hi = float(np.percentile(reps, lo_q)), float(np.percentile(reps, hi_q))
    bca_lo, bca_hi = bca_ci(reps, pt, alpha, sample=sample)
    pv = bootstrap_pvalues(reps, pt, alpha=alpha)
    row: dict[str, Any] = {
        "scale": scale, "estimand": estimand, "n": int(n), "n_ev": int(n_ev),
        "point": pt, "bs_mean": bs_mean, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "bca_lo": bca_lo, "bca_hi": bca_hi,
        "excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
        # BOOTSTRAP-BIAS DIAGNOSTIC. `point` is the FULL-SAMPLE fit; `ci_lo/ci_hi` are
        # percentiles of the bootstrap distribution. Those are two different centres, so the
        # point estimate can fall OUTSIDE its own reported interval -- and a table that
        # prints "-2.54, 95% CI [-1.99, -0.61]" is indefensible no matter how correct each
        # half is on its own.
        #
        # Two mechanisms can produce the gap and they are NOT distinguishable at small B:
        #   (a) genuine bootstrap bias -- each replicate resamples n rows with replacement so
        #       only ~63% are unique, and a forest fit on fewer effective observations can
        #       shrink its CATEs toward the marginal;
        #   (b) plain Monte-Carlo error in the bootstrap CENTRE, whose own standard error is
        #       se_boot/sqrt(B) and which is therefore badly determined until B is large.
        # Measured on this MIMIC track at B=6, bias_frac was +2.3 on the RMST scale and -1.6
        # on the survival scale -- opposite signs, which is what (b) looks like and what (a)
        # cannot explain. So do not read a small-B gap as evidence of bias; read it as
        # "B is too small to say", and check these flags again at the production B.
        #
        # The historical VUMC tables sidestepped the whole question by reporting `bs_mean`
        # (which sits inside its own percentile CI by construction) and never printing a
        # full-sample point at all. Adding `point` is what exposed the gap.
        #
        # `bias_frac` quantifies it as a fraction of the bootstrap SD, so it is comparable
        # across scales; `point_in_ci` / `point_in_bca` are the flags a reader (or a
        # collation script) can filter on. BCa's z0 term is the principled correction and
        # usually recovers coverage once B is large enough for z0 to be estimable, which is
        # why both intervals are carried.
        "point_in_ci": bool(ci_lo <= pt <= ci_hi),
        "point_in_bca": bool(min(bca_lo, bca_hi) <= pt <= max(bca_lo, bca_hi)),
        "bias_frac": (float((bs_mean - pt) / pv["se_boot"])
                      if np.isfinite(pv["se_boot"]) and pv["se_boot"] > 0 else float("nan")),
        "n_reps": int(len(reps)),
        "se_boot": pv["se_boot"],
        "p": pv["p"], "p_perc": pv["p_perc"], "p_norm": pv["p_norm"],
        "normal_approx_ok": pv["normal_approx_ok"],
        "p_perc_at_floor": pv["p_perc_at_floor"],
        "boot_skew": pv["boot_skew"], "dual_ok": pv["dual_ok"],
    }
    _attach_centring_aware_interval(row, pt, bs_mean, pv["se_boot"], alpha,
                                    scale=scale, risk0=risk0,
                                    n_treated=n_treated, n_control=n_control)
    # Delta vs marginal (same estimand kind): per-replicate difference, so the
    # interval and the p keep the correlation between the subgroup and its marginal.
    if marginal_reps is not None:
        d = reps - marginal_reps
        d_point = float(np.mean(d)) if (point is None or marginal_point is None) else (pt - float(marginal_point))
        d_lo = float(np.percentile(d, lo_q))
        d_hi = float(np.percentile(d, hi_q))
        d_pv = bootstrap_pvalues(d, d_point, alpha=alpha)
        # Report the SAME number the interval and the p are anchored on (d_point),
        # not the bootstrap mean of the deltas. Publishing mean(d) beside an interval
        # centred on d_point is how a row ends up printing an estimate that sits
        # outside its own CI.
        row["delta_vs_marginal"] = float(d_point)
        row["delta_bs_mean"] = float(np.mean(d))
        row["delta_ci_lo"] = d_lo
        row["delta_ci_hi"] = d_hi
        row["delta_bca_lo"], row["delta_bca_hi"] = bca_ci(d, d_point, alpha)
        row["delta_excludes_zero"] = bool(d_lo > 0 or d_hi < 0)
        row["delta_p"] = d_pv["p"]            # primary, and what delta_q_by uses
        row["delta_p_perc"] = d_pv["p_perc"]
        row["delta_p_norm"] = d_pv["p_norm"]
    else:
        row["delta_vs_marginal"] = row["delta_ci_lo"] = row["delta_ci_hi"] = np.nan
        row["delta_bs_mean"] = row["delta_bca_lo"] = row["delta_bca_hi"] = np.nan
        row["delta_p"] = row["delta_p_perc"] = row["delta_p_norm"] = np.nan
        row["delta_excludes_zero"] = False

    # ---- SUBGROUP vs COMPLEMENT ------------------------------------------------------
    # `delta_vs_marginal` compares the subgroup with the WHOLE COHORT, which CONTAINS the
    # subgroup. The comparator is therefore partly the subgroup itself, and the difference
    # is shrunk by exactly (1 - subgroup fraction):
    #
    #     marginal        = p*sub + (1-p)*comp
    #     sub - marginal  = (1-p) * (sub - comp)
    #
    # A common axis (large p) therefore reports only a small fraction of the real contrast.
    # The shrinkage factor differs per axis, so the axes are not comparable with each other --
    # and it differs per SITE, because subgroup prevalence does, so the same biology can
    # read as a failure to replicate.
    #
    # The contrast is built PER REPLICATE (reps - complement_reps), not converted
    # algebraically from delta_vs_marginal, so its interval keeps the correlation between
    # the two arms and does not inherit the marginal's own sampling noise.
    row["complement_kind"] = complement_kind
    row["n_complement"] = None if complement_n is None else int(complement_n)
    row["n_ev_complement"] = None if complement_n_ev is None else int(complement_n_ev)
    row["point_complement"] = (None if complement_point is None
                               else float(complement_point))
    if complement_reps is not None and len(complement_reps) == len(reps):
        dc = reps - complement_reps
        # Anchor the reported difference on the FULL-SAMPLE points where both exist, for
        # the same reason delta_vs_marginal does: publishing mean(dc) beside an interval
        # centred on the point difference is how a row prints an estimate outside its CI.
        dc_point = (float(np.mean(dc)) if (point is None or complement_point is None)
                    else float(pt) - float(complement_point))
        dc_pv = bootstrap_pvalues(dc, dc_point, alpha=alpha)
        row["sub_minus_comp"] = dc_point
        row["sub_minus_comp_bs_mean"] = float(np.mean(dc))
        row["sub_minus_comp_ci_lo"] = float(np.percentile(dc, lo_q))
        row["sub_minus_comp_ci_hi"] = float(np.percentile(dc, hi_q))
        row["sub_minus_comp_bca_lo"], row["sub_minus_comp_bca_hi"] = bca_ci(dc, dc_point, alpha)
        row["sub_minus_comp_excludes_zero"] = bool(
            row["sub_minus_comp_ci_lo"] > 0 or row["sub_minus_comp_ci_hi"] < 0)
        row["sub_minus_comp_p"] = dc_pv["p"]
        row["sub_minus_comp_p_perc"] = dc_pv["p_perc"]
        row["sub_minus_comp_p_norm"] = dc_pv["p_norm"]
        row["sub_minus_comp_se_boot"] = dc_pv["se_boot"]
        row["complement_suppressed"] = False
        row["complement_suppress_reason"] = None
        # The shrinkage factor the vs-marginal number carried, recorded so a reader can
        # reconcile the two columns instead of wondering why they differ.
        # Only meaningful when the contrast is resolvable at all: a ratio taken against a
        # near-zero denominator is a large number that means nothing, and it would be the
        # first thing to catch the eye in a table sorted on it.
        _se = dc_pv["se_boot"]
        _resolvable = (np.isfinite(dc_point) and np.isfinite(_se) and _se > 0
                       and abs(dc_point) > 0.05 * _se)
        if np.isfinite(row.get("delta_vs_marginal", np.nan)) and _resolvable:
            row["vs_marginal_shrinkage"] = float(row["delta_vs_marginal"] / dc_point)
        else:
            row["vs_marginal_shrinkage"] = np.nan
    else:
        for k in ("sub_minus_comp", "sub_minus_comp_bs_mean", "sub_minus_comp_ci_lo",
                  "sub_minus_comp_ci_hi", "sub_minus_comp_bca_lo", "sub_minus_comp_bca_hi",
                  "sub_minus_comp_p", "sub_minus_comp_p_perc", "sub_minus_comp_p_norm",
                  "sub_minus_comp_se_boot", "vs_marginal_shrinkage"):
            row[k] = np.nan
        row["sub_minus_comp_excludes_zero"] = False
        row["complement_suppressed"] = True
        row["complement_suppress_reason"] = complement_suppress_reason or "no_complement"
    # E-value: survival-probability scale only (ratio is defined there).
    if scale == "survival.probability" and risk0 is not None and np.isfinite(risk0):
        # Anchor the E-value on the SAME estimate as the interval and the p-value.
        # It used to be computed from bs_mean, the bootstrap mean, which is the
        # estimate plus the bootstrap bias -- so the reported rr / e_value described a
        # quantity that appeared nowhere else in the row and, being further from the
        # null, made the confounding defence look stronger than the estimate supports.
        ev = evalue_multi(pt, ci_lo, ci_hi, risk0)
        if ev.get("selected") is not None:
            row.update({
                "risk0": ev["risk0"], "rr": ev["rr"], "e_value": ev["e_value"],
                "e_value_ci": ev["e_value_ci"], "evalue_method": ev["selected"],
                "e_value_all": json.dumps({k: round(v["e_value_ci"], 2) for k, v in ev["methods"].items()}),
            })
        elif ev.get("degenerate"):
            # out-of-range survival-prob estimate: no E-value (NaN), but flag WHY so the
            # caller sees a degenerate S(h) rather than a silently missing / exploded value.
            row["risk0"] = float(risk0)
            row["e_value"] = float("nan")
            row["degenerate_survprob"] = True
            row["degenerate_reason"] = ev.get("reason", "")
    return row


class _OneArm(RuntimeError):
    """Only one treatment arm survived the finite-value filter."""


def _propensity_scores(df: pd.DataFrame, cols: Sequence[str], a_col: str):
    """``(X, A, ps, ok)`` for the rows the propensity model can score.

    Lifted verbatim out of positivity_report so that a common-support RESTRICTION
    (a common-support restricted cohort) and the common support this module REPORTS are the
    same object. Two copies of a ten-line recipe is how a restriction ends up trimming to a
    support the diagnostic never described.

    ``ok`` is a boolean mask over df's ROWS, so a caller can map ps back to df.index.
    """
    from sklearn.linear_model import LogisticRegression
    X = df[list(cols)].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(dtype=float)
    A = pd.to_numeric(df[a_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(A) & np.isfinite(X).all(axis=1)
    X, A = X[ok], A[ok].astype(int)
    if len(np.unique(A)) < 2:
        raise _OneArm
    # Standardise so the fit is not dominated by scale differences between covariates.
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    ps = LogisticRegression(max_iter=2000).fit(Xs, A).predict_proba(Xs)[:, 1]
    return X, A, ps, ok


def positivity_report(
    df: pd.DataFrame,
    x_cols: Sequence[str],
    *,
    a_col: str = "A",
    extreme: float = 0.1,
) -> dict[str, Any]:
    """Propensity-score overlap (positivity) diagnostics on the ALIGNED cohort.

    A causal contrast asks "what if this patient had not been co-exposed?". That is
    answerable only where a comparable non-co-exposed patient actually EXISTS. Where
    one does not, the counterfactual is supplied by the model's extrapolation rather
    than by data, and any misspecification is returned to us as an "effect".

    This is not a formality for clopidogrel + PPI. The indications for a PPI in a DAPT
    patient -- prior GI bleed, older age, aspirin, multivessel disease -- are the same
    variables that predict MACE, which is exactly the configuration that destroys
    overlap while making the residual bias point in the harm direction.

    Reported:
      * ps_by_arm      -- deciles of the propensity score in each arm
      * frac_extreme   -- share with ps < 0.1 or > 0.9 (effectively assigned)
      * frac_off_support -- share with no counterpart in the opposite arm at all
      * ipw_ess_frac   -- inverse-probability-weighted effective sample size / n. A low
                          value means a handful of patients carry the estimate.
      * smd_before / smd_after -- standardised mean difference per covariate, unweighted
                          and IPW-weighted. |SMD| > 0.1 is the conventional imbalance flag.
      * trimmed        -- what the cohort would look like restricted to the region of
                          common support, so the caller can see the cost of trimming.

    Returns a dict (written as positivity.json). Never raises: a missing sklearn or a
    degenerate fit downgrades to {"available": False, "reason": ...} rather than taking
    the run down, because this is a diagnostic and the estimates do not depend on it.
    """
    out: dict[str, Any] = {"available": False}
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception as exc:  # noqa: BLE001
        return {**out, "reason": f"sklearn unavailable: {exc}"}
    cols = [c for c in x_cols if c in df.columns]
    if not cols:
        return {**out, "reason": "no x_cols present in cohort"}
    try:
        X, A, ps, ok = _propensity_scores(df, cols, a_col)
    except _OneArm:
        return {**out, "reason": "only one treatment arm present"}
    except Exception as exc:  # noqa: BLE001
        return {**out, "reason": f"propensity fit failed: {exc}"}

    ps = np.clip(ps, 1e-12, 1 - 1e-12)
    t, c = ps[A == 1], ps[A == 0]
    n = len(ps)
    lo_common, hi_common = max(t.min(), c.min()), min(t.max(), c.max())
    off = float(((A == 1) & (ps > c.max())).sum() + ((A == 0) & (ps < t.min())).sum()) / n
    w = np.where(A == 1, 1.0 / ps, 1.0 / (1.0 - ps))
    ess = float(w.sum() ** 2 / (w ** 2).sum())

    def _smd(weights: np.ndarray | None) -> dict[str, float]:
        res = {}
        for j, name in enumerate(cols):
            x = X[:, j]
            if weights is None:
                m1, m0 = x[A == 1].mean(), x[A == 0].mean()
                v1, v0 = x[A == 1].var(ddof=1), x[A == 0].var(ddof=1)
            else:
                w1, w0 = weights[A == 1], weights[A == 0]
                x1, x0 = x[A == 1], x[A == 0]
                m1 = float(np.average(x1, weights=w1)); m0 = float(np.average(x0, weights=w0))
                v1 = float(np.average((x1 - m1) ** 2, weights=w1))
                v0 = float(np.average((x0 - m0) ** 2, weights=w0))
            pooled = math.sqrt(max((v1 + v0) / 2.0, 1e-12))
            res[name] = float((m1 - m0) / pooled)
        return res

    smd_b, smd_a = _smd(None), _smd(w)
    keep = (ps >= lo_common) & (ps <= hi_common)
    deciles = {}
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (ps >= edges[i]) & (ps < edges[i + 1] if i < 9 else ps <= 1.0)
        deciles[f"{edges[i]:.1f}-{edges[i+1]:.1f}"] = {
            "treated": int((A[m] == 1).sum()), "control": int((A[m] == 0).sum())}

    frac_extreme = float(((ps < extreme) | (ps > 1 - extreme)).mean())
    verdict = ("good" if (frac_extreme < 0.10 and off < 0.05 and ess / n > 0.5)
               else "poor" if (frac_extreme > 0.25 or off > 0.15 or ess / n < 0.3)
               else "marginal")
    return {
        "available": True,
        "n": int(n), "n_treated": int((A == 1).sum()), "n_control": int((A == 0).sum()),
        "x_cols_used": cols,
        "ps_range_treated": [float(t.min()), float(t.max())],
        "ps_range_control": [float(c.min()), float(c.max())],
        "common_support": [float(lo_common), float(hi_common)],
        "ps_deciles_by_arm": deciles,
        "frac_extreme": frac_extreme,
        "frac_off_support": off,
        "ipw_ess": ess, "ipw_ess_frac": float(ess / n),
        "smd_before": smd_b, "smd_after_ipw": smd_a,
        "max_abs_smd_before": float(max(abs(v) for v in smd_b.values())),
        "max_abs_smd_after_ipw": float(max(abs(v) for v in smd_a.values())),
        "n_in_common_support": int(keep.sum()),
        "frac_trimmed_if_restricted": float(1.0 - keep.mean()),
        "verdict": verdict,
        "thresholds": {"frac_extreme_flag": 0.10, "frac_off_support_flag": 0.05,
                       "ipw_ess_frac_flag": 0.50, "abs_smd_flag": 0.10},
    }


def cell_report(
    boot: dict[str, np.ndarray],
    dfs: dict[str, pd.DataFrame],
    mask: np.ndarray,
    *,
    label: str,
    marginal_reps: dict[tuple[str, str], np.ndarray] | None,
    horizon: float,
    alpha: float = 0.05,
    min_cell: int = 20,
    min_events: int = 20,
    point: dict[str, np.ndarray] | None = None,
    marginal_point: dict[tuple[str, str], float] | None = None,
    estimands: tuple[str, ...] = ("CATE", "CATT"),
    complement_mask: np.ndarray | None = None,
    complement_kind: str | None = None,
) -> list[dict[str, Any]]:
    """Report for ONE subgroup/cell: RMST x surv x `estimands`.

    `estimands` exists so the MARGINAL table can keep ATT while the SUBGROUP tables drop
    it. A CATT is the treated arm of an already-small stratum -- on these tracks that is
    30-100 people -- so reporting it doubles the rows and the multiplicity to describe
    cells nobody can estimate. The marginal ATT is a different matter: its cell is the
    whole treated arm.

    boot: {scale -> (n_reps x n) bootstrap tau matrix}
    dfs : {scale -> cohort df aligned to that scale's tau columns (A, time, event)}
    Returns up to 4 rows (fewer if an estimand's cell is empty/suppressed).
    """
    mask = np.asarray(mask, dtype=bool)
    rows: list[dict[str, Any]] = []
    for scale, tau_boot in boot.items():
        tau_boot = np.atleast_2d(np.asarray(tau_boot, dtype=float))
        df = dfs[scale]
        A = df["A"].to_numpy(dtype=float)
        ev_col = df["event"].to_numpy(dtype=float)
        t_col = df["time"].to_numpy(dtype=float)
        for estimand, sub in [(e, mask if e == "CATE" else mask & (A == 1))
                              for e in estimands]:
            n = int(sub.sum())
            n_ev = int(ev_col[sub].sum())
            # TWO suppression rules, and the second exists because the first was not enough.
            #
            # `min_cell` counts PEOPLE and satisfies the Rule-of-20 egress requirement. It does
            # not make a cell interpretable. The diazepam `ctx:dementia+` cell passed it with
            # 240 people and FOUR events, and then printed the largest numbers in the whole
            # table -- RR 3.95, E-value 4.29 -- because its control-arm KM risk (0.0102) was
            # estimated from a handful of events and came out at half the cohort-wide baseline.
            # A ratio whose denominator is that unstable is not a finding; it is division by
            # noise, and it lands at the top of any table sorted by effect size.
            #
            # Survival information comes from EVENTS, not from sample size: a cell where nothing
            # happened tells us only that nothing happened. So `min_events` gates on the count
            # that actually carries the estimate. Checked on the completed tracks, 20 removes
            # exactly the cells already flagged as uninterpretable (diazepam dementia n_ev=4;
            # tamsulosin dementia 11 and parkinsons 9 -- both of which also failed FDR) and
            # keeps every cell that survived it, the thinnest being ssri age>=75 at 22.
            if n < min_cell or n_ev < min_events:
                rows.append({"scale": scale, "estimand": estimand, "subgroup": label,
                             "n": n, "n_ev": n_ev, "suppressed": True,
                             "suppress_reason": ("n" if n < min_cell else "n_ev"),
                             "complement_kind": complement_kind,
                             "complement_suppressed": True,
                             "complement_suppress_reason": "subgroup_suppressed"})
                continue
            reps = _mask_reps(tau_boot, sub)
            # The COMPLEMENT arm of this same estimand. For CATT the complement is the
            # TREATED arm of the complement subgroup, mirroring how `sub` is built -- a
            # CATT compared against an all-patients complement would be contrasting two
            # different estimands and the difference would be meaningless.
            c_reps = c_pt = c_n = c_nev = None
            c_reason = None
            if complement_mask is not None:
                cmask = np.asarray(complement_mask, dtype=bool)
                c_sub = cmask if estimand == "CATE" else cmask & (A == 1)
                c_n = int(c_sub.sum())
                c_nev = int(ev_col[c_sub].sum())
                # The SAME two floors the subgroup passed. A contrast against a cell we
                # would refuse to report on its own is not reportable either, and emitting
                # it would put the thinnest cells at the top of any table sorted by size.
                if c_n < min_cell or c_nev < min_events:
                    c_reason = "n" if c_n < min_cell else "n_ev"
                else:
                    c_reps = _mask_reps(tau_boot, c_sub)
                    if point is not None and scale in point and c_sub.sum() > 0:
                        c_pt = float(np.asarray(point[scale], dtype=float)[c_sub].mean())
                    if c_reps is None:
                        c_reason = "empty"
            else:
                c_reason = "not_declared"
            # E-value baseline = control-arm KM risk of the SUBGROUP (the `mask`),
            # NOT of `sub`: for CATT, sub = mask & A==1 is all-treated, so its own
            # control arm is empty -- the correct counterfactual baseline for the
            # treated is the control arm of the same subgroup.
            ctrl = mask & (A == 0)
            risk0 = km_risk(t_col[ctrl], ev_col[ctrl], horizon) if ctrl.sum() > 0 else None
            marg = None
            if marginal_reps is not None:
                marg = marginal_reps.get((scale, estimand))
            pt = None
            samp = None
            if point is not None and scale in point:
                pv = np.asarray(point[scale], dtype=float)
                if sub.sum() > 0:
                    # the per-patient tau INSIDE the cell: the sample the BCa
                    # acceleration must be jackknifed over.
                    samp = pv[sub]
                    pt = float(samp.mean())
            mpt = None
            if marginal_point is not None:
                mpt = marginal_point.get((scale, estimand))
            # Arm sizes of the SUBGROUP, for the independent SE benchmark. `ctrl` is
            # already mask & (A == 0) above; the treated arm is its complement in `mask`.
            row = _cell_row(scale=scale, estimand=estimand, reps=reps, n=n, n_ev=n_ev,
                            marginal_reps=marg, risk0=risk0, horizon=horizon, alpha=alpha,
                            point=pt, marginal_point=mpt, sample=samp,
                            n_treated=int((mask & (A == 1)).sum()),
                            n_control=int(ctrl.sum()),
                            complement_reps=c_reps, complement_point=c_pt,
                            complement_n=c_n, complement_n_ev=c_nev,
                            complement_kind=complement_kind,
                            complement_suppress_reason=c_reason)
            row["subgroup"] = label
            row["suppressed"] = False
            rows.append(row)
    return rows


def reri_boot(
    tau_boot: np.ndarray, gene: np.ndarray, context: np.ndarray, risk0_cells: dict[str, float],
    *, alpha: float = 0.05,
) -> dict[str, Any]:
    """Additive interaction (RERI) on the survival-probability RISK scale, per-replicate.

    RERI = RR11 - RR10 - RR01 + 1 on the TREATED-arm (co-exposed) risk, referenced to the
    (gene-, context-) cell. Each cell's treated risk is its OWN untreated KM baseline minus
    the cell CATE (risk1 = risk0_cell - tau_surv, since tau_surv = S1-S0 = risk0 - risk1).
    CRITICAL: the baseline MUST be cell-specific -- an earlier version used a single shared
    risk0_g0c0 for all four cells, which cancels exactly (net coeff +1-1-1+1=0) and collapses
    RERI to -DiD/r00, i.e. a mere rescaling of the DiD rather than an independent risk-scale
    interaction. Cell-specific baselines keep the baseline-risk interaction term, so RERI and
    DiD are genuinely distinct. Computed per bootstrap replicate for a proper interval;
    RERI>0 = super-additive synergy.
    """
    tau_boot = np.atleast_2d(np.asarray(tau_boot, dtype=float))
    g = np.asarray(gene, dtype=float).ravel() == 1
    c = np.asarray(context, dtype=float).ravel() == 1
    cells = {"g1c1": g & c, "g1c0": g & ~c, "g0c1": ~g & c, "g0c0": ~g & ~c}
    base_ok = all(np.isfinite(risk0_cells.get(k, np.nan)) and risk0_cells[k] > 0 for k in cells)
    if min(v.sum() for v in cells.values()) < 20 or not base_ok:
        return {"suppressed": True}
    # per-replicate TREATED-arm risk in each cell = that cell's OWN untreated baseline - tau.
    risk = {k: risk0_cells[k] - tau_boot[:, v].mean(axis=1) for k, v in cells.items()}
    r00 = np.clip(risk["g0c0"], 1e-6, 1 - 1e-6)
    reri = (risk["g1c1"] / r00) - (risk["g1c0"] / r00) - (risk["g0c1"] / r00) + 1.0
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "suppressed": False,
        "reri": float(np.mean(reri)),
        "ci_lo": float(np.percentile(reri, lo_q)),
        "ci_hi": float(np.percentile(reri, hi_q)),
        "excludes_zero": bool(np.percentile(reri, lo_q) > 0 or np.percentile(reri, hi_q) < 0),
        # NO p-value is emitted here, deliberately. risk0_cells are the four
        # cell-specific KM baselines computed ONCE on the full sample and held fixed
        # across every replicate, so the baseline-risk term contributes ZERO variance
        # and this distribution is narrower than a fully resampled RERI would be. An
        # interval carrying that caveat is defensible; a p-value is not -- it would be
        # anti-conservative by construction, and RERI is exactly the risk-scale synergy
        # claim a referee will attack. The DiD, every component of which IS resampled,
        # is the interaction statistic to defend; use its p and q.
        "baseline_not_resampled": True,
        "p_omitted_reason": "cell baselines are not resampled; see baseline_not_resampled",
    }


def did_contrast(
    tau_boot: np.ndarray,
    gene: np.ndarray,
    context: np.ndarray,
    *,
    alpha: float = 0.05,
    min_cell: int = 20,
    tau_point: np.ndarray | None = None,
) -> dict[str, Any]:
    """Gene x clinical-context difference-in-differences, with a per-replicate CI.

    DiD = [tau(gene+, ctx+) - tau(gene+, ctx-)] - [tau(gene-, ctx+) - tau(gene-, ctx-)]

    The INTERVAL and the p come from computing the contrast WITHIN each bootstrap
    replicate and only then summarising, so they carry the correlation between the four
    cells -- placing four separate CIs side by side does not test an interaction.

    The reported ``did`` is the contrast of the four POINT estimates, not the mean of the
    per-replicate contrasts. That matters for a reason a referee will hit immediately:
    the four cell values printed in Table C (cells_2x2.csv, column `point`) are point
    estimates, so a DiD reported as a bootstrap mean does NOT reproduce when the reader
    subtracts the published cells. Reporting the point-based contrast makes the table
    self-checking. ``did_boot_mean`` keeps the bootstrap mean beside it so the bootstrap
    bias stays visible.
    """
    tau_boot = np.atleast_2d(np.asarray(tau_boot, dtype=float))
    g = np.asarray(gene, dtype=float).ravel() == 1
    c = np.asarray(context, dtype=float).ravel() == 1
    cells = {
        "g1c1": g & c, "g1c0": g & ~c,
        "g0c1": ~g & c, "g0c0": ~g & ~c,
    }
    sizes = {k: int(v.sum()) for k, v in cells.items()}
    if min(sizes.values()) < min_cell:
        return {"suppressed": True, "cells": sizes}

    per_rep = {k: tau_boot[:, v].mean(axis=1) for k, v in cells.items()}
    did_reps = (per_rep["g1c1"] - per_rep["g1c0"]) - (per_rep["g0c1"] - per_rep["g0c0"])
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    cell_boot = {k: float(v.mean()) for k, v in per_rep.items()}
    # POINT cell values -- the same numbers Table C publishes in its `point` column.
    if tau_point is not None:
        tp = np.asarray(tau_point, dtype=float).ravel()
        cell_cate = {k: float(tp[v].mean()) for k, v in cells.items()}
    else:
        cell_cate = dict(cell_boot)
    did_point = ((cell_cate["g1c1"] - cell_cate["g1c0"])
                 - (cell_cate["g0c1"] - cell_cate["g0c0"]))
    pv = bootstrap_pvalues(did_reps, did_point, alpha=alpha)
    return {
        "suppressed": False,
        "cells": sizes,
        # cell_cate = POINT estimates, identical to cells_2x2.csv `point`, so the
        # published DiD subtracts out of the published table exactly.
        "cell_cate": cell_cate,
        "cell_cate_boot_mean": cell_boot,
        "did": float(did_point),
        "did_from_cells": float(did_point),   # kept for backward compatibility
        "did_boot_mean": float(did_reps.mean()),
        "ci_lo": float(np.percentile(did_reps, lo_q)),
        "ci_hi": float(np.percentile(did_reps, hi_q)),
        "excludes_zero": bool(
            np.percentile(did_reps, lo_q) > 0 or np.percentile(did_reps, hi_q) < 0
        ),
        "p": pv["p"], "p_perc": pv["p_perc"], "p_norm": pv["p_norm"],
        "normal_approx_ok": pv["normal_approx_ok"],
        "p_perc_at_floor": pv["p_perc_at_floor"],
        "se_boot": pv["se_boot"], "boot_skew": pv["boot_skew"], "dual_ok": pv["dual_ok"],
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_track(
    cohort_path: Path,
    cfg: TrackConfig,
    out_dir: Path,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
    n_jobs: int = -1,  # parallelise bootstrap replicates across cores (-1 = all)
    allow_degenerate_survprob: bool = False,
    manifest: Path | None = None,
    engine: Any | None = None,
    baselines: Sequence[str] = (),
    perp_tier: str | None = None,
    censoring_estimator: str = "cox",
    resample_scheme: str | None = None,
    censoring_clip_min: float = 0.01,
    censoring_features: str | None = None,
    information_set: str | None = None,
    fdr_primary: str | None = None,
    restrict: str | None = None,
    followup: str = "as_treated",
    drop_ade_components: tuple[str, ...] = (),
    prediction_mode: str | None = None,
    p_primary: str | None = None,
) -> dict[str, Any]:
    """Site extract -> NC-CSF -> ATE/ATT/@risk -> subgroup/DiD, for ONE track.

    ``baselines`` names external estimators to run on the SAME aligned cohort (see
    baselines). They are fitted after NC-CSF so they see the identical rows,
    horizon and covariate lists; running them on the raw extract instead would let a
    bridge-sanitization row drop show up as an estimator difference.
    """
    # The NC-CSF engine lives in a SEPARATE repo (external/nccsf, gitignored here), so a
    # current DUET can sit on top of a stale engine. A stale engine does not crash -- it
    # silently returns wrong survival-probability numbers on every track. Refuse to start.
    _verify_engine_or_die()
    engine = engine or _load_engine()
    out_dir.mkdir(parents=True, exist_ok=True)

    global _P_PRIMARY_OVERRIDE
    _P_PRIMARY_OVERRIDE = resolve_p_primary(p_primary)[0]
    if _P_PRIMARY_OVERRIDE != P_PRIMARY:
        LOGGER.warning("[%s] PRIMARY p OVERRIDDEN to %s (the frozen rule is %s, %s). This "
                       "is a SENSITIVITY run and must not be pooled with the primary one.",
                       cfg.key, _P_PRIMARY_OVERRIDE, P_PRIMARY, P_PRIMARY_RULE_VERSION)
    df = load_cohort(cohort_path, cfg, manifest=manifest,
                     information_set=information_set, restrict=restrict,
                     followup=followup,
                     drop_ade_components=tuple(drop_ade_components))
    if perp_tier:
        need = ["perp_strong", "perp_moderate", "perp_weak"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(
                f"--perp-tier needs {missing}, which the extraction emits from inh_overlap. "
                "This cohort predates them; re-extract before running the tier series.")
        st, mo, wk = (df[c].to_numpy(dtype=float) == 1 for c in need)
        # HIGHEST TIER WINS. The flags are not mutually exclusive -- 227 of the SSRI track's
        # 5,760 treated carry both a strong and a weak inhibitor (omeprazole alongside
        # fluconazole is the common shape), so a membership test would put the same patient in
        # the strong run AND the weak run and blunt the very contrast the series exists to
        # make. Assigning each treated subject to the strongest inhibitor they received
        # partitions the arm, and it is the right pharmacology besides: once CYP2C19 is hit by
        # a >=5-fold inhibitor, a 1.25-2-fold one adds little.
        tier_of = {"strong": st, "moderate": mo & ~st, "weak": wk & ~st & ~mo}
        keep_treated = tier_of[perp_tier]
        drop = (df["A"].to_numpy(dtype=float) == 1) & ~keep_treated
        LOGGER.info("[%s] perp tiers among treated: strong=%d moderate=%d weak=%d "
                    "(highest-tier-wins partition)", cfg.key,
                    int(tier_of["strong"].sum()), int(tier_of["moderate"].sum()),
                    int(tier_of["weak"].sum()))
        LOGGER.info("[%s] --perp-tier %s: dropping %d treated row(s) from other tiers; "
                    "the control arm is untouched", cfg.key, perp_tier, int(drop.sum()))
        df = df.loc[~drop].reset_index(drop=True)
        if int(df["A"].sum()) == 0:
            raise ValueError(f"[{cfg.key}] no treated subject has a {perp_tier}-tier perpetrator.")
    LOGGER.info("[%s] cohort n=%d treated=%d events=%d",
                cfg.key, len(df), int(df["A"].sum()), int(df["event"].sum()))

    x_cols, w_cols, z_cols = list(cfg.x_cols), list(cfg.w_cols), list(cfg.z_cols)
    horizon = float(cfg.horizon)

    # survival.probability horizon-degeneracy guard (RMST is unaffected -- it integrates
    # over [0,h]). grf's survival.probability CATE collapses to a silent ~0 when h sits
    # at/beyond the administrative-censoring boundary (both arms pinned to the KM tail),
    # exactly the case the profiler flags with survprob_ok=False / recommended_horizon.
    # This uses the ACTUAL observed follow-up, so it stays correct across any re-extraction.
    #
    # IT RAISES RATHER THAN WARNS when nothing at all survives past h. It used to warn, and a
    # warning is not enough: eight of nine tracks were registered with horizon == h_cap, the
    # guard fired on every one of them into a background log, and the run would have spent two
    # and a half hours producing a survprob CATE that was structurally ~0 alongside an RMST that
    # looked perfectly healthy. A degenerate estimand that still prints a number is worse than a
    # crash, because it gets interpreted.
    #
    # The zero case is not a data quirk, it is arithmetic: the v2 extraction hard-clips `time` at
    # h_cap, so `time > h_cap` is 0% on every track by construction and any horizon equal to the
    # cap is degenerate before the data is looked at. --allow-degenerate-survprob exists for
    # deliberately reproducing an old run; it should not be used to get past this.
    if "survival.probability" in cfg.targets:
        # MEASURED BEFORE TRUNCATION, not after. `load_cohort` now censors every subject at
        # the horizon (v2-hard-soft-stop), so by the time this runs `time > horizon` is 0 for
        # everyone BY CONSTRUCTION and this guard fired on every cohort -- including healthy
        # ones, which would have blocked every clean rerun. The truncation diagnostics carry
        # the pre-truncation count, which is what the guard was always asking: did the
        # extraction follow anyone past h, or was it already clipped there?
        _fu = (df.attrs.get("followup_diag") or {}) if hasattr(df, "attrs") else {}
        _n_beyond, _n_rows = _fu.get("n_beyond_horizon"), _fu.get("n_rows")
        if _n_beyond is not None and _n_rows:
            frac_beyond_h = float(_n_beyond) / float(_n_rows)
            _max_in = float(_fu.get("max_time_in") or df["time"].max())
        else:
            # A frame that never went through truncation; read it directly rather than assume.
            frac_beyond_h = float((df["time"].to_numpy(dtype=float) > horizon).mean())
            _max_in = float(df["time"].max())
        if frac_beyond_h <= 0.0 and not allow_degenerate_survprob:
            raise ValueError(
                f"[{cfg.key}] survival.probability at h={int(horizon)} is degenerate by "
                f"construction: NO subject has follow-up beyond h (max follow-up as "
                f"extracted = {_max_in:.0f} d). The horizon must sit strictly INSIDE the "
                f"follow-up window -- the extraction clips `time` at h_cap, so horizon == h_cap "
                f"always lands here. Lower TrackConfig.horizon (2/3 of h_cap is the convention "
                f"used across this registry), or pass --allow-degenerate-survprob to reproduce "
                f"an older run deliberately."
            )
        if frac_beyond_h < 0.02:
            LOGGER.warning(
                "[%s] survival.probability guard: only %.1f%% of subjects have follow-up "
                "beyond h=%d -- the survprob CATE may be a degenerate ~0 (RMST unaffected). "
                "Re-run the profiler and lower the common horizon if this fires.",
                cfg.key, frac_beyond_h * 100.0, int(horizon))

    # --- Fit NC-CSF once per scale; collect bootstrap tau matrices ------------
    # run_full_refit_bootstrap returns (tau_boot, failures, aligned_df): the 3rd
    # element is the COHORT df AFTER any bridge-sanitization row drops, and the
    # per-patient point tau is written to <scale_dir>/tau_point.csv (aligned to
    # that df's person_ids). We MUST read tau_point from there (not the returned
    # df, which has no tau column) and derive A / at_risk / all masks from the
    # ALIGNED df, or a length-N mask would be applied to N-k tau columns.
    boot: dict[str, np.ndarray] = {}
    point: dict[str, np.ndarray] = {}
    dfs: dict[str, pd.DataFrame] = {}
    aligned_df: pd.DataFrame | None = None
    for target in cfg.targets:
        # NESTED PARALLELISM BUDGET. Two levels can use cores: the bootstrap (n_jobs
        # replicate workers) and the forest inside each fit (NCCSFRunConfig.n_jobs). The
        # config field defaults to 1 with a comment saying keep it there -- correct when
        # the bootstrap is saturating the machine, wrong otherwise, and run_track never
        # passed the field at all. So --n-boot 0 ran the whole sweep at ~110% CPU on an
        # 8-vCPU box: no replicates to parallelise and a single-threaded forest.
        #
        # Give the forest whatever the bootstrap is not using. With B=200 and --n-jobs 8
        # the bootstrap already saturates and the forest correctly gets 1; with B=0 the
        # bootstrap gets nothing and the forest takes all 8. DUET_MODEL_N_JOBS overrides.
        _cores = int(os.environ.get("DUET_TOTAL_CORES", os.cpu_count() or 1))
        _boot_workers = _cores if int(n_jobs) in (-1, 0) else max(1, int(n_jobs))
        _model_jobs = int(os.environ.get("DUET_MODEL_N_JOBS", "0")) or max(
            1, _cores // max(1, min(_boot_workers, max(1, int(n_boot)) if n_boot else 1)))
        LOGGER.info("[%s/%s] parallel budget: %d core(s), bootstrap workers=%s, forest n_jobs=%d",
                    cfg.key, target, _cores,
                    _boot_workers if n_boot else "0 (B=0)", _model_jobs)
        # --censoring-features names columns; the engine indexes into the assembled
        # [X | W | Z] design, so resolve here where the three lists are still in scope.
        _cens_idx = None
        if censoring_features:
            _order = list(x_cols) + list(w_cols) + list(z_cols)
            _want = [c.strip() for c in censoring_features.split(",") if c.strip()]
            _miss = [c for c in _want if c not in _order]
            if _miss:
                raise ValueError(
                    f"[{cfg.key}] --censoring-features names columns that are not in "
                    f"X/W/Z: {_miss}. Available: {_order}")
            _cens_idx = tuple(_order.index(c) for c in _want)
            LOGGER.info("[%s/%s] censoring design restricted to %d of %d columns: %s",
                        cfg.key, target, len(_cens_idx), len(_order), _want)
        if censoring_clip_min != 0.01:
            LOGGER.info("[%s/%s] IPCW weight cap = %.0fx (censoring_clip_min=%.3f)",
                        cfg.key, target, 1.0 / censoring_clip_min, censoring_clip_min)
        _scheme = resample_scheme or cfg.resample_scheme
        if resample_scheme and resample_scheme != cfg.resample_scheme:
            LOGGER.info("[%s/%s] resample scheme %s -> %s", cfg.key, target,
                        cfg.resample_scheme, resample_scheme)
        if _scheme == "subsample":
            LOGGER.warning("[%s/%s] subsample is a DIAGNOSTIC scheme: replicates are drawn at "
                           "0.632n without replacement, so the interval width is the width at "
                           "that smaller n and is NOT rescaled here. Read the centre.",
                           cfg.key, target)
        # The mode travels ON the config so every bootstrap worker gets it with the frozen
        # dataclass; the point fit and its replicates must be the same estimator.
        _pmode, _pspec = resolve_prediction_mode(prediction_mode)
        assert_prediction_mode_scheme(_pmode, _scheme)
        if _pspec["bridge"] != "refit_average":
            LOGGER.info("[%s/%s] tau served OUT-OF-FOLD (%s): stage-1 bridge from "
                        "_train_x_final, forest=%s. resample=%s.",
                        cfg.key, target, _pmode, _pspec["forest"], _scheme)
        run_cfg = engine.NCCSFRunConfig(target=target, horizon=horizon, random_state=seed,
                                        n_jobs=_model_jobs,
                                        censoring_estimator=censoring_estimator,
                                        censoring_clip_min=censoring_clip_min,
                                        censoring_feature_index=_cens_idx,
                                        prediction_mode=_pmode)
        if censoring_estimator != "cox":
            LOGGER.info("[%s/%s] PRIMARY censoring nuisance = %s (marginal; no covariates, "
                        "so nothing for a bootstrap replicate to memorise)",
                        cfg.key, target, censoring_estimator)
        scale_dir = out_dir / target.replace(".", "_")
        scale_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("[%s] fitting NC-CSF (%s, h=%d) + %d full-refit bootstrap reps "
                    "(resample=%s)", cfg.key, target, cfg.horizon, n_boot,
                    _scheme)
        tau_boot, failures, df_out = engine.run_full_refit_bootstrap(
            df, scale_dir, x_cols, w_cols, z_cols, run_cfg, n_boot, seed, True,
            n_jobs=n_jobs, resample_scheme=_scheme,
        )
        if failures:
            LOGGER.warning("[%s/%s] %d bootstrap replicate(s) failed", cfg.key, target, len(failures))
        tau_point = pd.read_csv(scale_dir / "tau_point.csv")["tau_nccsf"].to_numpy(dtype=float)
        if tau_boot.shape[1] != len(df_out) or len(tau_point) != len(df_out):
            raise RuntimeError(
                f"[{cfg.key}/{target}] alignment error: tau_boot cols={tau_boot.shape[1]}, "
                f"tau_point={len(tau_point)}, df={len(df_out)}."
            )
        boot[target] = np.atleast_2d(np.asarray(tau_boot, dtype=float))
        point[target] = tau_point
        dfs[target] = df_out
        # All scales share the same cohort/sanitization, so the aligned df is the
        # same across scales; keep the first for mask construction.
        if aligned_df is None:
            aligned_df = df_out
        elif len(df_out) != len(aligned_df):
            LOGGER.warning("[%s] scale %s cohort n=%d differs from %d; masks use the first.",
                           cfg.key, target, len(df_out), len(aligned_df))

    df = aligned_df if aligned_df is not None else df
    at_risk = df[cfg.at_risk_col].to_numpy(dtype=float) if cfg.at_risk_col in df.columns else None
    if cfg.at_risk_col and at_risk is None:
        LOGGER.warning("at-risk column '%s' absent; @risk/DiD will be skipped", cfg.at_risk_col)
    A = df["A"].to_numpy(dtype=float)

    # --- Marginal (per-scale, per-estimand) replicate means + point estimates,
    #     so subgroups are differenced against the RIGHT marginal (CATE vs ATE,
    #     CATT vs ATT) with BCa correction.
    marginal_reps: dict[tuple[str, str], np.ndarray] = {}
    marginal_point: dict[tuple[str, str], float] = {}
    for scale, tau_boot in boot.items():
        marginal_reps[(scale, "CATE")] = tau_boot.mean(axis=1)                     # ATE
        marginal_point[(scale, "CATE")] = float(point[scale].mean())
        att = _mask_reps(tau_boot, A == 1)                                         # ATT
        if att is not None:
            marginal_reps[(scale, "CATT")] = att
            marginal_point[(scale, "CATT")] = float(point[scale][A == 1].mean())

    # === Positivity / overlap diagnostic ====================================
    # Run on the ALIGNED cohort with the SAME x_cols the forest saw, so the diagnostic
    # describes the rows the estimate is actually built from. Written unconditionally:
    # a referee asks for this, and its absence is itself a finding.
    pos = positivity_report(df, x_cols)
    (out_dir / "positivity.json").write_text(json.dumps(pos, indent=2))
    if pos.get("available"):
        LOGGER.info("[%s] positivity: verdict=%s  extreme=%.1f%%  off-support=%.1f%%  "
                    "IPW-ESS=%.0f%%  max|SMD| %.2f -> %.2f (IPW)",
                    cfg.key, pos["verdict"], 100 * pos["frac_extreme"],
                    100 * pos["frac_off_support"], 100 * pos["ipw_ess_frac"],
                    pos["max_abs_smd_before"], pos["max_abs_smd_after_ipw"])
        if pos["verdict"] == "poor":
            LOGGER.warning("[%s] POOR overlap: a large share of the estimate is model "
                           "EXTRAPOLATION, not comparison. Report the common-support "
                           "restricted re-estimate alongside (%d of %d rows would remain).",
                           cfg.key, pos["n_in_common_support"], pos["n"])
    else:
        LOGGER.warning("[%s] positivity diagnostic unavailable: %s", cfg.key,
                       pos.get("reason"))

    # === Table A: OVERALL (RMST x surv  x  {ATE, ATT}) =======================
    whole = np.ones(len(A), dtype=bool)
    overall = cell_report(boot, dfs, whole, label="overall",
                          marginal_reps=None, horizon=horizon, point=point)
    for r in overall:  # relabel CATE/CATT -> ATE/ATT at the marginal level
        r["estimand"] = {"CATE": "ATE", "CATT": "ATT"}[r["estimand"]]
        r["track"] = cfg.key
    # @risk: the effect in the at-risk genotype. TrackConfig documents at_risk_col as
    # driving an "@risk estimand", but the headline table only ever carried ATE/ATT --
    # the number was reachable only as the 'gene:at_risk' row of Table B. For a
    # drug-gene-interaction paper this IS the headline quantity, so it belongs in the
    # headline table under its own name.
    if at_risk is not None and (at_risk == 1).sum() > 0:
        for r in cell_report(boot, dfs, at_risk == 1, label="overall@risk",
                             marginal_reps=None, horizon=horizon, point=point):
            r["estimand"] = {"CATE": "@risk", "CATT": "@risk_treated"}[r["estimand"]]
            r["track"] = cfg.key
            overall.append(r)
    overall_df = pd.DataFrame(overall)
    overall_df.to_csv(out_dir / "headline_estimands.csv", index=False)

    # --- external baselines on the SAME aligned cohort ---------------------------
    # Fitted here, after alignment, so every estimator sees identical rows. risk0 is taken
    # from the NC-CSF survival-probability row so the baselines' E-values are computed
    # against the same untreated baseline risk rather than a separately estimated one.
    if baselines:
        try:
            import baselines as _bl
            _r0 = overall_df.loc[
                (overall_df["scale"] == "survival.probability")
                & (overall_df["estimand"] == "ATE"), "risk0"]
            _r0 = float(_r0.iloc[0]) if len(_r0) and pd.notna(_r0.iloc[0]) else None
            _bl.run_baselines(
                df, x_cols=x_cols, w_cols=w_cols, z_cols=z_cols, horizon=horizon,
                targets=list(cfg.targets), out_dir=out_dir, methods=list(baselines),
                n_boot=n_boot, seed=seed, risk0=_r0,
            )
        except Exception as exc:  # noqa: BLE001 - baselines never sink the NC-CSF run
            LOGGER.warning("[%s] baselines failed (%s); NC-CSF results are unaffected",
                           cfg.key, exc)

    # --- FDR bridge + degeneracy routing ----------------------------------------
    #     a cross-track FDR step expects the AoU-unified contract (<dir>/boot_means.csv with a
    #     `boot_mean_tau` column + <dir>/summary.json); run_track otherwise only persists
    #     per-scale tau_point/cate_distribution, so the bootstrap cohort-mean distribution the
    #     FDR p-value needs is lost. We emit boot_means on BOTH scales and, critically, ROUTE
    #     the default the FDR stage reads AWAY from a DEGENERATE survival-probability estimate
    #     (else compute_fdr would score a known-harmful pair like clopidogrel+PPI as non-harm,
    #     because its degenerate survprob reps center at the wrong sign, e.g. +0.25).
    def _ate_bs(scale):
        r = overall_df[(overall_df["estimand"] == "ATE") & (overall_df["scale"] == scale)]
        return float(r["bs_mean"].iloc[0]) if len(r) else None
    sp_ate, rm_ate = _ate_bs("survival.probability"), _ate_bs("RMST")
    sp_row = overall_df[(overall_df["estimand"] == "ATE") & (overall_df["scale"] == "survival.probability")]
    flagged = bool(sp_row["degenerate_survprob"].iloc[0]) if (
        "degenerate_survprob" in overall_df.columns and len(sp_row)
        and pd.notna(sp_row["degenerate_survprob"].iloc[0])) else False
    sign_disagree = (sp_ate is not None and rm_ate is not None and np.isfinite(sp_ate) and np.isfinite(rm_ate)
                     and sp_ate * rm_ate < 0 and abs(sp_ate) > 1e-3 and abs(rm_ate) > 1e-2)
    survprob_degenerate = bool(flagged or sign_disagree)
    if survprob_degenerate:
        LOGGER.warning(
            "[%s] survival.probability DEGENERATE (survprob ATE=%s, RMST ATE=%s, evalue_flagged=%s) "
            "at h=%d: S(h) untrustworthy (horizon at/beyond follow-up or heavy censoring). The FDR "
            "bridge routes this track's default boot_means.csv to the ROBUST RMST scale; report RMST.",
            cfg.key, f"{sp_ate:+.4f}" if sp_ate is not None else "NA",
            f"{rm_ate:+.4f}" if rm_ate is not None else "NA", flagged, int(horizon))

    have_sp = ("survival.probability", "CATE") in marginal_reps
    have_rmst = ("RMST", "CATE") in marginal_reps
    if have_sp:
        pd.DataFrame({"boot_mean_tau": np.asarray(marginal_reps[("survival.probability", "CATE")], float)}
                     ).to_csv(out_dir / "boot_means_survprob.csv", index=False)
    if have_rmst:
        pd.DataFrame({"boot_mean_tau": np.asarray(marginal_reps[("RMST", "CATE")], float)}
                     ).to_csv(out_dir / "boot_means_RMST.csv", index=False)
    # Choose the DEFAULT boot_means.csv scale: survival.probability for healthy tracks (the
    # primary estimand), RMST when survprob is degenerate or absent. compute_fdr's estimand
    # column then reflects the ACTUAL scale, so its dual-estimand guard fails LOUD (not silent)
    # if a mixed family is pooled -- prompting a single-scale re-run (--estimand RMST).
    if have_sp and not survprob_degenerate:
        default_scale, default_reps = "survival.probability", marginal_reps[("survival.probability", "CATE")]
    elif have_rmst:
        default_scale, default_reps = "RMST", marginal_reps[("RMST", "CATE")]
    elif have_sp:
        default_scale, default_reps = "survival.probability", marginal_reps[("survival.probability", "CATE")]
    else:
        default_scale, default_reps = None, None
    if default_scale is not None:
        pd.DataFrame({"boot_mean_tau": np.asarray(default_reps, float)}).to_csv(out_dir / "boot_means.csv", index=False)
        ev_col = df["event"].to_numpy(dtype=float) if "event" in df.columns else np.array([])
        n_ev = int(ev_col.sum()) if ev_col.size else None
        summary = {
            "track": cfg.key, "horizon": int(horizon), "analysis": "B",
            "estimand": default_scale, "nccsf_config": {"target": default_scale},
            "degenerate_survprob": survprob_degenerate,           # surfaced INTO the FDR stage
            "fdr_scale_used": default_scale,
            "scales_available": [s for s, ok in (("survival.probability", have_sp), ("RMST", have_rmst)) if ok],
            "cohort": {
                "n": int(len(df)), "n_treated": int((A == 1).sum()), "n_events": n_ev,
                # low-power heuristic: too few events for a stable per-horizon estimate (a
                # pre-hoc power criterion may override; None only when events are unknown).
                "low_power_flag": (bool(n_ev < 25) if n_ev is not None else None),
            },
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    # === Table B: SUBGROUPS (each: RMST x surv x {CATE, CATT} + Delta vs marginal)
    sub_rows: list[dict[str, Any]] = []
    subgroup_masks: dict[str, np.ndarray] = {}
    # THE COMPARATOR for each subgroup's absolute effect, and what kind of comparator it is.
    #   binary_partner   the declared other half of a two-level axis (ctx:X+ <-> ctx:X-,
    #                    gene:at_risk <-> gene:reference). A clean contrast.
    #   pooled_remainder everyone not in this subgroup, which for a metaboliser LEVEL pools
    #                    classes that sit at opposite ends of the activity scale (a PM has no
    #                    CYP2C19 left to inhibit; an RM/UM has the most). Still reported,
    #                    because "IM vs everyone else" is a real question, but flagged so it
    #                    is never read as a like-for-like contrast.
    # A subgroup with no entry here gets no complement contrast at all rather than a
    # silently-defaulted `~mask`.
    complement_masks: dict[str, np.ndarray] = {}
    complement_kinds: dict[str, str] = {}
    # WHICH subgroup rows enter the FDR family. Every row is REPORTED; only these are
    # COUNTED in m. The excluded ones are not independent tests, they are algebraic
    # restatements of the included ones:
    #   * gene:at_risk is the SAME MASK as gene_level:NM_IM, and gene:reference is
    #     exactly (PM | RM_UM). Counting both would put a literally duplicated p-value
    #     into one BH/BY family.
    #   * ctx:X- is the complement of ctx:X+. Given the marginal, one determines the
    #     other (ATE = w*CATE+ + (1-w)*CATE-), so the pair is one test, not two, and
    #     counting both doubles m with perfectly anti-correlated members.
    # This is the number a referee will contest, so it is computed explicitly here and
    # written into every row as family_m rather than being an emergent side effect.
    fdr_members: set[str] = set()
    if at_risk is not None:
        subgroup_masks["gene:at_risk"] = at_risk == 1
        subgroup_masks["gene:reference"] = at_risk == 0
        complement_masks["gene:at_risk"] = at_risk == 0
        complement_masks["gene:reference"] = at_risk == 1
        complement_kinds["gene:at_risk"] = "binary_partner"
        complement_kinds["gene:reference"] = "binary_partner"
    # Ordered metaboliser levels. These are reported ALONGSIDE the binary contrast,
    # not instead of it: the DiD still needs a two-level gene axis, but a reader must
    # be able to see that the "reference" arm is a mix of PM and RM/UM.
    lvl_counts: list[str] = []
    gene_level_skipped: dict[str, str] = {}
    for lbl, spec in cfg.gene_levels:
        _l, mk, why = derive_context_axis(df, spec)
        if why in ("missing", "non_binary"):
            raise ValueError(
                f"[{cfg.key}] gene level '{lbl}' spec '{spec}' is a CONFIG error ({why}). "
                f"The registry and the extract disagree; fix one of them."
            )
        if mk is None:
            # DATA property (a level nobody in this cohort falls into). Record it -- a
            # missing metaboliser level is itself reportable -- but do not stop the run.
            gene_level_skipped[lbl] = why
            LOGGER.warning("[%s] gene level '%s' not usable in this cohort (%s); skipped",
                           cfg.key, lbl, why)
            continue
        subgroup_masks[f"gene_level:{lbl}"] = mk
        complement_masks[f"gene_level:{lbl}"] = ~mk
        complement_kinds[f"gene_level:{lbl}"] = "pooled_remainder"
        lvl_counts.append(f"{lbl}={int(mk.sum())}")
    # A level that is exactly the union of other levels (e.g. NM_IM = IM | NM, kept so the
    # ladder can be read against the binary at-risk contrast) carries no information the
    # others do not, so it is REPORTED but excluded from m. Detected rather than declared,
    # so adding a level later cannot silently reintroduce a duplicate into the family.
    _lv = {lbl: subgroup_masks[f"gene_level:{lbl}"] for lbl, _ in cfg.gene_levels
           if f"gene_level:{lbl}" in subgroup_masks}
    _redundant: list[str] = []
    _kept: dict[str, np.ndarray] = {}
    for lbl, mk in _lv.items():
        # (a) UNION of other levels: e.g. PM_IM = PM | IM, or WARF_SENS = PM_IM | VKORC1.
        subs = [v for k, v in _lv.items() if k != lbl and (v & ~mk).sum() == 0]
        if subs and np.array_equal(np.logical_or.reduce(subs), mk):
            _redundant.append(lbl)
            continue
        # (b) COMPLEMENT of the levels already kept: in a partition (PM / IM / NM) the last
        # rung carries no information the others do not, exactly as a subgroup's complement
        # does not. Checked against the KEPT set so that whichever rung is declared last is
        # the one dropped -- deterministic, and it leaves a genuine partition with k-1
        # independent members rather than k.
        if _kept:
            rest = ~np.logical_or.reduce(list(_kept.values()))
            if np.array_equal(rest, mk):
                _redundant.append(lbl)
                continue
        _kept[lbl] = mk
        # FROZEN 2026-09-26 (FDR_FAMILY_INCLUDES_GENOTYPE=False): the genotype rungs are
        # REPORTED but do not enter m, matching the manuscript, whose stated reason is that
        # genotype enters through X and is not a reported clinical subgroup. The pipeline
        # used to count them, giving m = 17-19 against the manuscript's 15-16. Measured
        # impact: BH 54 -> 54, BY 50 -> 49.
        if FDR_FAMILY_INCLUDES_GENOTYPE:
            fdr_members.add(f"gene_level:{lbl}")
    if _redundant:
        LOGGER.info("[%s] gene levels excluded from the FDR family as unions of others: %s",
                    cfg.key, ", ".join(_redundant))
    if _lv:
        covered = np.logical_or.reduce(list(_lv.values()))
        LOGGER.info("[%s] gene levels: %s (uncovered=%d%s)", cfg.key,
                    ", ".join(lvl_counts), int((~covered).sum()),
                    f"; skipped {gene_level_skipped}" if gene_level_skipped else "")
        if int((~covered).sum()):
            LOGGER.warning("[%s] %d patient(s) fall in NO gene level; the levels do not "
                           "partition the cohort.", cfg.key, int((~covered).sum()))
    if cfg.nc_population_level:
        known = {lbl for lbl, _ in cfg.gene_levels}
        if cfg.nc_population_level not in known:
            raise ValueError(
                f"[{cfg.key}] nc_population_level='{cfg.nc_population_level}' is not one of "
                f"the declared gene_levels {sorted(known)}.")
        # HARD GUARD. The falsification battery's null stratum must not be the at-risk
        # stratum. If they overlap, the negative control is testing the hypothesis
        # instead of falsifying it, and a null there would be evidence against us.
        nc_mask = subgroup_masks[f"gene_level:{cfg.nc_population_level}"]
        if at_risk is not None:
            overlap = int((nc_mask & (at_risk == 1)).sum())
            if overlap:
                raise ValueError(
                    f"[{cfg.key}] nc_population_level='{cfg.nc_population_level}' overlaps the "
                    f"at-risk genotype in {overlap} patient(s). The falsification null stratum "
                    f"must be DISJOINT from at_risk_col='{cfg.at_risk_col}'."
                )
        LOGGER.info("[%s] falsification nc_population stratum = gene_level:%s (n=%d), "
                    "disjoint from at-risk", cfg.key, cfg.nc_population_level, int(nc_mask.sum()))
    # Resolve every declared context axis ONCE; both Table B and Table C use this
    # same list so a subgroup row and its 2x2 cells can never disagree about what
    # "ctx+" means.
    ctx_axes: list[tuple[str, np.ndarray]] = []
    config_errors: dict[str, str] = {}
    ctx_skipped: dict[str, str] = {}
    for ctx in cfg.context_cols:
        lbl, mk, why = derive_context_axis(df, ctx)
        if why in ("missing", "non_binary"):
            config_errors[ctx] = why
        elif mk is None:
            ctx_skipped[ctx] = why
        else:
            ctx_axes.append((lbl, mk))
    if config_errors:
        # RAISE on CONFIG errors only. A declared axis whose column is absent, or is
        # continuous with no threshold, means the registry and the extract disagree --
        # a human has to fix one of them, and continuing would leave the SAP claiming
        # an axis was examined when no row for it exists.
        raise ValueError(
            f"[{cfg.key}] {len(config_errors)} context axis/axes are CONFIG errors: "
            f"{config_errors}. Each must be a 0/1 column present in the extract, or carry "
            f"an explicit threshold (e.g. 'ckd_stage>=3'). Fix the extract or TRACKS."
        )
    if ctx_skipped:
        # DATA-degenerate: the column is there and binary, but this cohort has nobody
        # on one side (often because the axis is also an exclusion criterion) or too
        # few to form a 2x2. Recorded in the manifest so the axis count in the paper
        # matches the axis count in the output.
        LOGGER.warning("[%s] %d context axis/axes not usable in this cohort (recorded, "
                       "not fatal): %s", cfg.key, len(ctx_skipped), ctx_skipped)
    LOGGER.info("[%s] context axes resolved: %d/%d (%s)", cfg.key, len(ctx_axes),
                len(cfg.context_cols), ", ".join(lbl for lbl, _ in ctx_axes))
    for label, cmask in ctx_axes:
        subgroup_masks[f"ctx:{label}+"] = cmask
        subgroup_masks[f"ctx:{label}-"] = ~cmask
        # Each half's comparator is the OTHER half -- not `~mask` recomputed, so the two
        # rows of an axis are guaranteed to be exact mirrors of one contrast.
        complement_masks[f"ctx:{label}+"] = ~cmask
        complement_masks[f"ctx:{label}-"] = cmask
        complement_kinds[f"ctx:{label}+"] = "binary_partner"
        complement_kinds[f"ctx:{label}-"] = "binary_partner"
        fdr_members.add(f"ctx:{label}+")
    for label, m in subgroup_masks.items():
        for r in cell_report(boot, dfs, m, label=label, marginal_reps=marginal_reps,
                             estimands=tuple(cfg.subgroup_estimands),
                             horizon=horizon, point=point, marginal_point=marginal_point,
                             complement_mask=complement_masks.get(label),
                             complement_kind=complement_kinds.get(label)):
            r["track"] = cfg.key
            r["fdr_member"] = label in fdr_members
            sub_rows.append(r)
    if sub_rows:
        # FAMILY = one (scale, estimand) sheet of subgroup axes. Declared explicitly
        # and recorded in the `family`/`family_m` columns, because "how many tests"
        # is the most contestable number in any multiplicity correction.
        sub_df = add_fdr(pd.DataFrame(sub_rows), family_cols=["scale", "estimand"],
                         primary=fdr_primary)
        # TWO distinct hypotheses live in this table and each needs its OWN q:
        #   q_by / q_bh        <- from `p`: "is the effect non-zero IN this subgroup?"
        #   delta_q_by/_bh     <- from `delta_p`: "does this subgroup DIFFER from the
        #                         cohort as a whole?", i.e. effect MODIFICATION.
        # These are different questions and the second is the one an effect-modification
        # claim rests on. Correcting only the first and then quoting it beside a delta --
        # which is what happened before -- produces the impossible pairing of a q smaller
        # than the p it is supposed to bound.
        sub_df = add_fdr_extra(sub_df, family_cols=["scale", "estimand"],
                               p_col="delta_p", prefix="delta_", primary=fdr_primary)
        # THIRD correction, for the subgroup-vs-complement contrast. Same family and the
        # SAME membership rule, so m does not change: ctx:X+ and ctx:X- give exactly
        # opposite sub_minus_comp values, so the pair is still one test, and the frozen
        # multiplicity rule (docs/multiplicity_rule.md) is untouched.
        sub_df = add_fdr_extra(sub_df, family_cols=["scale", "estimand"],
                               p_col="sub_minus_comp_p", prefix="sub_minus_comp_",
                               primary=fdr_primary)
        # BOTH p DEFINITIONS ARE CORRECTED. The three q families above come from `p`, which
        # the frozen rule makes p_perc. p_perc has a floor of 2/(B+1), so it is the
        # conservative choice and it costs real significance (measured: main 93 -> 71,
        # delta 49 -> 37). Emitting the p_norm correction alongside it turns that from a
        # decision that needs a second multi-day run into a column comparison on this one.
        # Nothing primary changes: these are additional `pnorm_`-prefixed columns, family
        # membership and m are shared, and q_primary still resolves off `p`.
        for _pc, _px in (("p_norm", "pnorm_"),
                         ("delta_p_norm", "delta_pnorm_"),
                         ("sub_minus_comp_p_norm", "sub_minus_comp_pnorm_")):
            sub_df = add_fdr_extra(sub_df, family_cols=["scale", "estimand"],
                                   p_col=_pc, prefix=_px, primary=fdr_primary)
        sub_df.to_csv(out_dir / "subgroup_cate.csv", index=False)

    # === Table C: 2x2 CELLS (gene x context) + DiD + RERI ====================
    cell_rows: list[dict[str, Any]] = []
    interactions: dict[str, Any] = {}
    if at_risk is not None and not cfg.report_did:
        LOGGER.info("[%s] 2x2 cells / DiD / RERI SKIPPED (report_did=False): genotype is a "
                    "covariate here and subgroups are reported one axis at a time, so the "
                    "interaction tests would only add multiplicity.", cfg.key)
    if at_risk is not None and cfg.report_did:
        for ctx, cmask in ctx_axes:
            cvec = cmask.astype(float)
            # the four cells, each fully reported (4 rows x 4 cells)
            for gname, gm in (("g1", at_risk == 1), ("g0", at_risk == 0)):
                for cname, cm in ((f"{ctx}+", cvec == 1), (f"{ctx}-", cvec == 0)):
                    for r in cell_report(boot, dfs, gm & cm, label=f"{gname}_{cname}",
                                         marginal_reps=marginal_reps, horizon=horizon,
                                         point=point, marginal_point=marginal_point):
                        r["track"] = cfg.key
                        r["context"] = ctx
                        # All four cells of an axis are distinct patient groups, so all
                        # four are counted. They are not independent (they partition the
                        # cohort), which is precisely why BY -- valid under arbitrary
                        # dependence -- is the primary q here. Keeping m at 4 per axis
                        # rather than 3 is the conservative direction.
                        r["fdr_member"] = True
                        cell_rows.append(r)
            # DiD + RERI on the survival-probability scale (CATT scale of the claim)
            sp = "survival.probability"
            key = f"{ctx}"
            entry: dict[str, Any] = {}
            for scale in cfg.targets:
                entry[f"did[{scale}]"] = did_contrast(
                    boot[scale], at_risk, cvec,
                    tau_point=point.get(scale) if isinstance(point, dict) else None)
            if sp in boot:
                _t = df["time"].to_numpy(float); _e = df["event"].to_numpy(float)
                def _cell_base(gm: np.ndarray, cm: np.ndarray) -> float:
                    m = gm & cm & (A == 0)   # untreated (A=0) baseline risk WITHIN the cell
                    return km_risk(_t[m], _e[m], horizon) if m.sum() > 0 else float("nan")
                risk0_cells = {
                    "g1c1": _cell_base(at_risk == 1, cvec == 1),
                    "g1c0": _cell_base(at_risk == 1, cvec == 0),
                    "g0c1": _cell_base(at_risk == 0, cvec == 1),
                    "g0c0": _cell_base(at_risk == 0, cvec == 0),
                }
                entry["reri[surv]"] = reri_boot(boot[sp], at_risk, cvec, risk0_cells)
            interactions[key] = entry
    if cell_rows:
        cell_df = add_fdr(pd.DataFrame(cell_rows), family_cols=["scale", "estimand"])
        # The delta-vs-marginal family is corrected SEPARATELY and with BY, never BH:
        # the four deltas of a 2x2 partition sum to exactly zero, which is structural
        # NEGATIVE dependence and violates the positive-dependence assumption BH needs.
        cell_df = add_fdr_extra(cell_df, family_cols=["scale", "estimand"],
                                p_col="delta_p", prefix="delta_")
        cell_df.to_csv(out_dir / "cells_2x2.csv", index=False)

    # DiD q-values. The FAMILY is the set of context AXES at one scale -- that is the
    # family the interaction claim is actually selected from, because we look at every
    # axis and report the ones that separate. RERI is deliberately excluded: it emits
    # no p (its cell baselines are not resampled), so it cannot enter an FDR family.
    for _scale in cfg.targets:
        k = f"did[{_scale}]"
        entries = [(ax, e[k]) for ax, e in interactions.items()
                   if k in e and isinstance(e[k], dict) and not e[k].get("suppressed")]
        if not entries:
            continue
        pv = np.array([e.get("p", e.get("p_norm", np.nan)) for _, e in entries], dtype=float)
        q_by, q_bh = benjamini_yekutieli(pv), benjamini_hochberg(pv)
        _pri, _sec = resolve_fdr_primary(fdr_primary)
        _qs = {"by": q_by, "bh": q_bh}
        for i, (_ax, e) in enumerate(entries):
            e["q_by"] = None if not np.isfinite(q_by[i]) else float(q_by[i])
            e["q_bh"] = None if not np.isfinite(q_bh[i]) else float(q_bh[i])
            # Same explicit primary as the subgroup table. This family used to be read by
            # did_2x2.py, which declared significance on q_bh regardless of what the
            # manifest said the primary was.
            e["q_primary"] = e[f"q_{_pri}"]
            e["q_primary_method"] = _pri
            e["q_sensitivity"] = e[f"q_{_sec}"]
            e["q_sensitivity_method"] = _sec
            e["significant"] = (e[f"q_{_pri}"] is not None
                                and float(e[f"q_{_pri}"]) < FDR_ALPHA)
            e["family"] = f"did|{_scale}"
            e["family_m"] = int(np.isfinite(pv).sum())
    (out_dir / "interactions.json").write_text(json.dumps(interactions, indent=2))
    headline_df = overall_df
    dids = interactions
    (out_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "track": cfg.key, "legacy_key": cfg.legacy_key, "label": cfg.label, "horizon": cfg.horizon,
                "substrate": list(cfg.substrate), "inhibitors": list(cfg.inhibitors),
                "endpoint": "DEPTH-v2 exposure-window + 14d buffer",
                "estimands": ["ATE", "ATT", "CATE", "CATT"],
                "scales": list(cfg.targets),
                "reports": {
                    "positivity": "positivity.json",
                    "A_overall": "headline_estimands.csv",
                    "B_subgroups": "subgroup_cate.csv",
                    "C_cells_2x2": "cells_2x2.csv",
                    "interactions": "interactions.json",
                },
                "e_value": "multi-method (risk_ratio/hazard_ratio/odds_ratio); per-cell best conservative, all reported",
                "provenance": _provenance(
                    cfg, n_boot=n_boot, seed=seed, resample_scheme=(_scheme or ""),
                    cohort_path=cohort_path,
                    followup_diag=df.attrs.get("followup_diag") if hasattr(df, "attrs") else None,
                    information_set=information_set,
                    fdr_primary=fdr_primary,
                    restrict_diag=(df.attrs.get("restrict")
                                   if hasattr(df, "attrs") else None),
                    endpoint_variant=(df.attrs.get("endpoint_variant")
                                      if hasattr(df, "attrs") else None),
                    prediction_mode=prediction_mode,
                    p_primary=p_primary,
                ),
                "targets": list(cfg.targets), "n_boot": n_boot,
                # The scheme ACTUALLY used, not the track's default. A --resample-scheme
                # override was reaching the bootstrap but not this line, so three runs that
                # differed only in their scheme all wrote "iid" here -- and a reader holding
                # the three output directories could not tell which was which, which is
                # exactly what the diagnostic comparison depends on.
                "resample_scheme": resample_scheme or cfg.resample_scheme,
                # The axis configuration AS ACTUALLY USED (post-CLI-override). Without
                # it a reader cannot tell how many axes were examined, which is the
                # denominator of every multiplicity claim the paper makes.
                "x_cols": list(x_cols), "w_cols": list(w_cols), "z_cols": list(z_cols),
                "at_risk_col": cfg.at_risk_col,
                "ade_family": cfg.ade_family,
                "proxy_waiver": cfg.proxy_waiver,
                "gene_levels": [list(gl) for gl in cfg.gene_levels],
                "nc_population_level": cfg.nc_population_level or None,
                "context_cols_declared": list(cfg.context_cols),
                # The X/W/Z ACTUALLY fitted, not the registry defaults: --extra-x-cols and
                # --x-cols both land here, and a sensitivity run has to be distinguishable
                # from the pre-specified one by reading its own manifest.
                "x_cols": list(cfg.x_cols), "w_cols": list(cfg.w_cols),
                "z_cols": list(cfg.z_cols),
                "context_axes_resolved": [lbl for lbl, _ in ctx_axes],
                "context_axes_skipped": ctx_skipped,
                "gene_levels_skipped": gene_level_skipped,
                "inference": {
                    "interval": "ordinary percentile bootstrap (ci_lo/ci_hi); BCa reported "
                                "alongside as bca_lo/bca_hi",
                    # resolve_p_primary(None) reports the FROZEN default and ignores
                    # --p-primary, so a run overridden to p_norm described itself as
                    # p_perc. The override is what produced every p in the file.
                    "p_primary": (f"p (= {resolve_p_primary(p_primary)[0]}), rule "
                                  f"{P_PRIMARY_RULE_VERSION}. The percentile p is the EXACT "
                                  f"dual of the reported interval, floored at 2/(B+1) = "
                                  f"{2.0/(n_boot+1):.5f}; p_norm is reported beside it, "
                                  "unfloored, as the comparison."),
                    "p_for_fdr": (f"p (= {resolve_p_primary(p_primary)[0]}); "
                                  f"percentile floor 2/(B+1) = {2.0/(n_boot+1):.5f} at this B. "
                                  "Per-family resolution (whether that floor can clear the "
                                  "primary threshold at all) is on the result rows as "
                                  "p_can_fire_alone / p_ties_needed_at_floor / "
                                  "p_n_boot_for_rank1."),
                    "q": fdr_rule_note(fdr_primary),
                    "fdr_primary": resolve_fdr_primary(fdr_primary)[0],
                    "fdr_sensitivity": resolve_fdr_primary(fdr_primary)[1],
                    "fdr_alpha": float(FDR_ALPHA),
                    "fdr_rule_version": FDR_RULE_VERSION,
                    "fdr_families": {
                        # NAMES THE p q WAS ACTUALLY COMPUTED FROM. This said "p = p_norm"
                        # unconditionally while q_primary came from the frozen P_PRIMARY
                        # (p_perc), so the run record contradicted the run.
                        "main_effect": ("one (scale, estimand) sheet of subgroup axes; "
                                        f"p = {resolve_p_primary(p_primary)[0]}; "
                                        "q columns q_by/q_bh/q_primary"),
                        "effect_modification": "the same sheet, from delta_p; q columns "
                                               "delta_q_by/delta_q_bh/delta_q_primary",
                        "did": "one (scale) sheet of 2x2 DiD axes in interactions.json",
                        "note": "complements and algebraic restatements carry "
                                "fdr_member=False and do not enter m",
                    },
                },
                "n": int(len(df)), "n_treated": int(df["A"].sum()), "n_events": int(df["event"].sum()),
                "notes": cfg.notes,
            },
            indent=2,
        )
    )
    LOGGER.info("[%s] wrote results to %s", cfg.key, out_dir)
    return {"headline": headline_df, "did": dids}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, type=Path, help="site cohort extract (CSV, v2 endpoint)")
    ap.add_argument("--track", required=True, choices=sorted(TRACKS), help="track key")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--allow-degenerate-survprob", action="store_true",
                    help="proceed when NO subject has follow-up beyond the horizon. Only for reproducing an older run; the estimand is ~0 by construction.")
    ap.add_argument("--n-boot", type=int, default=None,
                    help="bootstrap replicates; default = the track's own n_boot "
                         f"(clop_ppi_mace {DEFAULT_N_BOOT}, others 100)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel bootstrap workers (-1=all cores)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resample-scheme", default=None,
                    choices=["iid", "treatment", "event", "dirichlet", "subsample"],
                    help="bootstrap resampling design. Default: the track's own setting. "
                         "'dirichlet' reweights the intact cohort instead of duplicating "
                         "rows; 'subsample' draws 0.632n without replacement and is a "
                         "DIAGNOSTIC -- read its centre, not its width.")
    ap.add_argument("--censoring-clip-min", type=float, default=0.01,
                    help="floor on S_C(t|.), i.e. cap the IPCW weight at 1/this. Engine default "
                         "0.01 = 100x; censored_baseline.py already uses 0.05 = 20x.")
    ap.add_argument("--censoring-features", default=None,
                    help="comma-separated X/W/Z column names the conditional censoring model may "
                         "use. Default: all of them.")
    ap.add_argument("--censoring-estimator", default="cox",
                    choices=["cox", "kaplan-meier", "nelson-aalen"],
                    help="primary censoring nuisance. 'cox' is the conditional model on "
                         "[X,W,Z,A] and is the default. The marginal estimators use no "
                         "covariates, so a bootstrap replicate cannot memorise its "
                         "duplicated rows through the censoring stage.")
    # `choices` rather than a free string: a typo used to reach run_track and only surface
    # inside load_cohort, i.e. after the engine check and after the CSV was read. Argparse
    # rejects it in the first millisecond and prints the valid names.
    ap.add_argument("--prediction-mode", default=None, choices=sorted(PREDICTION_MODES),
                    help=f"which nuisance each patient's tau is built from (default "
                         f"{DEFAULT_PREDICTION_MODE!r}, rule {PREDICTION_RULE_VERSION}). "
                         f"{PRIMARY_PREDICTION_MODE!r} serves the stage-1 strict "
                         "out-of-fold bridge the forest was calibrated on and REQUIRES "
                         "--resample-scheme dirichlet; 'production' averages K refit "
                         "nuisances, which leaves two thirds of each patient's bridge "
                         "in-sample. See docs/prediction_mode.md.")
    ap.add_argument("--extra-x-cols", default=None,
                    help="APPEND these columns to the registry X (comma-separated) instead "
                         "of replacing it. For the declared sensitivity analyses, e.g. "
                         "--extra-x-cols mg_test_pre_365_n. Recorded in the manifest.")
    ap.add_argument("--followup", default="as_treated", choices=["as_treated", "itt"],
                    help="'itt' follows every patient to LEAST(horizon, death, observation "
                         "end) regardless of when the drug stopped. A DIFFERENT endpoint; "
                         "report it beside the primary, never pooled with it.")
    ap.add_argument("--drop-ade-components", default="",
                    help="comma-separated endpoint components to remove, e.g. 'syncope' for "
                         "the arrhythmia-only QT composite. Requires --followup itt.")
    ap.add_argument("--restrict", default=None,
                    help="pandas-eval expression restricting the analysed cohort, e.g. "
                         "\"mg_test_post90_any == 1\" for the restrict-to-tested "
                         "sensitivity. Recorded in the manifest with the row counts.")
    ap.add_argument("--p-primary", default=None, choices=sorted(P_PRIMARY_CHOICES),
                    help=f"which two-sided p the corrections are applied to (default "
                         f"{P_PRIMARY!r}, rule {P_PRIMARY_RULE_VERSION}). 'p_perc' is the "
                         "EXACT dual of the reported percentile interval but has a hard "
                         "floor of 2/(B+1); 'p_norm' has no floor but extrapolates a normal "
                         "tail. Both are reported either way. See docs/multiplicity_rule.md.")
    ap.add_argument("--fdr-primary", default=None, choices=sorted(FDR_METHODS),
                    help=f"which multiplicity correction is PRIMARY (default {FDR_PRIMARY!r}, "
                         f"frozen {FDR_RULE_VERSION}). Both are always computed; this only "
                         "sets which one q_primary/significant come from and what the "
                         "manifest declares. See docs/multiplicity_rule.md.")
    ap.add_argument("--information-set", default=None, choices=sorted(INFORMATION_SETS),
                    help="baseline-window preset the cohort was EXTRACTED under "
                         "(protocol.INFORMATION_SETS): pre_index (primary) | "
                         "pre_index_sameday | legacy_pm10 (default). Verified against "
                         "cohort_spec.json beside the cohort and recorded in the manifest; "
                         "it does not re-window anything at fit time.")
    ap.add_argument("--manifest", type=Path, default=None, help="extraction_manifest.json")
    ap.add_argument("--list-tracks", action="store_true")
    # --- Optional per-run config OVERRIDES ---------------------------------
    # A site can retune covariates/horizon from the command line WITHOUT editing the
    # TRACKS registry (so `git pull` never conflicts and the run_manifest records exactly
    # what was used). Any flag left unset keeps the track's committed default. Column flags
    # take a comma-separated list; only columns present in the extract are usable.
    ap.add_argument("--horizon", type=int, default=None, help="OVERRIDE evaluation horizon (days)")
    ap.add_argument("--perp-tier", choices=("strong", "moderate", "weak"), default=None,
                    help="DOSE-RESPONSE ARM. Keep the control arm whole and restrict the TREATED "
                         "arm to perpetrators of one FDA potency tier. Each tier is a legitimate "
                         "ATE ('the effect of adding a <tier> CYP2C19 inhibitor'); it is their "
                         "ORDERING that tests the mechanism. This is deliberately not a context "
                         "axis: a tier is a property of the treatment, so no control has one and "
                         "there would be nothing to contrast against inside the stratum.")
    ap.add_argument("--x-cols", default=None, help="OVERRIDE X covariates (comma-separated)")
    ap.add_argument("--allow-narrowed-covariates", action="store_true",
                    help="acknowledge that --x-cols/--w-cols/--z-cols DROP registry columns; "
                         "the run is then a sensitivity analysis, not the pre-specified one")
    ap.add_argument("--w-cols", default=None, help="OVERRIDE W / NCO proxy columns (comma-separated)")
    ap.add_argument("--z-cols", default=None, help="OVERRIDE Z / NCE proxy columns (comma-separated)")
    ap.add_argument("--at-risk-col", default=None, help="OVERRIDE at-risk genotype column")
    ap.add_argument("--context-cols", default=None, help="OVERRIDE DiD context columns (comma-separated)")
    ap.add_argument("--baselines", default="",
                    help="comma-separated external baselines to run alongside NC-CSF on the "
                         "same aligned cohort: rgrf,aipw,tmle,ps_cox (or 'all'). "
                         "Written to <out-dir>/baselines.csv.")
    ap.add_argument("--horizon-sweep", default="",
                    help="comma-separated horizons (days) for a sensitivity sweep, e.g. "
                         "90,180,365. Each runs the FULL track into <out-dir>/h<days>/. "
                         "Mutually exclusive with --horizon.")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.list_tracks:
        for k, c in sorted(TRACKS.items()):
            print(f"{k:16s} h={c.horizon:<4d} {c.label}")
        return 0

    cfg = TRACKS[args.track]
    _split = lambda s: tuple(c.strip() for c in s.split(",") if c.strip())
    overrides: dict[str, Any] = {}
    if args.horizon is not None: overrides["horizon"] = args.horizon
    if args.x_cols is not None: overrides["x_cols"] = _split(args.x_cols)
    if args.w_cols is not None: overrides["w_cols"] = _split(args.w_cols)
    if args.z_cols is not None: overrides["z_cols"] = _split(args.z_cols)
    if args.at_risk_col is not None: overrides["at_risk_col"] = args.at_risk_col
    if args.context_cols is not None: overrides["context_cols"] = _split(args.context_cols)
    # ADDITIVE covariates, for a declared sensitivity analysis that must not rewrite the
    # frozen panel. --x-cols is a full REPLACEMENT of 20+ columns and getting it wrong is how
    # the VUMC ssri run lost six labs; appending is the safe shape for "X plus pre-index
    # magnesium testing intensity".
    if args.extra_x_cols is not None:
        extra = [c for c in _split(args.extra_x_cols) if c not in cfg.x_cols]
        if extra:
            overrides["x_cols"] = tuple(overrides.get("x_cols", cfg.x_cols)) + tuple(extra)
            LOGGER.warning(
                "[%s] X EXTENDED by %d column(s): %s. This is a SENSITIVITY analysis -- the "
                "registry panel is the pre-specified one and the two must not be pooled.",
                args.track, len(extra), ", ".join(extra))
    # A narrowing override is what silently desynchronised the VUMC ssri run from the
    # registry: --x-cols dropped the six baseline-lab columns, and the divergence was
    # caught only by a note in the generated design doc. X/W/Z are pre-specified, and a
    # site that drops columns is no longer running the pooled analysis, so make it loud.
    dropped = {k: sorted(set(getattr(cfg, k)) - set(v))
               for k, v in overrides.items()
               if k in ("x_cols", "w_cols", "z_cols") and set(getattr(cfg, k)) - set(v)}
    if dropped and not args.allow_narrowed_covariates:
        ap.error(
            "covariate override DROPS registry columns: "
            + "; ".join(f"{k} -{len(v)}: {', '.join(v)}" for k, v in dropped.items())
            + ".\nIf a column is unusable at this site, impute it in the cohort SQL "
              "(see docs/TRACKS.md) rather than dropping it. To run anyway as a "
              "declared sensitivity analysis, pass --allow-narrowed-covariates."
        )
    if dropped:
        LOGGER.warning("[%s] NARROWED COVARIATES (acknowledged): %s -- this run is a "
                       "sensitivity analysis and must not be pooled with the registry runs.",
                       args.track, dropped)

    if overrides:
        cfg = replace(cfg, **overrides)
        LOGGER.info("[%s] CONFIG OVERRIDES applied from CLI: %s", args.track,
                    {k: (v if not isinstance(v, tuple) else list(v)) for k, v in overrides.items()})

    from baselines import BASELINE_METHODS
    baselines = (list(BASELINE_METHODS) if args.baselines.strip().lower() == "all"
                 else [b.strip() for b in args.baselines.split(",") if b.strip()])

    # --n-boot unset -> the track's own committed default, so an untouched track keeps
    # reproducing its published numbers while clop runs at 250.
    n_boot = int(args.n_boot) if args.n_boot is not None else int(cfg.n_boot)

    sweep = [int(h.strip()) for h in args.horizon_sweep.split(",") if h.strip()]
    if sweep and args.horizon is not None:
        ap.error("--horizon-sweep and --horizon are mutually exclusive; the sweep sets the horizon.")
    if not sweep:
        run_track(args.cohort, cfg, args.out_dir, n_boot=n_boot, seed=args.seed,
                  allow_degenerate_survprob=args.allow_degenerate_survprob,
                  censoring_estimator=args.censoring_estimator,
                  resample_scheme=args.resample_scheme,
                  censoring_clip_min=args.censoring_clip_min,
                  censoring_features=args.censoring_features,
                  manifest=args.manifest, n_jobs=args.n_jobs, baselines=baselines,
                  perp_tier=args.perp_tier, information_set=args.information_set,
                  fdr_primary=args.fdr_primary, restrict=args.restrict,
                  followup=args.followup,
                  drop_ade_components=tuple(
                      c.strip() for c in args.drop_ade_components.split(',')
                      if c.strip()),
                  prediction_mode=args.prediction_mode, p_primary=args.p_primary)
        return 0

    # Sensitivity sweep. Each horizon is a SEPARATE full run into its own directory rather
    # than a re-read of one fit: the horizon enters the NC-CSF objective itself (RMST
    # integrates over [0,h]; S(h) is evaluated at h), so it cannot be varied after fitting.
    LOGGER.info("[%s] horizon sweep over %s", cfg.key, sweep)
    for h in sweep:
        sub = args.out_dir / f"h{h}"
        LOGGER.info("[%s] === horizon %d -> %s ===", cfg.key, h, sub)
        run_track(args.cohort, replace(cfg, horizon=h), sub, n_boot=n_boot,
                  allow_degenerate_survprob=args.allow_degenerate_survprob,
                  censoring_estimator=args.censoring_estimator,
                  resample_scheme=args.resample_scheme,
                  censoring_clip_min=args.censoring_clip_min,
                  censoring_features=args.censoring_features,
                  seed=args.seed, manifest=args.manifest, n_jobs=args.n_jobs,
                  baselines=baselines, perp_tier=args.perp_tier,
                  information_set=args.information_set,
                  fdr_primary=args.fdr_primary, restrict=args.restrict,
                  followup=args.followup,
                  drop_ade_components=tuple(
                      c.strip() for c in args.drop_ade_components.split(',')
                      if c.strip()),
                  prediction_mode=args.prediction_mode, p_primary=args.p_primary)
    _sweep_summary(args.out_dir, sweep, cfg.key)
    return 0


def _sweep_summary(out_dir: Path, horizons: list[int], track: str) -> None:
    """Collect each horizon's headline ATE rows into one comparison table."""
    frames = []
    for h in horizons:
        f = out_dir / f"h{h}" / "headline_estimands.csv"
        if not f.exists():
            LOGGER.warning("[%s] sweep: h=%d produced no headline table", track, h)
            continue
        d = pd.read_csv(f)
        d.insert(0, "horizon", h)
        frames.append(d)
    if not frames:
        return
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(out_dir / "horizon_sweep.csv", index=False)
    LOGGER.info("[%s] wrote horizon sweep summary -> %s", track, out_dir / "horizon_sweep.csv")


if __name__ == "__main__":
    raise SystemExit(main())
