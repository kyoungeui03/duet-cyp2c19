#!/usr/bin/env python3
"""DEPTH v2 shared endpoint helper: exposure-window horizon + ADE event (death CENSORED).

This is the single source of truth for the v2 ``event`` / ``time`` definition that
every track SQL (the 11 new bespoke tracks and the 6 retrofitted headline tracks)
must use, so the per-patient exposure-window horizon and the endpoint are computed
identically everywhere.

ESTIMAND (decided, professor 2026-06): per-patient EXPOSURE WINDOW + ADE event with
ALL-CAUSE DEATH as a CENSORING event (NOT a composite). Death does not count as the
outcome; it ends follow-up.
  * window_end = LEAST(index + h_cap,  co_active_end + washout(inhibitor),  death)
        co_active_end = last day BOTH drugs are active
                      = LEAST(substrate coverage end, inhibitor coverage end) for A=1
                      = substrate coverage end                                for A=0
        washout       = 5 x elimination half-life of the (matched) perpetrator
                        (VUMC convention; ~94-97% eliminated); default for A=0.
        death caps the window, so a death ends follow-up (censors) at the death date.
  * event = 1 if ADE onset falls in (index, window_end + buffer]  AND  ADE <= death
            (a post-death ADE is NOT an event; a death with no prior ADE is censored).
  * time  = (ADE date, capped at index+h_cap) - index            if event=1
            (LEAST(window_end, death, obs_end) - index)          if event=0 (censored)
  * buffer (default 14 d) = post-exposure event-ascertainment buffer (informative-
            censoring / reverse-causation defense; see depth-exposure-window-
            terminology-citations memory). It is layered ON TOP of the washout.

UPSTREAM CTE CONTRACT (what each track SQL must provide before calling this):
  * a cohort CTE (default name ``cohort_seed``) with columns:
        person_id, index_date (DATE), A (0/1),
        co_active_end (DATE), wash (INT64 washout days)
  * an event CTE (default ``event_first``) with: person_id, event_date (DATE = first ADE)
  * a death CTE (default ``death``) with: person_id, death_date (DATE)
  The track appends its X / W / Z covariate columns via ``extra_select`` (a comma-
  prefixed SQL fragment selecting from the cohort + covariate CTEs).

Pure string builder -- no DB access; rendered into each track's SQL and unit-
smoke-tested by depth_v2_horizon_smoke (rendering only).
"""
from __future__ import annotations

# Washout = 5 x ELIMINATION HALF-LIFE (VUMC convention): after ~5 half-lives ~94-97% of the drug
# is eliminated, so its effect is considered worn off. Values = round(5 * t1/2) in days, floored
# at 1 (the window is date-grained). t1/2 noted inline for traceability.
#
# WHICH HALF-LIFE. The terminal/EFFECTIVE half-life of the moiety that governs persistence of the
# RELEVANT effect -- which is the parent for most drugs, but a long-lived active metabolite where
# one exists (fluoxetine->norfluoxetine, diazepam->nordazepam, clobazam->N-desmethylclobazam,
# primidone->phenobarbital, losartan->E-3174, irinotecan->SN-38, azathioprine/6-MP->thioguanine
# nucleotides, sulfasalazine->sulfapyridine, amitriptyline->nortriptyline), and the STEADY-STATE
# value where the drug autoinduces or accumulates on chronic dosing (carbamazepine 12-17 h once
# autoinduced, not the 25-65 h single-dose value; ticlopidine 4-5 d at steady state, not 12 h).
# Our cohorts are chronic users, so steady state is the right regime.
#
# WHAT THIS DELIBERATELY DOES NOT MODEL: enzyme induction/de-induction. For an INDUCER the effect
# outlives the drug because induced CYP protein must turn over (Inui 2013 measured CYP2C19 back to
# baseline 8 d after rifampicin stops, still elevated at 4 d), and the same is true of
# mechanism-based inhibitors. Modelling that would need a second clock keyed on enzyme turnover
# rather than drug elimination. Observational DDI studies do not do this -- they use half-life or
# fixed recency windows -- and neither do we: the convention here is 5 x t1/2, uniformly. The
# visible consequence is rifampin = 1 day (t1/2 ~3 h), which UNDERSTATES its window; that is a
# known, accepted, null-biasing limitation of the convention, not an oversight.
#
# ONE TABLE, BOTH ROLES. A drug's 5 x t1/2 does not depend on whether it is the substrate or the
# perpetrator in a given track, and several drugs are both (omeprazole, esomeprazole, voriconazole,
# phenytoin). Keeping one dict is what stops the two roles from drifting apart.
WASHOUT_DAYS: dict[str, int] = {
    # --- very long: tissue-bound or long-lived active metabolite ---
    "amiodarone": 290,          # desethylamiodarone, t1/2 ~58 d
    "hydroxychloroquine": 220,  # t1/2 ~44 d (tissue; CYP2D6 inhibition persists weeks-months)
    "chloroquine": 200,         # t1/2 ~40 d
    "terbinafine": 90,          # tissue/effective ~18 d
    "fluoxetine": 45,           # norfluoxetine (active, equipotent) ~9 d
    "azathioprine": 34,         # 6-TGN in RBC, median t1/2 6.8 d (IQR 5.9-8.4)
    "mercaptopurine": 34,       # same 6-TGN pathway; parent t1/2 ~1.9 h is irrelevant to myelotoxicity
    "ticlopidine": 25,          # t1/2 rises to 4-5 d on 250 mg bid steady state (12 h single-dose)
    "diazepam": 21,             # nordazepam (active) up to 100 h; parent up to 48 h
    "clobazam": 17,             # N-desmethylclobazam (active) 71-82 h; parent 36-42 h
    "phenobarbital": 16,        # t1/2 53-118 h, mean 79 h (adults)
    "primidone": 16,            # parent 9-12 h but converts to phenobarbital, which governs
    "itraconazole": 12,         # parent + OH-metabolite accumulation ~2.5 d
    "efavirenz": 11,            # multi-dose t1/2 40-55 h (single-dose 52-76 h)
    "mirabegron": 10, "digoxin": 9,   # t1/2 ~50 h / ~40 h
    "rifabutin": 9,             # t1/2 ~45 h
    # --- days ---
    "cinacalcet": 8, "sorafenib": 8,  # ~40 h / 25-48 h
    "amitriptyline": 8,         # nortriptyline (active) ~36 h; parent 21 h
    "erlotinib": 8,             # t1/2 36.2 h
    "posaconazole": 7, "bupropion": 7,   # ~35 h / hydroxybupropion ~33 h
    "citalopram": 7,            # t1/2 35 h
    "escitalopram": 7,          # t1/2 27-33 h
    "fluconazole": 6,           # t1/2 ~30 h
    "regorafenib": 6,           # t1/2 28 h (M-2 metabolite 25 h)
    "dronedarone": 5, "sertraline": 5,
    "phenytoin": 5,             # t1/2 ~22 h (range 7-42; nonlinear at high concentration)
    "felbamate": 5,             # t1/2 20-23 h
    "paroxetine": 4, "fluvoxamine": 4,   # ~21 h / ~18 h
    "cyclosporine": 4, "ciclosporin": 4,  # terminal t1/2 ~19 h (range 10-27)
    "carbamazepine": 4,         # AUTOINDUCED steady state 12-17 h (single dose 25-65 h)
    "irinotecan": 4,            # SN-38 (active) 10-20 h; parent 6-12 h
    "nilotinib": 4,             # t1/2 ~17 h
    "rosuvastatin": 4,          # t1/2 ~19 h
    "duloxetine": 3,            # ~12 h
    "cilostazol": 3,            # t1/2 11-13 h
    "modafinil": 3,             # t1/2 12-15 h
    "sulfasalazine": 3,         # sulfapyridine (active) 10.4 h fast / 14.8 h slow acetylators
    "tamsulosin": 3,            # 9-13 h (capsule); 14-15 h in the target population
    "quinidine": 2, "sulfamethoxazole": 2, "atazanavir": 2, "ketoconazole": 2,
    "voriconazole": 2,          # ~6 h, nonlinear
    "trimethoprim": 2,          # t1/2 ~10 h; co-formulated with sulfamethoxazole, same window
    "metronidazole": 2,         # t1/2 ~8 h
    "carvedilol": 2,            # t1/2 7-10 h
    "celecoxib": 2,             # t1/2 ~11 h
    "glyburide": 2, "glibenclamide": 2,  # t1/2 7-10 h
    "glimepiride": 2,           # t1/2 5-8 h
    "metoprolol": 2,            # 3-4 h in EMs but 7-9 h in PMs, who are the arm of interest
    "mesalamine": 2,            # t1/2 3.6-8.6 h
    "balsalazide": 2,           # t1/2 6.1 h
    # --- floor: 5 x t1/2 is under one day ---
    "clarithromycin": 1, "erythromycin": 1, "gemfibrozil": 1, "cimetidine": 1,
    "omeprazole": 1, "esomeprazole": 1, "diltiazem": 1, "verapamil": 1,
    "lansoprazole": 1,          # t1/2 ~1.5 h
    "pantoprazole": 1,          # t1/2 ~1.0 h
    "glipizide": 1,             # t1/2 2-4 h (FDA label)
    "losartan": 1,              # E-3174 (active, 10-40x potent) 6.3 h; parent 2.1 h
    "ondansetron": 1,           # t1/2 ~3 h
    "oxycodone": 1,             # t1/2 3.5-4.5 h
    "indinavir": 1,             # t1/2 1.8 h
    "olsalazine": 1,            # t1/2 ~0.9 h
    "rifampin": 1,              # t1/2 3-5 h (2-3 h on repeated dosing). See the induction note above.
}
DEFAULT_WASHOUT = 5  # fallback for a drug not in the table; see substrate_washout()


def substrate_washout(substrates, default: int = DEFAULT_WASHOUT) -> int:
    """Residual-effect buffer for the A=0 arm, from the track's own substrate(s).

    The control arm has no perpetrator, so its window closes at the substrate's last exposure
    plus however long the SUBSTRATE keeps acting. That used to be a flat DEFAULT_WASHOUT for
    every track, which is a warfarin-shaped number applied to azathioprine (6-TGN persists ~34 d)
    and to omeprazole (gone in hours) alike. Taking the max over the track's substrates is the
    conservative choice where a track lists several (the PPI and sulfonylurea tracks do).
    """
    vals = [WASHOUT_DAYS[s.lower()] for s in substrates if s.lower() in WASHOUT_DAYS]
    return max(vals) if vals else default
# New-user design (#22): required observable, exposure-free baseline before index.
# 180d (not 365d) matches the baseline-feature windows used across the track SQLs
# (labs/conditions summarized over 180d pre-index), so demanding a longer history
# adds no feature-completeness gain while it would needlessly drop the 180-364d-
# observable patients the event-limited tracks (c2/c4/n9) cannot afford to lose.
# Tunable: pass lookback_days= to build_v2_cohort_sql, or change here for a sweep.
NEW_USER_LOOKBACK_DAYS = 180
SENTINEL_DATE = "DATE '9999-12-31'"
# FOLLOW-UP RULE VERSION, hashed into the cohort spec so a rule change forces re-extraction.
#   v1  buffer added after death/obs entered the window end; events past the cap pulled to
#       the cap while event stayed 1.
#   v2  hard stops (death, observation end, administrative cap) separated from the soft stop
#       (exposure end); the ascertainment buffer applies to the soft stop only; event dates
#       used as recorded and no clamp.
FOLLOWUP_RULE_VERSION = "v2-hard-soft-stop"

# ---------------------------------------------------------------------------
# INFORMATION SET: which side of the index date each baseline window may look at.
#
# Three windows in the cohort SQL were symmetric around index, so all three could be
# set by facts that only exist BECAUSE the outcome happened:
#   (1) the exposure A itself  (inhibitor span overlapping index +- co_exposure_days)
#   (2) the concomitant-drug covariates / context axes (span active within index +- grace)
#   (3) the care-setting covariates (a visit starting within index +- grace)
# A furosemide first dispensed during the admission the hypomagnesaemia caused set
# `loop_diuretic_concurrent`; that admission set `visit_inpatient`. Both are then read as
# baseline strata. The fix is not a new estimator -- it is to stop the covariate from
# being able to see the future.
#
# Each preset fixes all three windows TOGETHER, as day offsets from index. A preset can
# therefore not express the incoherent combination (pre-index exposure, post-index
# covariates) that the old two-knob (`co_exposure_days`, `grace`) signature allowed.
#
#   exposure_start_max   inhibitor start_date <= index + this
#   exposure_end_min     inhibitor end_date   >= index + this
#   drug_start_max       covariate drug start_date <= index + this
#   drug_end_min         covariate drug end_date   >= index + this
#   visit_start_lo/hi    visit_start_date BETWEEN index + lo AND index + hi
#
# `legacy_pm10` reproduces the +-10d exposure / +-7d covariate windows every result
# reported so far was built under, and is the DEFAULT so that no existing call site
# changes meaning silently. The primary analysis selects its preset explicitly, which is
# also what records the choice in the cohort spec and the manifest.
INFORMATION_SETS: dict[str, dict[str, int]] = {
    # PRIMARY (frozen 2026-09): strictly pre-index information only. The inhibitor must
    # have been started before index and still be active on index, so a co-prescription
    # cannot post-date the event it is supposed to have caused.
    "pre_index": dict(
        exposure_start_max=-1, exposure_end_min=0,
        drug_start_max=0, drug_end_min=0,
        visit_start_lo=-7, visit_start_hi=-1,
    ),
    # SENSITIVITY 1: same-day initiation counts as exposed. Still cannot post-date the
    # event (events are ascertained strictly after index), but it does allow a
    # co-prescription written at the same visit, which is the common clinical pattern for
    # an SSRI or a PPI started alongside its interacting partner.
    "pre_index_sameday": dict(
        exposure_start_max=0, exposure_end_min=0,
        drug_start_max=0, drug_end_min=0,
        visit_start_lo=-7, visit_start_hi=-1,
    ),
    # SENSITIVITY 2: the original symmetric windows. Retained so the published estimates
    # remain reproducible and so the primary/sensitivity contrast is a real comparison.
    "legacy_pm10": dict(
        exposure_start_max=10, exposure_end_min=-10,
        drug_start_max=7, drug_end_min=-7,
        visit_start_lo=-7, visit_start_hi=7,
    ),
}
DEFAULT_INFORMATION_SET = "legacy_pm10"
# Bump when any preset's offsets change, exactly as FOLLOWUP_RULE_VERSION is bumped: the
# offsets do not appear in the emitted column list, so a cached cohort built under other
# offsets is otherwise indistinguishable from a fresh one.
INFORMATION_SET_VERSION = "v1-asymmetric-windows"

_ISET_KEYS = ("exposure_start_max", "exposure_end_min",
              "drug_start_max", "drug_end_min",
              "visit_start_lo", "visit_start_hi")


def resolve_information_set(name: str | None = None) -> tuple[str, dict[str, int]]:
    """(name, offsets) for a preset. Unknown names fail loudly rather than defaulting.

    A typo that silently fell back to the default would produce a complete set of results
    labelled with the preset that was asked for and built under the one that was not.
    """
    key = DEFAULT_INFORMATION_SET if name is None else str(name)
    if key not in INFORMATION_SETS:
        raise ValueError(
            f"unknown information set {key!r}; expected one of "
            f"{sorted(INFORMATION_SETS)}. The information set fixes the exposure and "
            "baseline-covariate windows, so it cannot fall back to a default.")
    off = INFORMATION_SETS[key]
    missing = [k for k in _ISET_KEYS if k not in off]
    if missing:
        raise ValueError(f"information set {key!r} is missing offset(s) {missing}")
    return key, dict(off)


def offset_sql(date_col: str, days: int) -> str:
    """`date_col` shifted by a SIGNED day offset, as BigQuery/Spark-safe SQL.

    DATE_ADD with a negative INTERVAL is accepted by BigQuery but not by every engine the
    BioVU (VUMC) SQL runs through, so a negative offset is emitted as DATE_SUB. A zero offset
    emits the bare column, which keeps the pre-index presets' SQL readable and lets the
    parity verifier compare the two sites' text directly.
    """
    d = int(days)
    if d == 0:
        return date_col
    if d > 0:
        return f"DATE_ADD({date_col}, INTERVAL {d} DAY)"
    return f"DATE_SUB({date_col}, INTERVAL {-d} DAY)"


# ---------------------------------------------------------------------------
# MULTIPLICITY RULE (frozen 2026-09-24, before the rerun).
#
# Both corrections are always COMPUTED; this fixes which one is reported as the primary
# (Benjamini-Yekutieli) and which as the sensitivity (Benjamini-Hochberg).
#
# BY is also the defensible choice on the statistics. BH controls FDR under positive
# regression dependence (PRDS); our families are not PRDS and some parts are structurally
# NEGATIVELY dependent -- the four delta-vs-marginal values across a 2x2 partition sum to
# exactly zero, and a subgroup and its complement are deterministic mirrors. BY is valid
# under arbitrary dependence, so it is the correction whose assumptions we can actually
# defend. BH stays beside it as the anti-conservative bound.
#
# Choosing BY AFTER the results exist is safe in the one direction that matters: BY is the
# STRICTER rule (q_BY = q_BH * c(m), c(m) = sum_{i<=m} 1/i > 1), so it can only remove
# findings, never add them. The move that would need a pre-specification to be credible is
# the opposite one.
FDR_METHODS = ("by", "bh")
FDR_PRIMARY = "by"
FDR_ALPHA = 0.05
FDR_METHOD_LABELS = {
    "by": "Benjamini-Yekutieli",
    "bh": "Benjamini-Hochberg",
}
# Bump when the primary/sensitivity assignment or alpha changes, exactly as
# FOLLOWUP_RULE_VERSION and INFORMATION_SET_VERSION are bumped. It is recorded in every
# run manifest so a result file always says which rule produced its significance calls.
FDR_RULE_VERSION = "v1-by-primary-bh-sensitivity"

# WHICH p-value the corrections are applied to, and WHICH rows are counted in m. Both are
# part of the frozen multiplicity rule and both are decisions
# rather than derivations, so they live here with the correction itself.
#
#   p_perc   the percentile bootstrap p with +1 smoothing. The EXACT dual of the reported
#            percentile interval, so a row can never have a CI and a p that disagree about
#            zero -- which did happen, in 8 of 534 committed rows. Its cost is a hard
#            resolution floor of 2/(B+1), below which it cannot go however strong the
#            effect: 0.00995 at B=200, 0.00200 at B=1000.
#   p_norm   2*(1 - Phi(|point| / se_boot)). No floor, so it can express a strong effect,
#            at the price of extrapolating a normal tail from B draws.
#
# FROZEN 2026-09-26 on p_perc, as the analysis plan specified: the reported p is the exact
# dual of the reported interval, and the coherence is structural rather than checked.
# The cost was measured before the decision, not after (6 track-sites, m excluding
# genotype, B=1000, BY, alpha=0.05): main-effect rows 93 -> 71, effect-modification rows
# 49 -> 37. Those are NOT recoverable by raising B -- the rows that fail have 1-3 of 200
# replicates on the far side of zero, a real ~1% tail mass, so p_perc plateaus near 0.010
# even at B=10,000 while BY at m=16 needs 0.000924. The three headline cross-track ATEs
# are unaffected (m=3: q = floor x c(3) = 0.0037 at B=1000).
#
# The contrary evidence is recorded too, because it is real and it is why the previous
# default was p_norm: on the clop replicate distributions normality was not rejected
# (Shapiro W 0.989 / 0.993) and the empirical upper tail was THINNER than normal (97.5%
# quantile at 1.76 / 1.73 z-units against 1.96), which for a negative tau makes p_norm
# CONSERVATIVE. p_norm is therefore still computed and reported on every row.
P_PRIMARY_CHOICES = ("p_perc", "p_norm")
P_PRIMARY = "p_perc"
P_PRIMARY_RULE_VERSION = "v2-percentile-dual"

# Whether genotype rows enter m. FROZEN 2026-09-26: they do NOT. Genotype enters through X
# and is not a reported subgroup, so each family is the 13-16 clinical subgroups of one
# cohort in one biobank.
FDR_FAMILY_INCLUDES_GENOTYPE = False


def resolve_p_primary(name: str | None = None) -> tuple[str, str]:
    """(primary, secondary) p-value keys. An unknown name raises."""
    key = P_PRIMARY if name is None else str(name).strip().lower()
    if key not in P_PRIMARY_CHOICES:
        raise ValueError(
            f"unknown primary p {key!r}; expected one of {list(P_PRIMARY_CHOICES)}. The "
            "primary p is what every q and every significance call is computed from, so it "
            "cannot fall back to a default.")
    other = next(k for k in P_PRIMARY_CHOICES if k != key)
    return key, other


def p_floor(n_boot: int) -> float:
    """The smallest p_perc attainable at this B. Below it the percentile bootstrap cannot
    resolve, however strong the effect -- so it bounds what any correction can achieve."""
    b = int(n_boot)
    return 2.0 / (b + 1) if b > 0 else float("nan")


# ---------------------------------------------------------------------------
# PREDICTION MODE: which nuisance a patient's own tau is built from.
#
# Stage 1 cross-fits the nuisances correctly -- EconML's `_crossfit` writes each fold's
# predictions ONLY into that fold's held-out indices and asserts the slices are disjoint --
# and the resulting strict-OOF bridge matrix is cached as `model._train_x_final`, which is
# also the matrix the final forest's splits were calibrated on.
#
# Stage 2 then throws it away. `effect_from_components` refits a K-fold nuisance ensemble
# and AVERAGES all K members' bridge outputs for every row. With KFold(K) every row is in
# the training slice of K-1 of those K models, so at cv=3 two thirds of each patient's own
# bridge value is in-sample: tau_hat(x_i) becomes a function of y_i, which is the one thing
# cross-fitting exists to prevent.
#
# The averaging is not a bug in the engine. `docs/USING_FINAL_MODELS.md` documents TWO
# usages -- fit-and-score-your-own-data, and fit-on-train/predict-on-test -- and averaging
# the K fold models is the CORRECT way to serve a cross-fitted nuisance to a genuinely new
# patient. It is wrong only for the first usage, which is the one this study needs: every
# tau DEPTH reports is for a cohort member, so there are no new patients here.
#
#   production   effect_from_components: K refit nuisances averaged, all trees.
#                What every result so far was produced with.
#   oof          the stage-1 strict-OOF bridge (`_train_x_final`), all trees.
#                Not an approximation of production -- it IS the matrix the forest was
#                trained on, so it also removes the train/serve skew, needs no refit
#                (saving the four stage-2 nuisance fits), and is ~8x cheaper to serve.
#   oof_oob      the same bridge, but only the trees that did not use the row
#                (`oob_predict`). Removes the second, smaller self-inclusion as well.
#                Available as a diagnostic; each prediction uses ~1/e of the trees, so it
#                is noisier unless n_estimators is raised.
#
# WHY THIS NEEDS THE DIRICHLET BOOTSTRAP. `_train_x_final` is row-aligned to the TRAINING
# rows. The point fit trains on the whole cohort, so it lines up. An i.i.d. bootstrap
# replicate trains on a resample -- duplicates, ~37% of rows absent -- while it must predict
# the FIXED cohort, so it does not line up, and 3.6% of the rows that are present have no
# out-of-fold model at all because their duplicates cover every test fold. Under
# `dirichlet` the resample index is `arange(n)`: every row is present exactly once and only
# its WEIGHT is random, so a replicate's training rows ARE the fixed cohort, in order.
#
# That matters beyond convenience. The reported interval is a PERCENTILE interval of the
# replicate distribution and the reported p is its exact dual, so the point estimate and
# every replicate have to be the same estimator. Serving the point fit out-of-fold while
# the replicates stay in-sample would put the interval and the estimate on different
# footings. Hence: `oof` is REFUSED unless the scheme is `dirichlet`.
PREDICTION_MODES: dict[str, dict[str, object]] = {
    "production": dict(bridge="refit_average", forest="all_trees",
                       requires_training_rows=False, requires_scheme=None),
    "oof": dict(bridge="stage1_oof", forest="all_trees",
                requires_training_rows=True, requires_scheme="dirichlet"),
    "oof_oob": dict(bridge="stage1_oof", forest="oob_trees",
                    requires_training_rows=True, requires_scheme="dirichlet"),
}
DEFAULT_PREDICTION_MODE = "production"
PRIMARY_PREDICTION_MODE = "oof"
# Bump when a mode's semantics change. Recorded in every manifest, like the other rules.
PREDICTION_RULE_VERSION = "v1-stage1-oof-serving"


def resolve_prediction_mode(name: str | None = None) -> tuple[str, dict]:
    """(mode, spec). An unknown name raises rather than falling back.

    A typo that silently became `production` would label a run out-of-fold and compute it
    in-sample, which is exactly the confusion this mode exists to remove.
    """
    key = DEFAULT_PREDICTION_MODE if name is None else str(name).strip().lower()
    if key not in PREDICTION_MODES:
        raise ValueError(
            f"unknown prediction mode {key!r}; expected one of {sorted(PREDICTION_MODES)}. "
            "The mode decides which nuisance every reported tau is built from, so it "
            "cannot fall back to a default.")
    return key, dict(PREDICTION_MODES[key])


def assert_prediction_mode_scheme(mode: str | None, resample_scheme: str | None) -> None:
    """Refuse a mode/scheme pair whose point fit and replicates would differ in kind."""
    key, spec = resolve_prediction_mode(mode)
    need = spec.get("requires_scheme")
    if need is None:
        return
    got = (resample_scheme or "").strip().lower()
    if got != need:
        raise ValueError(
            f"prediction mode {key!r} requires --resample-scheme {need!r}, got {got!r}. "
            f"{key!r} serves each patient the stage-1 out-of-fold bridge from "
            "`_train_x_final`, which is row-aligned to the TRAINING rows. Only the "
            f"{need} (Bayesian) bootstrap keeps a replicate's training rows equal to the "
            "fixed cohort -- an i.i.d. replicate duplicates rows and drops ~37% of them, so "
            "the matrix does not line up and 3.6% of the rows that remain have no "
            "out-of-fold model at all. Since the reported interval is a percentile interval "
            "of the replicate distribution and the reported p is its exact dual, the point "
            "fit and every replicate must be the same estimator.")


def prediction_mode_note(mode: str | None = None) -> str:
    """One line for manifests and printed reports."""
    key, spec = resolve_prediction_mode(mode)
    return (f"tau served as {key!r} (bridge={spec['bridge']}, forest={spec['forest']}); "
            f"rule {PREDICTION_RULE_VERSION}. 'production' averages K refit nuisances so "
            "two thirds of each patient's bridge is in-sample; 'oof' serves the stage-1 "
            "strict out-of-fold bridge the forest was calibrated on.")


def resolve_fdr_primary(name: str | None = None) -> tuple[str, str]:
    """(primary, sensitivity) method keys. Unknown names fail loudly.

    A typo silently falling back to the default would label a run with one correction and
    compute its significance with the other -- the exact confusion this freeze removes.
    """
    key = FDR_PRIMARY if name is None else str(name).strip().lower()
    if key not in FDR_METHODS:
        raise ValueError(
            f"unknown FDR method {key!r}; expected one of {list(FDR_METHODS)}. The primary "
            "correction decides every reported significance call, so it cannot fall back "
            "to a default.")
    other = next(m for m in FDR_METHODS if m != key)
    return key, other


def fdr_rule_note(primary: str | None = None, *, alpha: float | None = None) -> str:
    """One-line description of the frozen rule, for manifests and printed reports."""
    pri, sec = resolve_fdr_primary(primary)
    a = FDR_ALPHA if alpha is None else float(alpha)
    return (f"q_{pri} ({FDR_METHOD_LABELS[pri]}) is PRIMARY at q < {a:g}; "
            f"q_{sec} ({FDR_METHOD_LABELS[sec]}) is reported beside it as the sensitivity "
            f"analysis. Both are always computed. Rule {FDR_RULE_VERSION}, frozen before "
            f"the rerun; see docs/multiplicity_rule.md.")


def truncate_to_horizon(df, horizon: float, *, min_followup: float = 0.5) -> tuple:
    """Censor every subject at the reporting horizon. Returns (df, diagnostics).

    The extraction follows subjects to the administrative cap (``h_cap``), which is longer
    than the horizon the effect is reported at, so the frame arrives carrying follow-up and
    events past ``h``. Two things have to happen together, and clipping ``time`` alone --
    which is what happened before -- does only the first:

        time   ->  min(time, h)
        event  ->  0  wherever the event fell after h

    Clipping time by itself moves a day-120 event to day 90 and leaves ``event = 1``. That
    invents an event inside the horizon AND piles a spike of them at exactly ``t = h``, which
    the Cox nuisances then read as a burst of hazard at the last observed time. The estimand
    is survival at ``h``, so an event after ``h`` is a non-event for this analysis and the
    subject is censored at ``h``.

    ``max_time_in <= horizon`` in the diagnostics is the tell that some upstream step already
    clipped the frame. That is not harmless: it means events beyond ``h`` were folded in under
    the old rule and cannot be recovered here. Callers should refuse or warn loudly.
    """
    import numpy as _np
    import pandas as _pd

    out = df.copy()
    h = float(horizon)
    t_in = _pd.to_numeric(out["time"], errors="coerce")
    e_in = _pd.to_numeric(out["event"], errors="coerce")

    beyond = t_in.notna() & (t_in > h)
    n_beyond_event = int((beyond & (e_in == 1)).sum())

    event = e_in.fillna(0.0).clip(0.0, 1.0)
    event = event.mask(t_in.isna(), 0.0)      # no follow-up cannot be an observed event
    event = event.mask(beyond, 0.0)           # after the horizon it is a non-event here
    time = t_in.fillna(h).clip(upper=h)

    nonpos = time <= 0
    n_nonpos = int(nonpos.sum())
    time = time.clip(lower=min(min_followup, h))

    out["event"] = event.astype("float64")
    out["time"] = time.astype("float64")
    diag = {
        "horizon": h,
        "n_rows": int(len(out)),
        "max_time_in": None if t_in.dropna().empty else float(t_in.max()),
        "max_time_out": float(time.max()),
        "n_beyond_horizon": int(beyond.sum()),
        "n_beyond_horizon_events": n_beyond_event,
        "n_events_in": int((e_in == 1).sum()),
        "n_events_out": int((out["event"] == 1).sum()),
        "n_nonpositive_time": n_nonpos,
        # True means the frame reached us already cut at the horizon, so events past h were
        # folded in upstream and this function cannot undo it.
        "already_clipped": bool(t_in.dropna().empty or float(t_in.max()) <= h),
    }
    return out, diag


def assert_followup_within_hard_stop(df) -> dict:
    """Aggregate-only audit that no subject is credited past death / observation end.

    RUN THIS ON THE RAW LOADED FRAME, before ``truncate_to_horizon``. That function floors
    zero follow-up at ``min_followup``, which would then read as a violation on a subject
    whose hard stop is the index day itself.

    ``hard_stop_day`` is emitted by ``v2_assembled_sql``. Every row must satisfy
    ``time <= hard_stop_day``; a violation means the ascertainment buffer escaped past a hard
    stop, which is exactly the defect the hard/soft split was written to remove. Returns a
    summary rather than raising so a caller can log it, and reports ``available=False`` on an
    older extraction that predates the column.
    """
    import pandas as _pd

    if "hard_stop_day" not in df.columns:
        return {"available": False}
    t = _pd.to_numeric(df["time"], errors="coerce")
    hs = _pd.to_numeric(df["hard_stop_day"], errors="coerce")
    ok = t.notna() & hs.notna()
    viol = ok & (t > hs + 1e-9)
    return {
        "available": True,
        "n_checked": int(ok.sum()),
        "n_violations": int(viol.sum()),
        "worst_excess_days": 0.0 if not bool(viol.any()) else float((t - hs)[viol].max()),
    }


def washout_case(ingredient_col: str = "o.ingredient", default: int = DEFAULT_WASHOUT) -> str:
    """A SQL CASE mapping inhibitor ingredient -> washout days (for the cohort CTE)."""
    whens = " ".join(f"WHEN '{k}' THEN {v}" for k, v in WASHOUT_DAYS.items())
    return f"CASE {ingredient_col} {whens} ELSE {default} END"


def v2_assembled_sql(
    *,
    h_cap: int,
    buffer: int = 14,
    cohort_cte: str = "cohort_seed",
    event_cte: str = "event_first",
    death_cte: str = "death",
    index_col: str = "index_date",
    a_col: str = "A",
    co_active_end_col: str = "co_active_end",
    wash_col: str = "wash",
    event_date_col: str = "event_date",
    death_date_col: str = "death_date",
    obs_end_col: str | None = None,
    extra_select: str = "",
    symmetric_buffer: bool = True,
) -> str:
    """Emit the two CTEs (``win`` + ``assembled``) computing the v2 composite
    exposure-window event/time. Returns SQL ending WITHOUT a trailing comma so it
    can be the last CTE before the final SELECT, or chained.

    ``extra_select`` is a comma-prefixed fragment of additional columns (the
    track's X/W/Z covariates), selected from ``win`` (which carries ``c.*``).
    """
    cap = f"DATE_ADD(c.{index_col}, INTERVAL {h_cap} DAY)"
    # DEATH CENSORS (per professor decision): death is NOT part of the endpoint.
    # It ends the follow-up window and an ADE counts only if it occurs on/before death.
    #
    # HARD STOPS vs SOFT STOP. The two kinds of window end are not interchangeable and the
    # previous revision treated them as if they were, which produced two defects.
    #
    #   soft stop  = co_active_end + washout. Where EXPOSURE ends. A diagnosis is often
    #                recorded days after it happened, so the ascertainment buffer belongs
    #                here: an ADE up to soft_stop + buffer is still this window's event, and
    #                follow-up has to reach the same place or the buffered tail holds
    #                event-havers only (see SYMMETRIC ASCERTAINMENT BUFFER below).
    #
    #   hard stops = death, observation end, administrative cap. Where INFORMATION ends.
    #                Nothing can be recorded after them, so nothing may be credited after
    #                them either. The buffer must NOT be added to a hard stop.
    #
    # DEFECT 1 (fixed here). `censored_end = LEAST(window_end + buffer, obs_end)` added the
    # buffer AFTER death had already entered `window_end` via LEAST. A subject who died on
    # day 40 was censored at day 54 -- 14 days of guaranteed event-free time credited after
    # death, since a post-death diagnosis is voided a few lines below. That inflates the
    # at-risk denominator and, worse, feeds the Cox CENSORING model a censoring date 14 days
    # late, which is what the 1/S_c weights are built from. It is also not neutral between
    # arms whenever mortality differs.
    #
    # DEFECT 2 (fixed here). `time = LEAST(composite_date, index + h_cap)` pulled an event
    # that happened after the cap back TO the cap while leaving event = 1, so events in
    # (h_cap, h_cap + buffer] were recorded as occurring exactly at h_cap. Here the event
    # condition is stated against `followup_end` instead, and `followup_end <= hard_stop
    # <= index + h_cap` by construction, so an out-of-window event can no longer be an
    # event at all and there is nothing left to clamp. Event dates are used as recorded.
    death_d = f"COALESCE(de.{death_date_col}, {SENTINEL_DATE})"
    soft_stop = f"DATE_ADD(c.{co_active_end_col}, INTERVAL c.{wash_col} DAY)"
    hard_parts = [cap, death_d]
    if obs_end_col:
        hard_parts.append(f"COALESCE(c.{obs_end_col}, {SENTINEL_DATE})")
    hard_stop = f"LEAST({', '.join(hard_parts)})"
    ade = f"COALESCE(ev.{event_date_col}, {SENTINEL_DATE})"
    composite = f"IF({ade} <= {death_d}, {ade}, {SENTINEL_DATE})"
    # SYMMETRIC ASCERTAINMENT BUFFER.
    # The buffer exists because a diagnosis is often recorded days after it happens, so an
    # ADE counts up to `soft_stop + buffer`. Follow-up must end at the same place. When it
    # ended at `soft_stop` instead, the interval (soft_stop, soft_stop + buffer] held
    # event-havers only -- everyone without an event had already left the risk set -- and
    # its estimated hazard was driven toward 1.
    #
    # That is not neutral between arms. `soft_stop` for a co-exposed subject is the
    # inhibitor's span plus its washout, and for short-washout inhibitors (omeprazole and
    # esomeprazole: t1/2 ~0.5-1 h, so 5 x t1/2 rounds to 1 day) the treated window closes far
    # earlier than the control window, which runs to the substrate span plus the substrate's
    # own washout. The inflated tail then lands at a different follow-up time in each arm, and
    # the arm with the earlier close takes the larger distortion.
    #
    # `symmetric_buffer=False` reproduces the unbuffered follow-up for a sensitivity run.
    # Either way the buffer is capped by `hard_stop`, which is the whole point of the split.
    buffered_soft = (f"DATE_ADD({soft_stop}, INTERVAL {buffer} DAY)"
                     if symmetric_buffer else soft_stop)
    followup_end = f"LEAST({buffered_soft}, {hard_stop})"
    # In `assembled`, refer to the `win` aliases (followup_end, composite_date). One
    # condition governs both `event` and `time`, so they cannot disagree.
    in_window = f"composite_date > {index_col} AND composite_date <= followup_end"
    return f"""
win AS (
  SELECT
    c.*,
    {hard_stop} AS hard_stop,
    {followup_end} AS followup_end,
    -- FOLLOW-UP AUDIT COLUMN. Days from index to the hard stop (death / observation end /
    -- administrative cap). A smoke check can then assert max(time) <= max(hard_stop_day)
    -- and time <= hard_stop_day row-wise using aggregates only, with nothing
    -- individual-level leaving the enclave. Computed here rather than in `assembled` so it
    -- is a bare column name there: the parity verifier splits that line on commas.
    GREATEST(DATE_DIFF({hard_stop}, c.{index_col}, DAY), 0) AS hard_stop_day,
    {composite} AS composite_date
  FROM {cohort_cte} c
  LEFT JOIN {event_cte} ev ON ev.person_id = c.person_id
  LEFT JOIN {death_cte} de ON de.person_id = c.person_id
),
assembled AS (
  SELECT
    person_id,
    {index_col} AS index_date,
    {a_col} AS A,
    IF({in_window}, 1, 0) AS event,
    -- Event times are the RECORDED dates. `in_window` already bounds them by
    -- `followup_end`, which is itself bounded by `hard_stop`, so no clamp is possible
    -- or needed. Non-events end at `followup_end`, which never passes death or
    -- observation end. GREATEST(..., 0) only guards a same-day hard stop.
    -- `time` and `hard_stop_day` stay on ONE line with the covariate list. The handoff
    -- parity verifier anchors on "AS time, " and reads to end of line to recover the
    -- emitted-column list, so breaking this line silently blinds that check.
    -- `hard_stop_day` is the follow-up audit column: it lets a smoke check confirm, with
    -- aggregates only, that no subject is credited past death or observation end.
    GREATEST(DATE_DIFF(IF({in_window}, composite_date, followup_end), {index_col}, DAY), 0) AS time, hard_stop_day{extra_select}
  FROM win
)"""
