#!/usr/bin/env python3
"""DEPTH v2 — config-driven registry + cohort-SQL builder for ALL 17 DDGI tracks.

Single source of truth for the v2 spec. Each candidate is a BESPOKE config (its
own substrate / inhibitor list + potency / gene / ADE concepts / X / W / washout)
so the per-drug rigor is preserved; only the SQL *builder* is shared (DRY) so the
Design-Y anchor, the exposure-window horizon, and the ADE event (death-censored)
endpoint are computed identically everywhere (via pipeline/protocol.py).

Harmonised design (from the main-5 review): ALL tracks are SUBSTRATE-anchored
(index = MIN substrate start) with A = binary inhibitor co-exposure in the +-7 d
concurrent window (immortal-time-safe; replaces track3's matched-offset). Per-
patient horizon = exposure window (co-exposure + washout, +-h_cap) with a 14-day
event-ascertainment buffer. Death is a CENSORING event (per professor 2026-06):
ADE-only endpoint, death caps the window (window_end <= death) and ends follow-up;
it is NOT folded into the event. Reliability = pre-hoc power + post-hoc FDR (no gates).

Covariate sets here are a CURATED v1 per candidate (the highest-leverage
confounders / NCO proxies). The FULL bespoke 14-26-covariate sets with citations
live in pipeline/depth_candidate_specs.md and are enriched incrementally; this file
is the buildable backbone. X intentionally INCLUDES the PGx phenotype (the causal-
forest effect modifier) -- it is merged downstream by the runner's merge_pgx().

This module is import-only (pure SQL string builder); the runner dispatches new
keys here. Render-smoke-tested by the __main__ block.
"""
from __future__ import annotations

import os
import re
import sys
from protocol import (
    NEW_USER_LOOKBACK_DAYS,
    offset_sql,
    resolve_information_set,
    substrate_washout,
    v2_assembled_sql,
    washout_case,
)
CYP2C19_INH = ("omeprazole", "esomeprazole", "fluvoxamine", "fluconazole", "voriconazole")
CYP2C19_PPI = ("omeprazole", "esomeprazole")

# CYP2C19 inhibitors, VERBATIM from FDA's "Examples of Drugs that Interact with CYP Enzymes
# and Transporter Systems", Table 1, content current as of 2026-05-29. Read off the live table
# rather than a secondary source, and the secondary sources were wrong in three places that
# mattered: fluoxetine is STRONG (not moderate), felbamate is MODERATE (not weak), and
# omeprazole is WEAK (not moderate) -- the downgrade Malave et al. (Clin Pharmacol Ther 2025)
# recommended has already landed in the FDA table. Neither cimetidine nor modafinil is listed
# as a CYP2C19 inhibitor at all; cimetidine is weak on 3A/1A2/2D6 and modafinil is a weak 3A
# INDUCER, so both were simply wrong here and are now nowhere near A.
#
# A = EVERY LISTED INHIBITOR, ANY TIER. Restricting A to strong+moderate would drop omeprazole,
# which supplies most of the treated arm on the SSRI and diazepam tracks, and the cutoff would
# be ours rather than anyone's. "Drugs FDA lists as CYP2C19 inhibitors" is a bright line owned
# by the regulator. Potency is not thrown away: it becomes the dose-response test in §PERP_TIER
# below, which is a far sharper check on the mechanism than any single average effect -- if the
# effect really runs through CYP2C19, the strong tier has to move the endpoint more than the
# weak tier does.
#
# LIMITATION to state in the paper: the FDA table says outright that it is not exhaustive, so a
# CYP2C19 inhibitor absent from it is scored as no exposure.
CYP2C19_POTENCY: dict[str, str] = {
    # strong: AUC of a sensitive index substrate >=5x
    "fluconazole": "strong", "fluoxetine": "strong", "fluvoxamine": "strong",
    "ticlopidine": "strong",
    # moderate: >=2x and <5x
    "cenobamate": "moderate", "felbamate": "moderate", "voriconazole": "moderate",
    # weak: >=1.25x and <2x
    "omeprazole": "weak", "pirtobrutinib": "weak",
    # esomeprazole is NOT here. It is absent from all 263 rows of the FDA table -- only
    # omeprazole and rabeprazole appear among the PPIs, and rabeprazole only as a substrate.
    # Adding it back on the pharmacological argument that it is omeprazole's S-enantiomer would
    # put OUR judgement inside a rule whose whole defence is that the regulator owns the line,
    # so it stays out and the cost is stated instead: an esomeprazole co-prescription scores as
    # A=0 on the SSRI and diazepam tracks, i.e. a genuinely exposed patient sits in the control
    # arm. That is non-differential and biases toward the null, so it dilutes rather than
    # fabricates -- but it dilutes, and esomeprazole is widely prescribed.
}
CYP2C19_MASTER = tuple(CYP2C19_POTENCY)

# ---------------------------------------------------------------------------
# Covariate primitives. A covariate is (name, type, spec):
#   ("ckd",   "cond", r"chronic kidney|renal failure|ckd")           -> 0/1 flag
#   ("hemoglobin_baseline", "lab", r"hemoglobin")                    -> latest pre-index value
#   ("creatinine_baseline_log", "lab", r"creatinine", {"log": True}) -> log1p(value)
#   ("antiplatelet_concurrent", "drug", ("aspirin","clopidogrel"))   -> 0/1 active near index
#   ("age","demo",None), ("sex","demo",None)                         -> from person_demo
# ---------------------------------------------------------------------------
def C(name, typ, spec, log=False, w=None):
    """One covariate/descriptive column spec.

    `w` is the inclusive day-offset window relative to index, used only by the `labcount`
    primitive: (-365, -1) is the year before index, (1, 90) the 90 days after, and None on
    either side means unbounded on that side.
    """
    out = {"n": name, "t": typ, "s": spec, "log": log}
    if w is not None:
        out["w"] = tuple(w)
    return out


# ---------------------------------------------------------------------------
# Lab units and plausible ranges.
#
# `measurement.value_as_number` in All of Us is NOT unit-harmonised, and the damage is
# not subtle: the v9 clopidogrel extract came back with a haemoglobin median of 123,
# because most rows are g/L (~130) and the rest g/dL (~13) stacked in one column, with a
# 10,000,000 in the tail for good measure. Fed to a Cox nuisance that produced NaN on
# 46 bootstrap replicates, which is how the bootstrap ended up sampling a different
# estimator than the point fit (bias_frac 1.38).
#
# Per analyte: (canonical_lo, canonical_hi, [(alt_lo, alt_hi, multiplier), ...]).
# A value inside the canonical range is kept. Otherwise the first alternate-unit window
# it falls in converts it. Anything left is NULL -- genuinely unusable, and NULL is
# honest where a fabricated 1.0 was not. Canonical-first ordering, and deliberately
# non-overlapping alternate windows, keep the conversion unambiguous.
# ---------------------------------------------------------------------------
LAB_UNITS: dict[str, tuple[float, float, list[tuple[float, float, float]]]] = {
    "hemoglobin":  (3.0, 25.0,   [(30.0, 250.0, 0.1)]),          # g/L -> g/dL
    "haemoglobin": (3.0, 25.0,   [(30.0, 250.0, 0.1)]),
    "creatinine":  (0.1, 25.0,   [(30.0, 2000.0, 1 / 88.4)]),    # umol/L -> mg/dL
    "platelet":    (5.0, 1500.0, [(5000.0, 1_500_000.0, 0.001)]),  # /uL -> 10^9/L
    "ldl":         (10.0, 500.0, [(0.3, 9.9, 38.67)]),           # mmol/L -> mg/dL
    "albumin":     (0.5, 7.0,    [(8.0, 70.0, 0.1)]),            # g/L -> g/dL
    "magnesium":   (0.5, 6.0,    [(0.2, 0.49, 2.43)]),           # mmol/L -> mg/dL
    "potassium":   (1.5, 9.0,    []),                             # mmol/L == mEq/L
    "calcium":     (4.0, 16.0,   [(1.0, 3.9, 4.0)]),             # mmol/L -> mg/dL
    "sodium":      (100.0, 180.0, []),
    "glucose":     (20.0, 1500.0, [(1.0, 19.9, 18.0)]),          # mmol/L -> mg/dL
    "egfr":        (1.0, 200.0,  []),
    "glomerular":  (1.0, 200.0,  []),
    "alanine":     (1.0, 3000.0, []),
    "aspartate":   (1.0, 3000.0, []),
    "alt":         (1.0, 3000.0, []),
    "ast":         (1.0, 3000.0, []),
    "body mass":   (10.0, 90.0,  []),
    "bmi":         (10.0, 90.0,  []),
}


def _lab_rule(col_name: str):
    low = col_name.lower()
    for token, rule in LAB_UNITS.items():
        if token.replace(" ", "_") in low or token in low:
            return rule
    return None


def _lab_value_sql(col_name: str, raw: str = "m.value_as_number") -> str:
    """SQL mapping a raw measurement to the canonical unit, or NULL if unusable."""
    rule = _lab_rule(col_name)
    if rule is None:
        return raw
    lo, hi, alts = rule
    whens = [f"WHEN {raw} BETWEEN {lo} AND {hi} THEN {raw}"]
    whens += [f"WHEN {raw} BETWEEN {a} AND {b} THEN {raw} * {m}" for a, b, m in alts]
    return "CASE " + " ".join(whens) + " ELSE NULL END"


# Recurring confounder bundles (templated from the validated tracks).
_DEMO = [C("age", "demo", None), C("sex", "demo", None), C("race_white", "demo", None)]
_UTIL = [C("visit_inpatient", "visit", r"inpatient|hospital admission"),
         C("visit_emergency", "visit", r"emergency"),
         C("prior_visit_count_log", "util", None, log=True)]
_RENAL_HEP = [C("ckd", "cond", r"chronic kidney|renal failure|ckd|nephropathy"),
              C("liver_disease", "cond", r"cirrhosis|hepatic failure|liver disease|hepatitis")]

# ---------------------------------------------------------------------------
# NEGATIVE-CONTROL OUTCOME pool.
#
# W has to be informative about the unmeasured confounder U, unaffected by treatment,
# and off the causal path to the endpoint. Chronic-care and screening contacts are the
# workhorse here: whether someone has had a cataract coded, a colonoscopy done or a
# dental cleaning billed tracks how engaged they are with the health system and how
# frail they are -- which IS the confounder we cannot measure -- while having no
# pharmacological route to a GI bleed, a QT interval or an AKI.
#
# All of these are PRE-INDEX by construction (the cond/proc CTEs filter on
# `< index_date`), which settles W1 and the R4 naming rule at the same time. The
# earlier VUMC spec named several of them `incident_*`, meaning during follow-up; that
# is a defensible NCO too, but it is not what this builder produces, so the names here
# say `prior_` / `_prior` and mean it.
#
# Pick per track: the pool member must not lie in that track's ade_family. Colonoscopy
# is deliberately NOT used on the GI-bleed tracks -- it is how an upper-GI bleed gets
# investigated, so it sits on the ascertainment path there rather than off it.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# UNIVERSAL PROXY CANDIDATE PANEL.
#
# Choosing W and Z per track by hand does not scale and does not survive review: the
# clopidogrel round picked three engagement proxies on a mechanistic argument and the
# data then showed all three carried |corr(W, Y)| under 0.015, while two of the three Z
# failed outright -- one with no association to treatment at all, the other predicting
# the OUTCOME at 0.135. The fix is to extract a fixed panel on EVERY track and apply one
# selection rule, so the choice is evidence-based and identical everywhere.
#
# The panel is emitted as `ctx`: present in every extract, modelled in none of them until
# selection picks it. Costs a few columns and one join per track.
#
# SELECTION RULE (pipeline/select_proxies.py) -- what makes this defensible is WHICH
# statistic does the choosing:
#   Z is RANKED by |corr(Z, A | X)|, which never touches the outcome. This is instrument
#     strength, and selecting on it is standard practice.
#   W is RANKED by |corr(W, comorbidity_index)|, a burden score built from X alone. Also
#     outcome-free. W2 is a relevance assumption and this is the closest observable to it
#     that does not look at Y.
#   BOTH are REJECTED by a pre-stated threshold on the exclusion restriction --
#     |corr(., Y | X, A)| > 0.05 -- and by the endpoint-family rule.
# Ranking never sees Y; only rejection does, against a threshold fixed in advance. That
# ordering is what separates this from choosing proxies by their answer.
# ---------------------------------------------------------------------------
# W candidates: pre-index by construction (the cond/proc CTEs filter on < index_date), so
# W1 holds by temporality rather than assumption. Chosen to span TWO latents, because the
# clopidogrel screen showed they are not the same thing: elective/preventive contact
# (engagement) and non-cardiac chronic burden (frailty). Only the second correlated with
# anything in that cohort.
_W_PANEL = [
    C("prior_cataract_dx", "cond", r"cataract"),
    C("prior_osteoarthritis_dx", "cond", r"osteoarthritis|degenerative joint disease"),
    C("prior_hearing_loss_dx", "cond", r"hearing loss|deafness|presbycusis"),
    C("prior_glaucoma_dx", "cond", r"glaucoma"),
    C("prior_hypothyroid_dx", "cond", r"hypothyroid"),
    C("prior_dermatitis_dx", "cond", r"dermatitis|eczema|psoriasis"),
    C("prior_back_pain_dx", "cond", r"back pain|dorsalgia|lumbago|spondylosis"),
    C("prior_benign_prostatic_dx", "cond", r"benign prostatic|prostatic hyperplasia"),
    C("dental_visit_prior", "proc", r"dental|oral prophylaxis|tooth"),
    C("screening_colonoscopy_prior", "proc", r"colonoscopy"),
    C("screening_mammography_prior", "proc", r"mammograph"),
    C("influenza_vaccine_prior", "drugrx", r"influenza.*vaccin|vaccin.*influenza"),
]

# Z candidates: things that move WHICH drug a clinician reaches for without moving the
# patient's biology. The survey-derived ones (language, insurance, education) are what the
# VUMC spec wanted all along -- All of Us does carry them, in the observation table via
# the Basics and Health Care Access surveys, which none of our SQL had touched. They may
# come back sparse; the screen reports prevalence, so a dead column is visible at once.
_Z_PANEL = [
    C("language_english", "obs", (r"language", r"english")),
    C("insurance_private", "obs", (r"insurance|health care coverage|coverage",
                                   r"employer|union|private|purchased")),
    C("insurance_medicaid", "obs", (r"insurance|health care coverage|coverage", r"medicaid")),
    C("education_college", "obs", (r"education|highest grade", r"college|bachelor|advanced degree")),
    C("index_fill_ge90d", "supply", 90),
    C("obs_years_before_index_log", "obsdur", None, log=True),
    C("survey_answered", "obs", (r"insurance|health care coverage|coverage|language|"
                                r"education|highest grade", r".")),
    C("index_month", "calendar", "month"),
    C("admit_dow_weekend", "calendar", "dow_weekend"),
]

_NCO_CATARACT = C("prior_cataract_dx", "cond", r"cataract")
_NCO_OA = C("prior_osteoarthritis_dx", "cond", r"osteoarthritis|degenerative joint disease")
_NCO_DENTAL = C("dental_visit_prior", "proc", r"dental|oral prophylaxis|scaling.*tooth|tooth")

# Calendar/encounter negative-control EXPOSURES. These move WHICH drug a clinician
# reaches for (formulary cycles, weekday staffing, the setting of the index encounter)
# without moving the patient's biology, so they satisfy Z2 by construction. They are
# also the only Z set both sites can produce: the VUMC spec's insurance / prescriber
# specialty / mail-order / distance-to-clinic columns have no All of Us source (the
# CDR carries no payer, provider-specialty or geography table we can reach).
COMMON_Z = ("index_year_centered", "index_quarter", "visit_emergency")

# The first three COMMON_Z members are computed straight from index_date by the builder.
# `visit_emergency` is not -- it is a diagnosis flag -- so it has to be emitted explicitly,
# and it must NOT sit in x as well (a column cannot be a confounder and a negative-control
# exposure at once; proxy_rules R1). Declaring it as ctx emits the column without making it
# a model covariate.
_Z_EMITTED = [C("visit_emergency", "visit", r"emergency")]

# Emitted as ctx for the same reason -- not modelled, but available as a CONTEXT AXIS. It
# earns the line: on every track that has carried it so far (clop, diazepam, ssri) the
# inpatient stratum was the most harm-leaning one in the table, which is what you would
# expect if acute illness is when a pharmacokinetic interaction actually gets expressed.
# It has to be a `visit` type: declared as a `cond` matching "inpatient" against condition
# concept names it matched nothing and came back 100% zero, because that is a visit type
# and not a diagnosis.
_CTX_INPATIENT = C("visit_inpatient", "visit", r"inpatient|hospital admission")


# ===========================================================================
# 17-candidate registry. is_existing=True tracks already have validated bespoke
# SQL in nccsf_engine.py and are RETROFITTED in place (helper applied);
# their config here is the documentation-of-record. is_existing=False (the 11 new)
# are BUILT by build_v2_cohort_sql below.
# ===========================================================================
CANDIDATES: dict[str, dict] = {

    # h_cap 90. Must stay equal to the screen's h_cap for ssri_c19i_qt or the feasibility number
    # stops describing the track it screens. 180 was tried and reverted: the treated median
    # window is 38 d, so the cap was truncating controls, not co-exposure. See screen_candidates.
    "n6": dict(is_existing=False, substrate=["citalopram", "escitalopram"], inhibitors=list(CYP2C19_INH),
               gene="cyp2c19", at_risk="cyp2c19_lof", ade_family="qt", h_cap=90,
               ade_regex=r"qt prolong|prolonged qt|long qt|torsade|ventricular (tachycard|fibrill|arrhythmi)|cardiac arrest|syncope",
               # COMPONENTS of the composite, so the export can say which diagnosis actually
               # produced each event. If most of a "QT" endpoint turns out to be syncope --
               # which has a hundred causes -- the endpoint is not a QT endpoint, and that is
               # the first thing a cardiology reviewer will ask. `ade_component_errors`
               # enforces that these cover the composite exactly, no more and no less.
               ade_components={
                   "qt_prolongation": r"qt prolong|prolonged qt|long qt",
                   "torsades": r"torsade",
                   "ventricular_arrhythmia": r"ventricular (tachycard|fibrill|arrhythmi)",
                   "cardiac_arrest": r"cardiac arrest",
                   "syncope": r"syncope",
               },
               x=_DEMO + _RENAL_HEP + [
                   C("cardiac_comorbidity", "cond", r"heart failure|myocardial infarct|cardiomyopathy"),
                   C("electrolyte_disturbance", "cond", r"hypokalem|hypomagnesem"),
                   C("qt_drug_concurrent", "drug", ("haloperidol", "ondansetron", "methadone", "amiodarone")),
                   C("diuretic_concurrent", "drug", ("furosemide", "hydrochlorothiazide")),
                   # Baseline electrolytes are CONFOUNDERS of a QT endpoint, not proxies:
                   # hypokalaemia, hypocalcaemia and hypomagnesaemia all lengthen
                   # repolarisation directly. They sat in W until the endpoint-family rule
                   # caught them, and they belong here.
                   C("potassium_baseline", "lab", r"potassium"),
                   C("calcium_baseline", "lab", r"calcium"),
                   C("magnesium_baseline", "lab", r"magnesium"),
               ] + _UTIL,
               w=[_NCO_CATARACT, _NCO_OA, _NCO_DENTAL]),

    # -----------------------------------------------------------------------
    # POSITIVE CONTROL, rebuilt after profiling the v9 AoU extract.
    #
    # The first build put four baseline labs in W. All four were unusable: 17-36% of each
    # was the COALESCE(lab, 1.0) placeholder, haemoglobin was g/L and g/dL stacked in one
    # column with a 1e7 in the tail, and creatinine had 3,354 rows beyond 8 robust SD --
    # which is what made the Cox nuisance return NaN on 46 bootstrap replicates. Worse
    # than the pathology: every one of them had |corr(W, Y)| under 0.012, so even
    # repaired they carried almost no information about the confounder, and a W that
    # knows nothing about U makes the proximal correction vacuous.
    #
    # W is therefore chronic-care and screening CONTACTS, not chemistry. Whether someone
    # has a cataract coded, osteoarthritis coded, or a dental visit billed tracks how
    # engaged and how frail they are -- the unmeasured confounder -- while having no
    # mechanism reaching a myocardial infarction. No units, no missing-value fill, no
    # tails. Three of them, matching Z, because the completeness condition wants
    # dim(Z) >= dim(W) and three informative proxies beat four uninformative ones.
    #
    # Z is the harder problem and this is the honest best available. Profiling showed
    # only ONE of the four original Z did any work: index_year_centered moved treatment
    # (corr 0.114 given X), while index_quarter did nothing (0.010) and
    # admit_dow_weekend was actively harmful -- it failed to move treatment (0.006) while
    # predicting the OUTCOME (0.091), which is a Z2 violation putting bias into the
    # bridge. Both are gone. `visit_emergency` is retained because it is now actually
    # populated (it was almost entirely zero as a mis-declared condition flag), and prior H2-blocker
    # use is added: it predicts who gets a PPI through the acid-suppression pathway with
    # no mechanism reaching MACE, GIVEN that the acid-related indications it marks --
    # gerd_dx, prior_peptic_ulcer -- are now in X. That conditioning is what makes it a
    # negative-control exposure rather than confounding by indication.
    #
    # X drops prior_mi and prior_stroke: the new-onset filter excludes anyone with a
    # prior MACE, and those two ARE MACE components, so both were 100% constant.
    # -----------------------------------------------------------------------
    "n9": dict(is_existing=False, substrate=["clopidogrel"], inhibitors=list(CYP2C19_PPI),
               gene="cyp2c19", at_risk="cyp2c19_lof", ade_family="thrombosis", h_cap=365,
               ade_regex=r"myocardial infarct|stent thrombosis|cerebral infarct|\bstroke\b|acute coronary|unstable angina|in-stent",
               # X is 15, chosen so every member is plausibly associated with BOTH the
               # treatment and the outcome -- a variable strong on only one side buys
               # little bias control and costs a dimension in a cohort whose overlap is
               # already poor (IPW-ESS 41%).
               #   nsaid_concurrent      closes the OA -> NSAID -> MACE path that would
               #                         otherwise make prior_osteoarthritis_dx a W3
               #                         violation, and NSAIDs drive PPI co-prescription.
               #   prior_visit_count_log OUT. It proxies the same latent -- healthcare
               #                         engagement and frailty -- that all three W columns
               #                         are built to carry. Conditioning on it in X blunts
               #                         W2 by construction, and proximal practice puts
               #                         U-proxies in W/Z rather than X. Utilisation is
               #                         treated as part of U, to be proxied, not adjusted.
               #   visit_inpatient       OUT of X, kept as a subgroup axis.
               x=_DEMO + [
                   C("ckd", "cond", r"chronic kidney|renal failure|ckd|nephropathy"),
                   C("cad", "cond", r"coronary artery|ischemic heart"),
                   C("diabetes", "cond", r"diabetes"),
                   C("heart_failure", "cond", r"heart failure"),
                   C("atrial_fibrillation", "cond", r"atrial fib"),
                   C("gerd_dx", "cond", r"gastro-?esophageal reflux|gerd|esophagitis"),
                   C("prior_peptic_ulcer", "cond", r"peptic ulcer|gastric ulcer|duodenal ulcer"),
                   C("aspirin_concurrent", "drug", ("aspirin",)),
                   C("nsaid_concurrent", "drug", ("ibuprofen", "naproxen", "diclofenac", "meloxicam")),
                   C("statin_concurrent", "drug", ("atorvastatin", "rosuvastatin", "simvastatin")),
                   C("liver_disease", "cond", r"cirrhosis|hepatic failure|liver disease|hepatitis"),
               ],
               w=[_NCO_CATARACT, _NCO_OA, _NCO_DENTAL],
               # Emitted but NOT modelled. visit_inpatient stays a subgroup axis; both it
               # and prior_visit_count_log are kept in the extract so the profiler can
               # settle empirically whether dropping them from X was right.
               ctx=[C("visit_emergency", "visit", r"emergency"),
                    C("prior_h2_blocker", "drug", ("famotidine", "ranitidine", "cimetidine",
                                                   "nizatidine")),
                    C("visit_inpatient", "visit", r"inpatient|hospital admission"),
                    C("prior_visit_count_log", "util", None, log=True)]),

    # =======================================================================
    # DISCOVERY TRACKS -- the diazepam retrofit + the six Tier-A candidates.
    #
    # These were specified for VUMC first, and the specs leaned on columns All of Us
    # cannot produce: insurance type, prescriber specialty, mail-order pharmacy,
    # distance to clinic. Those carried the whole Z set on five of the six, which is
    # not a detail -- with them gone the tracks fall below the two-Z minimum and the
    # proximal argument has nothing to stand on. They are replaced here by COMMON_Z
    # (calendar + index-encounter), which both sites can build.
    #
    # Dropped for the same reason, and worth knowing so nobody looks for them: dose in
    # mg/day and mg/kg (needs quantity x strength parsing off drug_exposure), days of
    # therapy at index, ECG QRS/QTc baselines (AoU carries very few ECG measurements),
    # ICU days (visit_detail is sparse), and indication inference. Where an indication
    # was load-bearing it is kept as a plain diagnosis flag instead -- `sle_dx`,
    # `rheumatoid_arthritis_dx`, `epilepsy_dx` -- which is buildable and honest.
    #
    # `ctx` lists the clinical axes the subgroup / 2x2 / DiD tables are cut on. They are
    # emitted as columns but are NOT model covariates.
    #
    # NOTE on the prior-ADE exclusion: build_v2_cohort_sql drops anyone with the ADE
    # before index, so a "history of the endpoint" axis would be constant. That is why
    # neither `fall_fracture_history` (diazepam) nor `prior_gi_bleed` (the two bleed
    # tracks) appears here despite being in the VUMC spec.
    # =======================================================================
    "c3v2": dict(is_existing=False, substrate=["diazepam"],
                 inhibitors=["omeprazole", "esomeprazole", "fluvoxamine", "fluconazole"],
                 gene="cyp2c19", at_risk="cyp2c19_lof", ade_family="sedation_falls", h_cap=90,
                 ade_regex=(r"(^|[^a-z])fall([^a-z]|$)|falls|falling|fracture|syncope|sedation|"
                            r"altered mental|delirium|somnolence|respiratory depress|stupor"),
                 # Same reasoning as the QT track. The buckets need not follow the order the
                 # alternatives appear in the composite -- the guard compares SETS -- so
                 # sedation/somnolence/stupor can be one clinical bucket without the
                 # composite regex being rewritten.
                 ade_components={
                     "falls": r"(^|[^a-z])fall([^a-z]|$)|falls|falling",
                     "fracture": r"fracture",
                     "syncope": r"syncope",
                     "sedation_somnolence": r"sedation|somnolence|stupor",
                     "altered_mental_status": r"altered mental|delirium",
                     "respiratory_depression": r"respiratory depress",
                 },
                 # X REBUILT TO THE BOTH-SIDES RULE. It was six columns -- demographics,
                 # renal/hepatic, one utilisation flag -- on a sedation/falls endpoint whose
                 # strongest confounders were sitting in ctx: reported as context axes but
                 # never adjusted for. Each entry below is plausibly associated with BOTH arms.
                 #   * the concurrent CNS depressants are additive on sedation and falls AND
                 #     mark the psychiatric/pain comorbidity that drives the perpetrator
                 #   * gerd_dx is the INDICATION for omeprazole and esomeprazole, two of the
                 #     four perpetrators -- the anchor clop also needed (SMD 0.68 there)
                 #   * depression_dx is the indication for fluvoxamine, a third perpetrator
                 #   * polypharmacy predicts both another prescription and another fall
                 x=_DEMO + _RENAL_HEP + [
                     C("visit_inpatient", "visit", r"inpatient|hospital admission"),
                     C("visit_emergency", "visit", r"emergency"),
                     C("other_benzodiazepine_concurrent", "drug",
                       ("alprazolam", "clonazepam", "lorazepam", "temazepam", "oxazepam",
                        "chlordiazepoxide")),
                     C("opioid_concurrent", "drug",
                       ("oxycodone", "hydrocodone", "morphine", "fentanyl", "tramadol", "codeine")),
                     C("z_hypnotic_concurrent", "drug", ("zolpidem", "zaleplon", "eszopiclone")),
                     C("dementia", "cond", r"dementia|alzheimer|cognitive impairment"),
                     C("gerd_dx", "cond", r"gastro-?esophageal reflux|gerd|reflux esophagitis"),
                     C("depression_dx", "cond", r"depress|dysthymi"),
                     C("prior_med_count_log", "util", None, log=True),
                 ],
                 w=[_NCO_CATARACT, _NCO_OA, _NCO_DENTAL],
                 ctx=[]),

    "ppi_c19i_hypomg": dict(
        is_existing=False,
        substrate=["omeprazole", "esomeprazole", "lansoprazole", "pantoprazole"],
        inhibitors=["fluvoxamine", "fluoxetine", "fluconazole", "voriconazole", "cimetidine",
                    "ticlopidine", "modafinil", "felbamate"],
        gene="cyp2c19", at_risk="cyp2c19_functional", ade_family="electrolyte", h_cap=135,
        ade_regex=r"hypomagnes(a?)em|magnesium deficiency",
        # A single-component endpoint still declares it, so the descriptive export has the
        # same shape for every track and the partition guard runs everywhere.
        ade_components={"hypomagnesaemia": r"hypomagnes(a?)em|magnesium deficiency"},
        # MAGNESIUM SURVEILLANCE. Hypomagnesaemia is only diagnosable in a patient whose
        # magnesium is measured, so how often it is measured is part of how often it is
        # found. These are DESCRIPTIVE ONLY -- `desc` columns are emitted and never enter
        # X, W or Z -- and they support the three analyses that are safe:
        #   (1) magnesium testing itself as the OUTCOME  (--outcome-source measurement)
        #   (2) the PRE-index counts as extra covariates (--extra-x-cols), which carry no
        #       post-index information and so respect the pre-index information set
        #   (3) a restrict-to-tested sensitivity          (--restrict "mg_test_post90_any==1")
        # The POST-index count is deliberately NOT offered as a covariate: it is caused by
        # the exposure and can be caused by the outcome, so adjusting for it conditions on a
        # mediator and a collider simultaneously.
        # Magnesium TESTING as the endpoint (Mg option 1). A null here is the cleanest
        # evidence that the hypomagnesaemia signal is not just differential surveillance;
        # a positive here says the exposed arm is looked at more, and the primary estimate
        # has to be read with that in mind.
        outcome_variants={
            # "was a magnesium test ordered at all" -- the ascertainment check.
            "mg_test": dict(source="measurement", regex=r"magnesium"),
            # "did serum magnesium come back LOW" -- the objective endpoint. 1.8 mg/dL is
            # the threshold used at BioVU; the value is unit-harmonised through
            # LAB_UNITS first, because a raw `< 1.8` would call every mmol/L result an event.
            # The prior-history screen uses the same threshold, so a patient who was already
            # low before index is excluded rather than every patient who ever had the test.
            "mg_low": dict(source="measurement", regex=r"magnesium",
                           value_lt=1.8, unit_token="magnesium"),
        },
        desc=[
            C("mg_test_pre_n", "labcount", r"magnesium", w=(None, -1)),
            C("mg_test_pre_365_n", "labcount", r"magnesium", w=(-365, -1)),
            C("mg_test_post90_n", "labcount", r"magnesium", w=(1, 90)),
        ],
        x=_DEMO + _RENAL_HEP + [
            C("diabetes", "cond", r"diabetes"),
            C("celiac_dx", "cond", r"celiac|coeliac"),
            C("diarrhea_ibd_shortbowel", "cond",
              r"crohn|ulcerative colitis|inflammatory bowel|short bowel|chronic diarrhea"),
            C("alcohol_use_disorder", "cond", r"alcohol use disorder|alcohol dependence|alcoholic"),
            C("loop_diuretic_concurrent", "drug", ("furosemide", "bumetanide", "torsemide")),
            C("thiazide_concurrent", "drug", ("hydrochlorothiazide", "chlorthalidone", "indapamide")),
            C("h2_concurrent", "drug", ("famotidine", "ranitidine", "cimetidine")),
            C("egfr_baseline", "lab", r"glomerular filtration"),
            C("magnesium_baseline", "lab", r"magnesium"),
            C("potassium_baseline", "lab", r"potassium"),
            C("calcium_baseline", "lab", r"calcium"),
            C("albumin_baseline", "lab", r"albumin"),
            C("prior_med_count_log", "util", None, log=True),
            C("prior_visit_count_log", "util", None, log=True),
        ],
        w=[_NCO_CATARACT, _NCO_OA, _NCO_DENTAL],
        ctx=_Z_EMITTED + [_CTX_INPATIENT]),

    # TERTIARY-AMINE TCAs, not amitriptyline alone. CYP2C19 runs the N-demethylation of all
    # five, and CPIC's TCA guideline groups exactly these for CYP2C19 dosing, so the pooling is
    # the guideline's, not ours. Amitriptyline alone gave 18,688 patients and 50 events -- a
    # NO-GO at power 0.19.
    #
    # THE ENDPOINT MOVED FROM CONDUCTION TO THE ANTICHOLINERGIC SYNDROME, and that SHARPENS the
    # mechanism rather than stretching it. CYP2C19 inhibition raises the tertiary amine and
    # lowers its secondary-amine metabolite. For conduction that is ambiguous -- both are
    # cardiotoxic -- and TCA conduction toxicity is mostly an overdose phenomenon, while US
    # prescribing is 10-25 mg for neuropathic pain and insomnia. For anticholinergic and
    # orthostatic burden the direction is not ambiguous at all: amitriptyline is markedly more
    # anticholinergic and more sedating than nortriptyline, which is why nortriptyline is the
    # one preferred in the elderly. The ratio shift and the endpoint point the same way.
    # (Verify the relative-potency claim against a primary source before submission.)
    "amitrip_ppi_c19": dict(
        is_existing=False,
        substrate=["amitriptyline", "clomipramine", "doxepin", "imipramine", "trimipramine"],
        inhibitors=list(CYP2C19_MASTER),
        gene="cyp2c19", at_risk="cyp2c19_lof", ade_family="anticholinergic", h_cap=135,
        ade_regex=(r"(^|[^a-z])fall([^a-z]|$)|falls|falling|fracture|syncope|"
                   r"orthostatic hypotension|delirium|altered mental|acute confusion|"
                   r"urinary retention|paralytic ileus|angle.closure glaucoma"),
        x=_DEMO + _RENAL_HEP + [
            C("structural_heart_disease", "cond", r"cardiomyopathy|valvular|congenital heart"),
            C("heart_failure", "cond", r"heart failure"),
            C("prior_arrhythmia", "cond", r"arrhythmi|atrial fib|ventricular tachycard"),
            C("dementia", "cond", r"dementia|alzheimer|cognitive impairment"),
            C("other_qt_prolonging_drug", "drug",
              ("haloperidol", "ondansetron", "methadone", "citalopram", "sotalol", "amiodarone")),
            C("anticholinergic_concurrent", "drug",
              ("diphenhydramine", "hydroxyzine", "oxybutynin", "tolterodine", "benztropine")),
            C("cyp2d6_inhibitor_concurrent", "drug",
              ("paroxetine", "fluoxetine", "bupropion", "duloxetine", "quinidine", "terbinafine")),
            C("potassium_baseline", "lab", r"potassium"),
            C("magnesium_baseline", "lab", r"magnesium"),
            C("calcium_baseline", "lab", r"calcium"),
            C("egfr_baseline", "lab", r"glomerular filtration"),
            C("alt_baseline_log", "lab", r"alanine aminotransferase", log=True),
            C("prior_med_count_log", "util", None, log=True),
            C("prior_visit_count_log", "util", None, log=True),
        ],
        w=[_NCO_CATARACT, _NCO_OA, _NCO_DENTAL],
        ctx=_Z_EMITTED),
}

# Attach the universal proxy panel to every buildable track. Anything the track already
# declares as X, W or ctx is skipped, so a track that promotes a panel member to a real
# covariate does not get it twice. These ride along as ctx -- emitted, never modelled --
# so one extraction serves both the fit and the proxy selection.
# build_v2_cohort_sql emits these three straight from index_date on every track, so a
# panel member of the same name would be selected twice and BigQuery rejects the query as
# ambiguous. They are still Z CANDIDATES -- select_proxies reads them from the panel list
# -- they just must not be emitted a second time here.
_FREE_COLS = {"index_year_centered", "index_quarter", "admit_dow_weekend"}

# ---------------------------------------------------------------------------
# COHORT DESIGN v3 -- the four CYP2C19 discovery tracks.
#
# THIS BLOCK IS AUTHORITATIVE. It overwrites `inhibitors` and `x` on the four tracks below,
# so the literals in their CANDIDATES entries above are historical and are NOT what runs.
# Expressing it once is the point: the design is now SHARED (one fixed covariate block, one
# perpetrator master list, one derivation rule), and four separately-edited nested literals
# is four chances for them to drift apart -- which is exactly how v1 ended up with `gerd_dx`
# adjusted on diazepam and not on citalopram despite an identical justification.
#
# PERPETRATORS are derived, never hand-listed:
#   P1  potency in {strong, moderate}                     -> CYP2C19_MASTER
#   P3  a track's SUBSTRATE cannot be its perpetrator      -> hypomg loses both PPIs
#   P5  a perpetrator that causes the endpoint by a NON-CYP2C19 route cannot identify the
#       CYP2C19 effect                                     -> amitrip loses fluoxetine, which
#       is a STRONG CYP2D6 inhibitor while amitriptyline is itself a CYP2D6 substrate
#       (nortriptyline -> 10-OH), so its dominant action runs through the wrong enzyme.
# P4 (a drug may not be in A and in a drug-class covariate at once) is checked by the
# assertion at the end of this block rather than being applied by hand.
#
# X IS 20 EVERYWHERE: fixed 12 + track 8. `cyp2c19_activity` is the 12th and is merged in by
# the PGx step, so the extraction list below is 11 + 8 = 19. `*_measured` indicators ride
# along with each continuous lab and are not counted -- they are mechanical, not constructs.
# ---------------------------------------------------------------------------
_C19_FIXED = _DEMO + _RENAL_HEP + [
    # NOTE: there is deliberately NO `other_c19_inhibitor_concurrent`. A now covers every
    # inhibitor FDA lists at any tier, so no listed inhibitor is left over to sit unrecorded
    # in the control arm -- the covariate that existed to catch cimetidine has nothing left to
    # catch, and cimetidine turns out not to be a CYP2C19 inhibitor at all. What remains is
    # inhibitors FDA has not listed, which no covariate can enumerate: a stated limitation.
    # Indication for fluconazole and voriconazole, which are perpetrators on all four tracks.
    # Systemic fungal infection also marks critical illness, so it sits on both arrows.
    C("fungal_infection_dx", "cond",
      r"candidias|candidemia|aspergillos|cryptococc|histoplasm|blastomycos|coccidioidomycos|"
      r"mycosis|fungal infection|fungemia"),
    # Confounds every one of the four endpoints: QT (electrolyte depletion, alcoholic
    # cardiomyopathy), falls (direct), hypomagnesaemia (renal wasting, poor intake),
    # conduction (cardiomyopathy). Was present on hypomg only.
    C("alcohol_use_disorder", "cond", r"alcohol use disorder|alcohol dependence|alcoholic"),
    # Every endpoint is a diagnosis code, so ascertainment intensity confounds all four.
    C("visit_inpatient", "visit", r"inpatient|hospital admission"),
    C("visit_emergency", "visit", r"emergency"),
    C("prior_med_count_log", "util", None, log=True),
    C("prior_visit_count_log", "util", None, log=True),
]

_C19_TRACK8 = {
    "n6": [  # citalopram/escitalopram -> QT. Labs are the endpoint's own physiology:
             # hypokalaemia, hypocalcaemia and hypomagnesaemia lengthen repolarisation.
        C("cardiac_comorbidity", "cond", r"heart failure|myocardial infarct|cardiomyopathy"),
        C("electrolyte_disturbance", "cond", r"hypokalem|hypomagnesem"),
        C("diuretic_concurrent", "drug", ("furosemide", "hydrochlorothiazide")),
        C("qt_drug_concurrent", "drug", ("haloperidol", "ondansetron", "methadone", "amiodarone")),
        C("gerd_dx", "cond", r"gastro-?esophageal reflux|gerd|esophagitis"),
        C("potassium_baseline", "lab", r"potassium"),
        C("calcium_baseline", "lab", r"calcium"),
        C("magnesium_baseline", "lab", r"magnesium"),
    ],
    "c3v2": [  # diazepam -> sedation/falls. No endpoint lab exists, so the two here are
               # disposition: diazepam is hepatically cleared and highly protein-bound, so
               # ALT drives clearance and albumin drives free fraction.
        C("other_benzodiazepine_concurrent", "drug",
          ("alprazolam", "clonazepam", "lorazepam", "temazepam", "oxazepam", "chlordiazepoxide")),
        C("opioid_concurrent", "drug",
          ("oxycodone", "hydrocodone", "morphine", "fentanyl", "tramadol", "codeine")),
        C("z_hypnotic_concurrent", "drug", ("zolpidem", "zaleplon", "eszopiclone")),
        C("dementia", "cond", r"dementia|cognitive impairment"),
        C("gerd_dx", "cond", r"gastro-?esophageal reflux|gerd|esophagitis"),
        C("depression_dx", "cond", r"depress"),
        C("alt_baseline_log", "lab", r"alanine aminotransferase|\balt\b", log=True),
        C("albumin_baseline", "lab", r"albumin"),
    ],
    "ppi_c19i_hypomg": [  # PPI -> hypomagnesaemia.
        C("diabetes", "cond", r"diabetes"),
        C("diarrhea_ibd_shortbowel", "cond",
          r"crohn|ulcerative colitis|short bowel|chronic diarrh|malabsorption|celiac|coeliac"),
        C("loop_diuretic_concurrent", "drug", ("furosemide", "bumetanide", "torsemide")),
        C("thiazide_concurrent", "drug", ("hydrochlorothiazide", "chlorthalidone", "indapamide")),
        # Dual acid suppression marks refractory acid disease (-> more prescribing) and
        # comorbidity burden (-> outcome). Both arrows, so it is a confounder on its own
        # terms; cimetidine's weak-inhibitor role is now carried separately.
        C("h2_concurrent", "drug", ("famotidine", "ranitidine", "cimetidine")),
        C("magnesium_baseline", "lab", r"magnesium"),
        C("potassium_baseline", "lab", r"potassium"),
        # Renal magnesium reabsorption. calcium_baseline is NOT here: hypocalcaemia is a
        # DOWNSTREAM consequence of hypomagnesaemia (impaired PTH release), the same reason
        # the endpoint-family rule forbids calcium as a proxy on this track.
        C("egfr_baseline", "lab", r"glomerular filtration"),
    ],
    "amitrip_ppi_c19": [  # tertiary-amine TCAs -> anticholinergic / CNS / orthostatic.
        C("anticholinergic_concurrent", "drug",
          ("diphenhydramine", "hydroxyzine", "oxybutynin", "tolterodine", "benztropine")),
        C("opioid_concurrent", "drug",
          ("oxycodone", "hydrocodone", "morphine", "fentanyl", "tramadol", "codeine")),
        C("benzodiazepine_concurrent", "drug",
          ("alprazolam", "clonazepam", "lorazepam", "diazepam", "temazepam")),
        C("dementia", "cond", r"dementia|cognitive impairment"),
        C("depression_dx", "cond", r"depress"),
        C("gerd_dx", "cond", r"gastro-?esophageal reflux|gerd|esophagitis"),
        # THE COMPETING METABOLIC AXIS. These TCAs are CYP2D6 substrates as well, so a CYP2D6
        # inhibitor moves the same endpoint by a different enzyme. fluoxetine belongs here and
        # not in A: P5 removes it from this track's perpetrators because it is a STRONG CYP2D6
        # inhibitor, so its effect cannot be attributed to CYP2C19. Out of A is not unrecorded.
        C("cyp2d6_inhibitor_concurrent", "drug",
          ("paroxetine", "fluoxetine", "bupropion", "duloxetine", "quinidine", "terbinafine")),
        # TCA metabolites are renally cleared and impairment independently raises falls risk.
        # No lab is specific to an anticholinergic endpoint, so one general one is the honest
        # number rather than three borrowed from the cardiac version of this track.
        C("egfr_baseline", "lab", r"glomerular filtration"),
    ],
}

for _k, _extra in _C19_TRACK8.items():
    _cand = CANDIDATES[_k]
    _subs = {s.lower() for s in _cand["substrate"]}
    _perp = [d for d in CYP2C19_MASTER if d not in _subs]           # P1 + P3
    if _k == "amitrip_ppi_c19":
        _perp = [d for d in _perp if d != "fluoxetine"]             # P5, see the X block
    _cand["inhibitors"] = _perp
    _cand["x"] = _C19_FIXED + _extra
    # P4: no perpetrator may also sit inside a drug-class covariate on the same track.
    _classes = {c["n"]: {i.lower() for i in c["s"]}
                for c in _cand["x"] if c["t"] == "drug" and c["n"] != "other_c19_inhibitor_concurrent"}
    for _d in _perp:
        _hit = [n for n, members in _classes.items() if _d in members]
        assert not _hit, f"P4 violation on {_k}: perpetrator {_d!r} is also in X via {_hit}"
    assert len(_cand["x"]) == 19, f"{_k}: |x|={len(_cand['x'])}, expected 19 (fixed 11 + track 8)"
    assert len({c["n"] for c in _cand["x"]}) == 19, f"{_k}: duplicate covariate names in x"
    assert _perp, f"{_k}: every perpetrator was removed by P3/P5"
    # A covariate promoted INTO X must leave the ctx-only list, or the SQL selects the same
    # name twice and BigQuery rejects the query as ambiguous. hypomg and amitrip carried
    # visit_inpatient/visit_emergency as ctx-only precisely because they were not in X --
    # which is the hole the fixed block closes, so they have to come back out of ctx here.
    _xn = {c["n"] for c in _cand["x"]}
    _cand["ctx"] = [c for c in _cand.get("ctx", []) if c["n"] not in _xn]

for _cfg in CANDIDATES.values():
    if _cfg["is_existing"]:
        continue
    _have = {c["n"] for c in _cfg.get("x", []) + _cfg.get("w", []) + _cfg.get("ctx", [])} | _FREE_COLS
    _cfg["ctx"] = _cfg.get("ctx", []) + [c for c in _W_PANEL + _Z_PANEL if c["n"] not in _have]

NEW_KEYS = [k for k, v in CANDIDATES.items() if not v["is_existing"]]

# Map a candidate's gene -> (pgx_genes tuple to fetch, the PGx columns merge_pgx
# derives for that gene-branch, the merge_pgx branch the key must be added to).
# These mirror the existing merge_pgx key-dispatch (cyp2d6: b1/f12/..; cyp2c9:
# a3/e1/f3; cyp2c19: track1/track2; slco1b1: f4).
PGX_BY_GENE: dict[str, dict] = {
    "cyp2d6": dict(pgx_genes=("cyp2d6",), x_pgx=("cyp2d6_activity", "cyp2d6_reduced"), branch="cyp2d6"),
    "cyp2c9": dict(pgx_genes=("cyp2c9",), x_pgx=("cyp2c9_activity", "cyp2c9_reduced"), branch="cyp2c9"),
    "cyp2c19": dict(pgx_genes=("cyp2c19",), x_pgx=("cyp2c19_activity", "cyp2c19_lof"), branch="cyp2c19"),
    # CYP2C8 is declared so the three Tier-A tracks that rest on it can be BUILT, but be
    # clear about what it buys: All of Us ships no CYP2C8 star-allele call (PGX_REMOTE has
    # 2c19/2c9/2d6/3a5/slco1b1/abcg2/vkorc1/cyp4f2 and nothing else), so on AoU these
    # columns come back empty and Analysis B would filter the cohort to zero. Run those
    # tracks there with `--at-risk-col ""` as drug-drug tracks; the Tier-A spec already
    # says the gene axis is not their reported estimand. A real CYP2C8 axis needs *2/*3/*4
    # called directly off the srWGS callset, which is a Hail job, not a TSV read.
    "cyp2c8": dict(pgx_genes=("cyp2c8",), x_pgx=("cyp2c8_activity", "cyp2c8_decreased"),
                   branch="cyp2c8"),
    "slco1b1": dict(pgx_genes=("slco1b1", "abcg2", "cyp2c9"),
                    x_pgx=("slco1b1_decreased", "abcg2_decreased", "cyp2c9_activity"), branch="f4"),
}

# new keys grouped by the merge_pgx branch they must be injected into.
MERGE_BRANCH_KEYS: dict[str, list[str]] = {}
for _k in NEW_KEYS:
    _b = PGX_BY_GENE[CANDIDATES[_k]["gene"]]["branch"]
    MERGE_BRANCH_KEYS.setdefault(_b, []).append(_k)


def to_trackspec_fields(key: str) -> dict:
    """Return the TrackSpec(**fields) for a NEW track: x_cols_base = bespoke X
    covariates + the gene's PGx columns + pgx_missing; w_cols = bespoke W; z_cols
    = COMMON_Z; pgx_genes + horizon. All names match columns the v2 SQL builder
    (+ merge_pgx) produces, so feature_cols/sanitize_features find every column."""
    cfg = CANDIDATES[key]
    g = PGX_BY_GENE[cfg["gene"]]
    x = [c["n"] for c in cfg["x"]] + list(g["x_pgx"]) + ["pgx_missing"]
    w = [c["n"] for c in cfg["w"]]
    # COMMON_Z rather than the old tuple: `prior_visit_count_log` is an x_col on every
    # track that declares _UTIL, and a column cannot be a confounder and a
    # negative-control exposure at once (proxy_rules R1 rejects the overlap).
    return dict(horizon=int(cfg["h_cap"]), pgx_genes=g["pgx_genes"],
                x_cols_base=tuple(x), w_cols=tuple(w), z_cols=COMMON_Z)


def _sql_in(values) -> str:
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


def _all_ingredients(cfg) -> list[str]:
    ings = list(cfg["substrate"]) + list(cfg["inhibitors"])
    for cov in cfg.get("x", []) + cfg.get("w", []) + cfg.get("ctx", []):
        if cov["t"] == "drug" and cov["s"]:
            ings += list(cov["s"])
    return sorted(set(ings))


def _obs_cte_body(site: str, c: dict, cdr: str) -> str | None:
    """The CTE body for one survey-derived column, at one site.

    All of Us puts insurance, language and education in `observation` as answers to survey
    questions, matched by concept name. A health-system CDR has no participant survey, but it
    does carry the same facts in standard OMOP places: payer in `payer_plan_period`, language
    on `person`. Emitting those instead is what lets one builder produce both sites, so the
    collaborator changes a flag rather than rewriting a query.

    Returns None where a site genuinely has no counterpart. The caller OMITS the column
    rather than filling it with a constant: a zero-variance column still looks like a real
    covariate to select_proxies, which can then pick a proxy carrying no information at all.
    """
    if site == "aou":
        q_rx, a_rx = c["s"]
        return f"""  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'{q_rx}')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'{a_rx}')"""

    if site == "vumc":
        # Payer as of index, from the coverage span that contains it. `payer_concept_id`
        # is the standardised field; `payer_source_value` is kept in the match because
        # payer standardisation is uneven across sites and the source string is often the
        # only place the plan type survives.
        if c["n"] in ("insurance_medicaid", "insurance_private"):
            rx = ("medicaid" if c["n"] == "insurance_medicaid"
                  else "commercial|private|employer|hmo|ppo|managed care")
            return f"""  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.payer_plan_period` pp ON pp.person_id = s8.person_id
   AND s8.index_date BETWEEN pp.payer_plan_period_start_date AND pp.payer_plan_period_end_date
  LEFT JOIN `{cdr}.concept` pc ON pp.payer_concept_id = pc.concept_id
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(pc.concept_name, '')), r'{rx}')
     OR REGEXP_CONTAINS(LOWER(COALESCE(pp.payer_source_value, '')), r'{rx}')"""
        if c["n"] == "language_english":
            return f"""  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.person` pr ON pr.person_id = s8.person_id
  LEFT JOIN `{cdr}.concept` lc ON pr.language_concept_id = lc.concept_id
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(lc.concept_name, '')), r'english')
     OR REGEXP_CONTAINS(LOWER(COALESCE(pr.language_source_value, '')), r'english|eng')"""
        # education_college and survey_answered are survey artefacts with no CDR analogue.
        return None

    raise ValueError(f"unknown site {site!r}; expected 'aou' or 'vumc'")


def _cond_lab_drug_ctes(cfg, cdr, *, offsets, site="aou"):
    """Emit batched comorbidity-flag, baseline-lab, and concomitant-drug CTEs +
    the SELECT expressions (with COALESCE defaults) and the extra_select names.

    `ctx` is emitted alongside x and w. Context axes are NOT model covariates -- they
    are the clinical strata the subgroup and DiD tables are cut on -- but they still
    have to be columns in the extract, and a track whose axes are not also x_cols
    silently loses them (run_track reports "context axes resolved: 4/11" and moves on).
    """
    # Baseline-window boundaries for this information set. Resolved once here so the
    # concomitant-drug and care-setting CTEs below cannot drift apart: both windows are
    # covariate windows and a preset that moved one without the other would mean "baseline"
    # is two different dates in the same row.
    _drug_start_max = offset_sql("s4.index_date", offsets["drug_start_max"])
    _drug_end_min = offset_sql("s4.index_date", offsets["drug_end_min"])
    _vis_lo = offset_sql("s7.index_date", offsets["visit_start_lo"])
    _vis_hi = offset_sql("s7.index_date", offsets["visit_start_hi"])

    # `desc` is EMITTED but never modelled: descriptive / QA columns a reviewer asks for
    # (testing intensity, exposure composition) that must not become covariates. Keeping
    # them in their own block is what stops one from drifting into X by being edited into
    # the wrong list -- run_track builds its feature matrix from x/w/z only.
    covs = cfg.get("x", []) + cfg.get("w", []) + cfg.get("ctx", []) + cfg.get("desc", [])
    cond = [c for c in covs if c["t"] == "cond"]
    lab = [c for c in covs if c["t"] == "lab"]
    drug = [c for c in covs if c["t"] == "drug"]
    util = [c for c in covs if c["t"] == "util"]
    demo = [c for c in covs if c["t"] == "demo"]
    proc = [c for c in covs if c["t"] == "proc"]
    visit = [c for c in covs if c["t"] == "visit"]
    obs = [c for c in covs if c["t"] == "obs"]
    misc = [c for c in covs if c["t"] in ("supply", "obsdur", "calendar")]
    drugrx = [c for c in covs if c["t"] == "drugrx"]

    ctes, selects, names = [], [], []

    # demographics (from person_demo / substrate_first)
    for c in demo:
        names.append(c["n"])
        if c["n"] == "age":
            selects.append("CAST(EXTRACT(YEAR FROM s.index_date) - pd.year_of_birth AS FLOAT64) AS age")
        elif c["n"] == "sex":
            selects.append("CAST(pd.sex AS FLOAT64) AS sex")
        elif c["n"] == "race_white":
            selects.append("CAST(pd.race_white AS FLOAT64) AS race_white")

    # comorbidity flags (pre-index only). Definition-preserving speedup: resolve the
    # comorbidity regexes ONCE against the small `concept` table into per-flag
    # concept_id sets (cond_concept), then SEMI-JOIN condition_occurrence by
    # concept_id. This lets Spark/BQ prune the fact table instead of REGEXP-scanning
    # every joined row (the n-track bottleneck on Databricks). Same rows selected.
    if cond:
        cond_match = " OR ".join(
            f"REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}')" for c in cond)
        cond_flags_cols = ",\n      ".join(
            f"IF(REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}'), 1, 0) AS is_{c['n']}" for c in cond)
        ctes.append(f"""cond_concept AS (
  SELECT concept_id,
      {cond_flags_cols}
  FROM `{cdr}.concept`
  WHERE {cond_match}
)""")
        agg = ",\n      ".join(f"MAX(cc.is_{c['n']}) AS {c['n']}" for c in cond)
        ctes.append(f"""cond_flags AS (
  SELECT co.person_id,
      {agg}
  FROM substrate_first s2
  JOIN `{cdr}.condition_occurrence` co ON co.person_id = s2.person_id
   AND co.condition_start_date < s2.index_date
  JOIN cond_concept cc ON co.condition_concept_id = cc.concept_id
  GROUP BY co.person_id
)""")
        for c in cond:
            selects.append(f"CAST(COALESCE(cf.{c['n']}, 0) AS FLOAT64) AS {c['n']}")
            names.append(c["n"])

    # baseline labs (latest pre-index value per analyte). Same definition-preserving
    # rewrite: resolve analyte concept_ids once from `concept` (lab_concept), then
    # semi-join measurement by concept_id instead of REGEXP-scanning the joined rows.
    if lab:
        lab_match = " OR ".join(
            f"REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}')" for c in lab)
        analyte_when = " ".join(f"WHEN REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}') THEN '{c['n']}'" for c in lab)
        ctes.append(f"""lab_concept AS (
  SELECT concept_id, CASE {analyte_when} ELSE NULL END AS analyte
  FROM `{cdr}.concept`
  WHERE {lab_match}
),
labs_raw AS (
  SELECT m.person_id, lc.analyte AS analyte, m.measurement_date,
         CASE lc.analyte {" ".join(f"WHEN '{c['n']}' THEN {_lab_value_sql(c['n'])}" for c in lab)}
              ELSE m.value_as_number END AS val
  FROM substrate_first s3
  JOIN `{cdr}.measurement` m ON m.person_id = s3.person_id
   AND m.measurement_date < s3.index_date AND m.value_as_number IS NOT NULL
  JOIN lab_concept lc ON m.measurement_concept_id = lc.concept_id
),
labs_long AS (
  -- Unit conversion and range rejection happen BEFORE the latest-value pick, so an
  -- unusable reading cannot win the "most recent" slot and shadow a good one behind it.
  SELECT person_id, analyte, val,
         ROW_NUMBER() OVER (PARTITION BY person_id, analyte
           ORDER BY measurement_date DESC) AS rn
  FROM labs_raw WHERE val IS NOT NULL
),
labs AS (
  SELECT person_id,
      {", ".join(f"MAX(IF(analyte='{c['n']}', val, NULL)) AS {c['n']}" for c in lab)}
  FROM labs_long WHERE rn = 1 AND analyte IS NOT NULL GROUP BY person_id
)""")
        for c in lab:
            # NULL, not a fabricated default. The old COALESCE(lab, 1.0) put 17-36% of a
            # column on one impossible value -- that is not a measurement, it is a
            # was-never-measured indicator wearing a lab's name, and for haemoglobin the
            # placeholder (1.0) sat a factor of 13 below the real median. Leaving NULL
            # lets sanitize_features impute the cohort median, and the companion
            # `_measured` flag carries the missingness explicitly where it belongs --
            # as its own covariate rather than smuggled into the value.
            expr = (f"LOG(1 + GREATEST(lb.{c['n']}, 0.0))" if c["log"] else
                    f"CAST(lb.{c['n']} AS FLOAT64)")
            selects.append(f"{expr} AS {c['n']}")
            names.append(c["n"])
            selects.append(f"CAST(IF(lb.{c['n']} IS NULL, 0, 1) AS FLOAT64) AS {c['n']}_measured")
            names.append(f"{c['n']}_measured")

    # Care-setting flags, from visit_occurrence. These were previously declared as `cond`
    # covariates matching "inpatient"/"emergency" against condition_occurrence concept
    # names -- but those are VISIT TYPES, not diagnoses, so no concept ever matched:
    # `visit_inpatient` and `visit_emergency` came back almost entirely zero. One was a
    # dead X column, the other a dead Z column.
    if visit:
        vis_match = " OR ".join(
            f"REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}')" for c in visit)
        vis_cols = ",\n      ".join(
            f"IF(REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}'), 1, 0) AS is_{c['n']}" for c in visit)
        ctes.append(f"""visit_concept AS (
  SELECT concept_id,
      {vis_cols}
  FROM `{cdr}.concept`
  WHERE domain_id = 'Visit' AND ({vis_match})
)""")
        vis_agg = ",\n      ".join(f"MAX(vc.is_{c['n']}) AS {c['n']}" for c in visit)
        ctes.append(f"""visit_flags AS (
  SELECT vo.person_id,
      {vis_agg}
  FROM substrate_first s7
  JOIN `{cdr}.visit_occurrence` vo ON vo.person_id = s7.person_id
   AND vo.visit_start_date BETWEEN {_vis_lo}
                               AND {_vis_hi}
  JOIN visit_concept vc ON vo.visit_concept_id = vc.concept_id
  GROUP BY vo.person_id
)""")
        for c in visit:
            selects.append(f"CAST(COALESCE(vf.{c['n']}, 0) AS FLOAT64) AS {c['n']}")
            names.append(c["n"])

    # LAB-TEST COUNTS in an explicit day window around index. Distinct from the `lab`
    # primitive, which takes the most recent VALUE before index: this counts how OFTEN the
    # test was ordered, which is a measure of surveillance, not of physiology.
    #
    # It exists because an endpoint that can only be diagnosed by a lab is detectable only
    # in people who get the lab. If the exposed arm is sicker and gets magnesium checked
    # more often, hypomagnesaemia is found more often in it even when the true rate is
    # identical -- a looking effect, not a drug effect.
    #
    # A POST-index count is emitted for description and for a restrict-to-tested sensitivity
    # ONLY. It must never enter X: it is caused by the exposure and can be caused by the
    # outcome itself (a magnesium test gets ordered BECAUSE the patient looks
    # hypomagnesaemic), so adjusting for it conditions on a mediator and a collider at once
    # and can create bias rather than remove it. The PRE-index counts are the ones that are
    # safe to adjust for, and only those are offered to --extra-x-cols.
    labcount = [c for c in covs if c["t"] == "labcount"]
    for c in labcount:
        lo, hi = c["w"]
        conds = []
        if lo is not None:
            conds.append(f"m.measurement_date >= {offset_sql('s8.index_date', int(lo))}")
        if hi is not None:
            conds.append(f"m.measurement_date <= {offset_sql('s8.index_date', int(hi))}")
        where = ("\n   AND " + "\n   AND ".join(conds)) if conds else ""
        ctes.append(f"""labcount_{c['n']} AS (
  SELECT s8.person_id, COUNT(1) AS n_tests
  FROM substrate_first s8
  JOIN `{cdr}.measurement` m ON m.person_id = s8.person_id{where}
  JOIN `{cdr}.concept` lcc ON m.measurement_concept_id = lcc.concept_id
   AND REGEXP_CONTAINS(LOWER(lcc.concept_name), r'{c['s']}')
  GROUP BY s8.person_id
)""")
        selects.append(f"CAST(COALESCE(lct_{c['n']}.n_tests, 0) AS FLOAT64) AS {c['n']}")
        names.append(c["n"])
        selects.append(f"CAST(IF(COALESCE(lct_{c['n']}.n_tests, 0) > 0, 1, 0) AS FLOAT64) "
                       f"AS {c['n']}_any")
        names.append(f"{c['n']}_any")

    # Drug exposures identified by a NAME REGEX rather than by ingredient. The ordinary
    # `drug` primitive resolves against the track's ingredient list, which cannot express
    # "any influenza vaccine"; and All of Us records vaccines in drug_exposure, so the
    # procedure primitive returned a constant-zero column for it.
    for c in drugrx:
        ctes.append(f"""drugrx_{c['n']} AS (
  SELECT DISTINCT s9.person_id
  FROM substrate_first s9
  JOIN `{cdr}.drug_exposure` de2 ON de2.person_id = s9.person_id
   AND de2.drug_exposure_start_date < s9.index_date
  JOIN `{cdr}.concept` dc ON de2.drug_concept_id = dc.concept_id
  WHERE REGEXP_CONTAINS(LOWER(dc.concept_name), r'{c['s']}')
)""")
        selects.append(f"CAST(IF(dr_{c['n']}.person_id IS NULL, 0, 1) AS FLOAT64) AS {c['n']}")
        names.append(c["n"])

    # SURVEY answers (All of Us Basics / Health Care Access, in the observation table).
    # An answer lives in value_as_concept_id and the question in observation_concept_id, so
    # each candidate is a (question regex, answer regex) pair. Restricted to answers given
    # on or before index so they cannot be post-treatment.
    if obs:
        for c in obs:
            body = _obs_cte_body(site, c, cdr)
            if body is None:
                # No counterpart at this site. Emitting a constant would be worse than
                # omitting: a zero-variance column looks like a real covariate to
                # select_proxies and can be chosen as a proxy that carries no information.
                continue
            ctes.append(f"survey_{c['n']} AS (\n{body}\n)")
            selects.append(f"CAST(IF(sv_{c['n']}.person_id IS NULL, 0, 1) AS FLOAT64) AS {c['n']}")
            names.append(c["n"])

    # Computed proxies that need no extra join: prescribing channel (a 90-day fill is the
    # mail-order / chronic-care route), how long the person was observable before index,
    # and calendar position.
    for c in misc:
        if c["t"] == "supply":
            selects.append(f"CAST(IF(DATE_DIFF(s.index_span_end, s.index_date, DAY) >= {c['s']}, 1, 0) AS FLOAT64) AS {c['n']}")
        elif c["t"] == "obsdur":
            selects.append("LOG(1 + GREATEST(DATE_DIFF(s.index_date, op.observation_period_start_date, DAY) / 365.25, 0.0)) "
                           f"AS {c['n']}")
        elif c["s"] == "month":
            selects.append(f"CAST(EXTRACT(MONTH FROM s.index_date) AS FLOAT64) AS {c['n']}")
        elif c["s"] == "dow_weekend":
            selects.append(f"CAST(IF(EXTRACT(DAYOFWEEK FROM s.index_date) IN (1, 7), 1, 0) AS FLOAT64) AS {c['n']}")
        names.append(c["n"])

    # procedure / encounter flags, pre-index. Same shape as the comorbidity block but on
    # procedure_occurrence: this is what carries the screening-and-maintenance proxies
    # (colonoscopy, mammography, dental, eye exam) that make good negative-control
    # OUTCOMES -- they track healthcare-seeking behaviour, which is exactly the piece of
    # the unmeasured confounder we need a handle on, and they have no path to any of our
    # endpoints.
    if proc:
        proc_match = " OR ".join(
            f"REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}')" for c in proc)
        proc_flags_cols = ",\n      ".join(
            f"IF(REGEXP_CONTAINS(LOWER(concept_name), r'{c['s']}'), 1, 0) AS is_{c['n']}" for c in proc)
        ctes.append(f"""proc_concept AS (
  SELECT concept_id,
      {proc_flags_cols}
  FROM `{cdr}.concept`
  WHERE {proc_match}
)""")
        proc_agg = ",\n      ".join(f"MAX(pc.is_{c['n']}) AS {c['n']}" for c in proc)
        ctes.append(f"""proc_flags AS (
  SELECT po.person_id,
      {proc_agg}
  FROM substrate_first s6
  JOIN `{cdr}.procedure_occurrence` po ON po.person_id = s6.person_id
   AND po.procedure_date < s6.index_date
  JOIN proc_concept pc ON po.procedure_concept_id = pc.concept_id
  GROUP BY po.person_id
)""")
        for c in proc:
            selects.append(f"CAST(COALESCE(pf.{c['n']}, 0) AS FLOAT64) AS {c['n']}")
            names.append(c["n"])

    # Concomitant-drug flags. Under the pre-index presets this is "active ON index"
    # (start <= index <= end); under legacy_pm10 it is the old +-7d window, which a drug
    # first dispensed a week AFTER index satisfies -- see INFORMATION_SETS.
    for c in drug:
        cte = f"""drug_{c['n']} AS (
  SELECT DISTINCT s4.person_id FROM substrate_first s4
  JOIN drug_spans o ON o.person_id = s4.person_id
   AND o.ingredient IN ({_sql_in(c['s'])})
   AND o.start_date <= {_drug_start_max}
   AND o.end_date   >= {_drug_end_min}
)"""
        ctes.append(cte)
        selects.append(f"CAST(IF(d_{c['n']}.person_id IS NULL, 0, 1) AS FLOAT64) AS {c['n']}")
        names.append(c["n"])

    # utilisation
    for c in util:
        if c["n"] == "prior_visit_count_log" or c["n"] == "prior_med_count_log":
            names.append(c["n"])  # computed below in util CTE
    if any(c["n"] in ("prior_visit_count_log", "prior_med_count_log") for c in util):
        # Correlated subqueries (per person) -> no visit x drug cartesian blowup.
        ctes.append(f"""util_counts AS (
  SELECT s5.person_id,
    (SELECT COUNT(DISTINCT v.visit_occurrence_id) FROM `{cdr}.visit_occurrence` v
       WHERE v.person_id = s5.person_id AND v.visit_start_date < s5.index_date) AS n_visit,
    (SELECT COUNT(DISTINCT de.drug_concept_id) FROM `{cdr}.drug_exposure` de
       WHERE de.person_id = s5.person_id AND de.drug_exposure_start_date < s5.index_date) AS n_med
  FROM substrate_first s5
)""")
        for c in util:
            if c["n"] == "prior_visit_count_log":
                selects.append("LOG(1 + GREATEST(COALESCE(uc.n_visit, 0), 0)) AS prior_visit_count_log")
            elif c["n"] == "prior_med_count_log":
                selects.append("LOG(1 + GREATEST(COALESCE(uc.n_med, 0), 0)) AS prior_med_count_log")

    return ctes, selects, names


def _col_id(name: str) -> str:
    """A drug name as a safe SQL column suffix. `trimethoprim-sulfamethoxazole` and
    `amoxicillin/clavulanate` are real ingredient names and neither is a legal bare column.
    """
    out = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name).lower())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def emitted_columns(key: str, **kw) -> list[str]:
    """Every column the built cohort SQL actually emits, read off the rendered SQL.

    The cohort cache key used to hash a HAND-MAINTAINED list of expected columns, which is a
    second copy of what the builder emits and drifted from it once already (a ctx column was
    added, the list was not, and the stale cohort was reused without the column). Parsing the
    rendered SQL cannot drift: if the builder stops emitting something, this stops reporting
    it in the same commit.
    """
    sql = build_v2_cohort_sql("CDR", key, **kw)
    tail = sql[sql.rindex("AS time, "):]
    line = tail[: tail.index("\n")].replace("AS time,", "time,")
    return sorted({c.strip() for c in line.split(",") if c.strip()})


def _split_alternatives(rx: str) -> list[str]:
    """Top-level `|` alternatives of a regex, respecting parentheses and escapes.

    A naive `rx.split("|")` breaks `ventricular (tachycard|fibrill|arrhythmi)` into three
    fragments and `(^|[^a-z])fall(...)` into nonsense, so the composite/component
    equivalence check below would silently compare the wrong things.
    """
    out, buf, depth, esc = [], [], 0, False
    for ch in rx:
        if esc:
            buf.append(ch); esc = False; continue
        if ch == "\\":
            buf.append(ch); esc = True; continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "|" and depth == 0:
            out.append("".join(buf)); buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return [a for a in out if a != ""]


def ade_component_errors(cfg) -> list[str]:
    """Why a track's declared ADE components do not partition its composite endpoint.

    The components exist so a reviewer can see WHICH diagnosis produced each event -- if
    95% of a "QT prolongation" endpoint is syncope, the endpoint is not a QT endpoint. That
    only works if the components cover the composite EXACTLY: a missing alternative silently
    under-counts, and an extra one counts events the endpoint never included.

    The check is on the SET of top-level alternatives, not on string equality, so the
    composite regex itself never has to be edited to make the components line up.
    """
    comps = cfg.get("ade_components") or {}
    if not comps:
        return []
    errs = []
    want = _split_alternatives(cfg["ade_regex"])
    got: list[str] = []
    for name, rx in comps.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            errs.append(f"component name {name!r} is not a bare lowercase identifier")
        got += _split_alternatives(rx)
    dupes = sorted({a for a in got if got.count(a) > 1})
    if dupes:
        errs.append(f"alternative(s) claimed by more than one component: {dupes}")
    missing = [a for a in want if a not in got]
    extra = [a for a in got if a not in want]
    if missing:
        errs.append(f"composite alternatives not covered by any component: {missing}")
    if extra:
        errs.append(f"component alternatives absent from the composite: {extra}")
    return errs


def _perp_tier(cfg, tier: str) -> list[str]:
    """This track's perpetrators in one FDA potency tier. Empty -> a never-matching sentinel,
    because `IN ()` is a syntax error and a tier can legitimately be empty once P3/P5 have
    removed drugs (hypomg loses both weak-tier PPIs to its own substrate list)."""
    hit = [d for d in cfg["inhibitors"] if CYP2C19_POTENCY.get(str(d).lower()) == tier]
    return hit or ["__none__"]


def build_v2_cohort_sql(cdr: str, key: str, *,
                        information_set: str | None = None,
                        outcome_variant: str | None = None,
                        lookback_days: int = NEW_USER_LOOKBACK_DAYS,
                        site: str = "aou",
                        grace: int | None = None,
                        co_exposure_days: int | None = None) -> str:
    """Full v2 cohort SQL for a NEW track: Design-Y anchor + binary A (perpetrator
    co-exposure window) + exposure-window/composite endpoint (helper) + covariates.

    `information_set` names a preset in protocol.INFORMATION_SETS and fixes ALL
    THREE index-relative baseline windows together -- the exposure definition, the
    concomitant-drug covariates, and the care-setting covariates. It defaults to
    `legacy_pm10`, which renders byte-identically to the +-10d / +-7d SQL every result
    reported so far was built under; the primary analysis passes `pre_index` explicitly.

    `grace` and `co_exposure_days` are SUPERSEDED. They were two independent knobs for
    windows that have to agree on which side of index counts as baseline, and nothing
    stopped a caller from setting a pre-index exposure window while leaving the covariate
    window symmetric. Passing either now raises rather than being silently ignored."""
    if grace is not None or co_exposure_days is not None:
        raise ValueError(
            "grace= / co_exposure_days= are superseded by information_set=. They set the "
            "covariate and exposure windows independently, which allowed the incoherent "
            "combination of a pre-index exposure with post-index covariates. Pass "
            "information_set='legacy_pm10' for the old +-10d/+-7d behaviour, or "
            "'pre_index' / 'pre_index_sameday'.")
    iset, offsets = resolve_information_set(information_set)
    # ENDPOINT VARIANT. The default endpoint is the track's composite condition. A declared
    # variant swaps the SOURCE TABLE and the regex, which is what lets magnesium TESTING be
    # the outcome instead of hypomagnesaemia: if the exposed arm is simply checked more
    # often, that shows up here as an effect on testing, and a null here is the cleanest
    # evidence that the hypomagnesaemia finding is not a surveillance artefact.
    #
    # A variant is a SEPARATE extraction, never a flag on the primary cohort: it is hashed
    # into the cohort spec, stamped into the SQL, and its `event` means something different,
    # so a run must not be able to reach it by accident.
    _variants = CANDIDATES[key].get("outcome_variants") or {}
    if outcome_variant is None:
        _ov_name, _ov_source, _ov_regex = "composite", "condition", None
        _ov_value_lt = None
        _ov_unit_token = None
    elif outcome_variant in _variants:
        _v = _variants[outcome_variant]
        _ov_name = outcome_variant
        _ov_source = _v.get("source", "condition")
        _ov_regex = _v.get("regex")
        # A VALUE THRESHOLD endpoint: 'the lab came back low', not 'the lab was done'.
        # BioVU used first serum Mg < 1.8 mg/dL, and it is the most objective
        # endpoint in his whole review -- the one that took the PPI signal from RR 2.41
        # to 0.89 once azole users were removed. `mg_test` answers a different question
        # (was a test ordered at all) and both are worth having.
        _ov_value_lt = _v.get("value_lt")
        _ov_unit_token = _v.get("unit_token")
        if _ov_source not in ("condition", "measurement"):
            raise ValueError(f"outcome variant {outcome_variant!r} of {key!r} has unknown "
                             f"source {_ov_source!r}; expected condition or measurement")
    else:
        raise ValueError(
            f"track {key!r} declares no outcome variant {outcome_variant!r}; available: "
            f"{sorted(_variants) or '(none)'}. The endpoint cannot fall back to the "
            "composite, because a run labelled with a variant would then report the "
            "primary endpoint under the variant's name.")
    _exp_start_max = offset_sql("s.index_date", offsets["exposure_start_max"])
    _exp_end_min = offset_sql("s.index_date", offsets["exposure_end_min"])
    cfg = CANDIDATES[key]
    if cfg["is_existing"]:
        raise ValueError(f"{key} is an existing track; retrofit its in-place SQL, do not build here.")
    h_cap = cfg["h_cap"]
    # A=0 residual buffer, from the track's OWN substrate rather than a flat constant. The
    # control arm has no perpetrator, so what keeps it "exposed" after the last fill is the
    # substrate's own 5 x t1/2 -- 34 d for azathioprine (6-TGN in RBC), 1 d for a PPI.
    _sub_wash = substrate_washout(cfg["substrate"])
    ings = _all_ingredients(cfg)
    # WHICH inhibitor each treated patient actually got. `inh_overlap` aggregated the
    # ingredient away and emitted only the three POTENCY-TIER flags, so the specific drug
    # never reached the CSV -- and a reviewer's first question ("what actually drove this?")
    # could not be answered from an export. One 0/1 column per declared inhibitor answers
    # it, and crossed with the existing substrate_* flags it gives the drug-PAIR counts too.
    # Descriptive only: these are never model covariates.
    _inh_cols = [(d, f"inh_{_col_id(d)}") for d in cfg["inhibitors"]]
    _inh_flag_sql = "".join(
        f",\n    MAX(IF(o.ingredient = '{d}', 1, 0)) AS {c}" for d, c in _inh_cols)
    _inh_seed_sql = "".join(
        f",\n    CAST(COALESCE(io.{c}, 0) AS FLOAT64) AS {c}" for _d, c in _inh_cols)
    # WHICH component of a composite endpoint produced the event. Emitted as the DAY OFFSET
    # of that component's first occurrence after index (NULL if it never occurs), not as an
    # in-window flag: the window arithmetic lives in one place (v2_assembled_sql) and adding
    # a second copy here is how the two would drift. A reporting script recovers the
    # in-window counts by comparing the offset with the emitted `time`, and the component
    # that DEFINES the event is the one whose offset equals `time` on an event row.
    _endpoint_regex = _ov_regex if _ov_regex is not None else cfg["ade_regex"]
    # UNIT HARMONISATION IS NOT OPTIONAL HERE. `measurement.value_as_number` is not
    # unit-harmonised, and magnesium arrives as both mg/dL (~2.0) and mmol/L (~0.85). A raw
    # `< 1.8` would call EVERY mmol/L row an event, because every plausible mmol/L magnesium
    # is below 1.8. LAB_UNITS already converts it; the threshold is applied to the converted
    # value or not at all.
    if _ov_value_lt is not None:
        if _ov_source != "measurement":
            raise ValueError(
                f"track {key!r} variant {_ov_name!r} sets value_lt on a "
                f"{_ov_source!r} endpoint; a value threshold needs source='measurement'.")
        if not _ov_unit_token or _lab_rule(_ov_unit_token) is None:
            raise ValueError(
                f"track {key!r} variant {_ov_name!r} sets value_lt={_ov_value_lt} but "
                f"unit_token={_ov_unit_token!r} has no entry in LAB_UNITS, so the value "
                f"cannot be unit-harmonised and the threshold would be applied to a column "
                f"mixing mg/dL and mmol/L. Add the analyte to LAB_UNITS first.")

    def _val_pred(alias: str) -> str:
        """`AND <harmonised value> < threshold`, or nothing when there is no threshold."""
        if _ov_value_lt is None:
            return ""
        return (f"\n   AND {_lab_value_sql(_ov_unit_token, alias + '.value_as_number')} "
                f"< {float(_ov_value_lt)}")

    # Same predicate, indented for the NOT EXISTS block of the prior-history screen.
    _prior_val_pred = _val_pred("cph").replace("\n   AND", "\n      AND")

    if _ov_source == "measurement":
        _event_first_cte = (
            "event_first AS (\n"
            "  SELECT s.person_id, MIN(m0.measurement_date) AS event_date\n"
            "  FROM substrate_first s\n"
            f"  JOIN `{cdr}.measurement` m0 ON m0.person_id = s.person_id\n"
            "   AND m0.measurement_date > s.index_date\n"
            "  JOIN ade_concept ac ON m0.measurement_concept_id = ac.concept_id"
            + _val_pred("m0") + "\n"
            "  GROUP BY s.person_id\n"
            "),\n")
    else:
        _event_first_cte = (
            "event_first AS (\n"
            "  SELECT s.person_id, MIN(co.condition_start_date) AS event_date\n"
            "  FROM substrate_first s\n"
            f"  JOIN `{cdr}.condition_occurrence` co ON co.person_id=s.person_id "
            "AND co.condition_start_date > s.index_date\n"
            "  JOIN ade_concept ac ON co.condition_concept_id=ac.concept_id\n"
            "  GROUP BY s.person_id\n"
            "),\n")
    # The prior-history exclusion must look in the SAME table as the endpoint, or a
    # measurement endpoint would be screened against conditions and every patient with a
    # prior magnesium TEST would slip through as treatment-emergent.
    _prior_table, _prior_date, _prior_concept = (
        ("measurement", "measurement_date", "measurement_concept_id")
        if _ov_source == "measurement" else
        ("condition_occurrence", "condition_start_date", "condition_concept_id"))
    # Components describe the COMPOSITE endpoint; a variant endpoint has none.
    _cmp = list((cfg.get("ade_components") or {}).items()) if _ov_regex is None else []
    _cmp_errs = ade_component_errors(cfg)
    if _cmp_errs:
        raise ValueError(
            f"track {key!r} declares ade_components that do not partition its composite "
            f"endpoint: {_cmp_errs}. Component counts that do not sum to the composite are "
            "worse than none, because they read as a decomposition.")
    _cmp_names = [f"ade_cmp_{n}_day" for n, _rx in _cmp]
    if _cmp:
        _flags = ",\n      ".join(
            f"IF(REGEXP_CONTAINS(LOWER(concept_name), r'{rx}'), 1, 0) AS is_{n}"
            for n, rx in _cmp)
        _mins = ",\n      ".join(
            f"MIN(IF(acc.is_{n} = 1, co.condition_start_date, NULL)) AS first_{n}"
            for n, _rx in _cmp)
        _cmp_cte = (
            "ade_component_concept AS (\n"
            f"  SELECT concept_id,\n      {_flags}\n"
            f"  FROM `{cdr}.concept`\n"
            f"  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'{cfg['ade_regex']}')\n"
            "),\n"
            "ade_component_first AS (\n"
            f"  SELECT s.person_id,\n      {_mins}\n"
            "  FROM substrate_first s\n"
            f"  JOIN `{cdr}.condition_occurrence` co ON co.person_id = s.person_id\n"
            "   AND co.condition_start_date > s.index_date\n"
            "  JOIN ade_component_concept acc ON co.condition_concept_id = acc.concept_id\n"
            "  GROUP BY s.person_id\n"
            "),\n")
        _cmp_seed_sql = "".join(
            f",\n    DATE_DIFF(acf.first_{n}, s.index_date, DAY) AS ade_cmp_{n}_day"
            for n, _rx in _cmp)
    else:
        _cmp_cte, _cmp_seed_sql = "", ""
    cov_ctes, cov_selects, cov_names = _cond_lab_drug_ctes(cfg, cdr, offsets=offsets, site=site)
    # COMMON_Z calendar proxies (negative-control EXPOSURE), computed from index_date.
    cov_selects += [
        "CAST(EXTRACT(YEAR FROM s.index_date) - 2020 AS FLOAT64) AS index_year_centered",
        "CAST(EXTRACT(QUARTER FROM s.index_date) AS FLOAT64) AS index_quarter",
        "CAST(IF(EXTRACT(DAYOFWEEK FROM s.index_date) IN (1, 7), 1, 0) AS FLOAT64) AS admit_dow_weekend",
    ]
    cov_names += ["index_year_centered", "index_quarter", "admit_dow_weekend"]
    # `assembled` selects an EXPLICIT column list, not c.*, so anything computed in
    # cohort_seed that is not named here is silently dropped on the way out. perp_* and
    # substrate_* were both computed correctly and both vanished, which surfaced as a
    # KeyError on perp_strong in the pre-run cohort check -- after the extraction had run
    # four times. Named here, they survive to the CSV and enter emitted_cols, so
    # prepare_tracks also sees the spec change and re-extracts.
    cov_names += ["perp_strong", "perp_moderate", "perp_weak"]
    cov_names += [f"substrate_{d}" for d in cfg["substrate"]]
    cov_names += [c for _d, c in _inh_cols]
    cov_names += _cmp_names
    dupes = sorted({n for n in cov_names if cov_names.count(n) > 1})
    if dupes:
        raise ValueError(
            f"track {key!r} would emit duplicate column(s) {dupes}. BigQuery rejects that as "
            "ambiguous. A covariate is declared twice, or a panel member collides with one "
            "of the builder's free columns (see _FREE_COLS).")
    extra_select = "".join(",\n    " + s for s in cov_selects)
    extra_names = "".join(", " + n for n in cov_names)
    washcase = washout_case("o.ingredient")

    prefix = f"""WITH ingredient AS (
  SELECT LOWER(concept_name) AS ingredient, concept_id AS ingredient_concept_id
  FROM `{cdr}.concept`
  WHERE domain_id='Drug' AND standard_concept='S' AND concept_class_id='Ingredient'
    AND LOWER(concept_name) IN ({_sql_in(ings)})
),
drug_set AS (
  SELECT i.ingredient, ca.descendant_concept_id AS drug_concept_id
  FROM ingredient i JOIN `{cdr}.concept_ancestor` ca ON i.ingredient_concept_id=ca.ancestor_concept_id
),
drug_spans AS (
  SELECT de.person_id, ds.ingredient, de.drug_exposure_start_date AS start_date,
    COALESCE(de.drug_exposure_end_date,
      CASE WHEN de.days_supply>0 THEN DATE_ADD(de.drug_exposure_start_date, INTERVAL CAST(de.days_supply AS INT64) DAY)
           ELSE DATE_ADD(de.drug_exposure_start_date, INTERVAL 30 DAY) END) AS end_date
  FROM `{cdr}.drug_exposure` de JOIN drug_set ds ON de.drug_concept_id=ds.drug_concept_id
  WHERE de.drug_exposure_start_date IS NOT NULL
),
person_demo AS (
  SELECT p.person_id, p.year_of_birth,
    IF(LOWER(gc.concept_name) LIKE '%female%', 1, 0) AS sex,
    IF(LOWER(rc.concept_name) LIKE '%white%', 1, 0) AS race_white
  FROM `{cdr}.person` p
  LEFT JOIN `{cdr}.concept` gc ON p.gender_concept_id=gc.concept_id
  LEFT JOIN `{cdr}.concept` rc ON p.race_concept_id=rc.concept_id
),
substrate_first AS (
  SELECT person_id, MIN(start_date) AS index_date, MAX(end_date) AS sub_end,
    -- WHICH substrate the patient actually started on. Three of the four tracks pool several
    -- and the members are not interchangeable: FDA's dose cap for QT is on citalopram and not
    -- escitalopram, and among the PPIs only omeprazole is a SENSITIVE CYP2C19 substrate while
    -- lansoprazole and rabeprazole are moderately sensitive. Pooling without recording which
    -- one hides that heterogeneity. Ties on start_date resolve arbitrarily, which is fine --
    -- a same-day start of two members is a switch, not a distinct exposure.
    ARRAY_AGG(ingredient ORDER BY start_date ASC LIMIT 1)[OFFSET(0)] AS index_substrate,
    -- End of the span that STARTS at index, i.e. how many days the index prescription
    -- itself covered. Distinct from sub_end (all coverage ever), which is decided after
    -- index and is what co_active_end is built from -- using that as a proxy would be
    -- circular with the follow-up window.
    ARRAY_AGG(end_date ORDER BY start_date ASC LIMIT 1)[OFFSET(0)] AS index_span_end
  FROM drug_spans WHERE ingredient IN ({_sql_in(cfg['substrate'])}) GROUP BY person_id
),
inh_overlap AS (
  SELECT s.person_id, MAX(o.end_date) AS inh_end, MAX({washcase}) AS wash,
    MAX(IF(o.ingredient IN ({_sql_in(_perp_tier(cfg,'strong'))}), 1, 0)) AS perp_strong,
    MAX(IF(o.ingredient IN ({_sql_in(_perp_tier(cfg,'moderate'))}), 1, 0)) AS perp_moderate,
    MAX(IF(o.ingredient IN ({_sql_in(_perp_tier(cfg,'weak'))}), 1, 0)) AS perp_weak{_inh_flag_sql}
  FROM substrate_first s
  JOIN drug_spans o ON o.person_id=s.person_id
   AND o.ingredient IN ({_sql_in(cfg['inhibitors'])})
   AND o.start_date <= {_exp_start_max}
   AND o.end_date   >= {_exp_end_min}
  GROUP BY s.person_id
),
ade_concept AS (
  SELECT concept_id FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'{_endpoint_regex}')
),
{_event_first_cte}
death AS (SELECT person_id, death_date FROM `{cdr}.death`),
{_cmp_cte}"""
    cov_block = "".join(c + ",\n" for c in cov_ctes)
    covs_all = (cfg.get("x", []) + cfg.get("w", []) + cfg.get("ctx", [])
                + cfg.get("desc", []))
    joins = [
        "JOIN person_demo pd ON s.person_id = pd.person_id",
        "LEFT JOIN inh_overlap io ON io.person_id = s.person_id",
    ]
    if _cmp:
        joins.append("LEFT JOIN ade_component_first acf ON acf.person_id = s.person_id")
    if any(c["t"] == "cond" for c in covs_all):
        joins.append("LEFT JOIN cond_flags cf ON cf.person_id = s.person_id")
    if any(c["t"] == "lab" for c in covs_all):
        joins.append("LEFT JOIN labs lb ON lb.person_id = s.person_id")
    if any(c["t"] == "proc" for c in covs_all):
        joins.append("LEFT JOIN proc_flags pf ON pf.person_id = s.person_id")
    if any(c["t"] == "visit" for c in covs_all):
        joins.append("LEFT JOIN visit_flags vf ON vf.person_id = s.person_id")
    for c in covs_all:
        if c["t"] == "obs":
            joins.append(f"LEFT JOIN survey_{c['n']} sv_{c['n']} ON sv_{c['n']}.person_id = s.person_id")
        if c["t"] == "drugrx":
            joins.append(f"LEFT JOIN drugrx_{c['n']} dr_{c['n']} ON dr_{c['n']}.person_id = s.person_id")
    if any(c["t"] == "util" for c in covs_all):
        joins.append("LEFT JOIN util_counts uc ON uc.person_id = s.person_id")
    for c in covs_all:
        if c["t"] == "drug":
            joins.append(f"LEFT JOIN drug_{c['n']} d_{c['n']} ON d_{c['n']}.person_id = s.person_id")
        if c["t"] == "labcount":
            joins.append(f"LEFT JOIN labcount_{c['n']} lct_{c['n']} "
                         f"ON lct_{c['n']}.person_id = s.person_id")
    joins.append(
        f"JOIN `{cdr}.observation_period` op ON s.person_id = op.person_id\n"
        # new-user (#22): require >=lookback_days observable, substrate-free baseline before index
        f"   AND op.observation_period_start_date <= DATE_SUB(s.index_date, INTERVAL {lookback_days} DAY)\n"
        "   AND op.observation_period_end_date   >= s.index_date"
    )
    joins_sql = "\n  ".join(joins)
    # COMMA-PREFIXED, like extra_select. Suffixing the comma instead put `,,` in front of
    # extra_select and BigQuery rejected all four tracks -- see the emptiness check below,
    # which now catches that shape locally instead of spending a query on it.
    _sub_flags = "".join(
        f",\n    IF(s.index_substrate = '{d}', 1, 0) AS substrate_{d}"
        for d in cfg["substrate"])
    cohort_seed = f"""cohort_seed AS (
  SELECT
    s.person_id, s.index_date, s.sub_end,
    op.observation_period_end_date AS obs_end_date,
    IF(io.person_id IS NOT NULL, 1, 0) AS A,
    IF(io.person_id IS NOT NULL, LEAST(s.sub_end, io.inh_end), s.sub_end) AS co_active_end,
    IF(io.person_id IS NOT NULL, io.wash, {_sub_wash}) AS wash,
    -- Which POTENCY TIER the co-prescribed inhibitor belonged to. Zero for every control by
    -- construction, so this is NOT a context axis: an axis has to be a pre-treatment stratum
    -- with both arms inside it, and no control has a tier. It is here to let the fit restrict
    -- the TREATED arm to one tier at a time (run_track --perp-tier) while the control arm
    -- stays whole -- three legitimate ATEs whose ordering is the dose-response test.
    COALESCE(io.perp_strong, 0) AS perp_strong,
    COALESCE(io.perp_moderate, 0) AS perp_moderate,
    COALESCE(io.perp_weak, 0) AS perp_weak{_inh_seed_sql}{_cmp_seed_sql}{_sub_flags}{extra_select}
  FROM substrate_first s
  {joins_sql}
  -- DEPTH v2: new-onset (treatment-emergent) — exclude any prior history of the ADE before index.
  WHERE NOT EXISTS (
    SELECT 1 FROM `{cdr}.{_prior_table}` cph
    JOIN ade_concept ac ON cph.{_prior_concept} = ac.concept_id
    WHERE cph.person_id = s.person_id
      AND cph.{_prior_date} < s.index_date{_prior_val_pred}
  )
),
"""
    assembled = v2_assembled_sql(h_cap=h_cap, buffer=14, obs_end_col="obs_end_date", extra_select=extra_names)
    # STAMP the information set into the SQL itself. A rendered .sql file is run at another
    # site, where the only thing that says which baseline windows it encodes is the file; a
    # preset recorded solely in this repo's manifest would not travel with it.
    stamp = (f"-- DEPTH v2 cohort SQL | track={key} | site={site} | "
             f"endpoint={_ov_name} ({_ov_source})\n"
             f"-- information_set={iset} "
             f"(exposure: start <= index{offsets['exposure_start_max']:+d}d "
             f"AND end >= index{offsets['exposure_end_min']:+d}d)\n"
             f"-- concomitant-drug covariates: active between index{offsets['drug_end_min']:+d}d "
             f"and index{offsets['drug_start_max']:+d}d\n"
             f"-- care-setting covariates: visit starting index{offsets['visit_start_lo']:+d}d "
             f".. index{offsets['visit_start_hi']:+d}d\n")
    return (stamp + prefix + cov_block + cohort_seed + assembled
            + "\nSELECT * FROM assembled\nWHERE time IS NOT NULL AND time >= 0\n"
            + "QUALIFY ROW_NUMBER() OVER (PARTITION BY person_id ORDER BY index_date ASC) = 1\n")
