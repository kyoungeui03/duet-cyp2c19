#!/usr/bin/env python3
"""Enforceable selection rules for the proximal proxies W and Z.

WHY THIS EXISTS. Every track in this repo declares an X / W / Z split by hand, and the
correctness of the whole proximal argument rests on that split. Until now nothing checked it,
and the failure mode is silent: a W column that lies on the causal path to the outcome does
not raise, does not look wrong in any table, and simply makes the bridge estimate
uninterpretable. That has already cost this project a full falsification round -- haemoglobin
was used as a negative-control OUTCOME against an endpoint DEFINED as a haemoglobin fall.

This module turns the requirements into checks that run before a fit and refuse to proceed.

THE REQUIREMENTS, and why each check follows from one.

W is a negative-control OUTCOME. Its job is to carry information about the unmeasured
confounder U without being on the exposure->outcome path. Formally the proximal framework
(Miao/Tchetgen Tchetgen; Cui et al.) requires

    (W1)  W is not affected by treatment:      W ⟂ A | (X, U)
    (W2)  W is informative about U
    (W3)  W has NO direct effect on Y

Z is a negative-control EXPOSURE. It must move treatment without touching the outcome except
through treatment:

    (Z1)  Z is associated with A
    (Z2)  Z has NO direct effect on Y:         Z ⟂ Y | (X, U, A)

(W2) and (Z1) are assumptions about association strength and cannot be falsified by a column
name -- they are left to the analyst and to the positivity/overlap diagnostic. (W1), (W3) and
(Z2) are exclusion restrictions, and those ARE checkable in the two ways that actually go
wrong in practice: temporality, and the endpoint family.

RULES IMPLEMENTED

  R1  X, W and Z are pairwise disjoint. A column cannot be a confounder and a proxy at once;
      whichever role it was meant to play, the other one is wrong.

  R2  ENDPOINT-FAMILY EXCLUSION. Every track declares an `ade_family`. Each family names the
      measurements that lie on the path to that outcome, and no such column may appear in W or
      Z. This is the rule that catches the haemoglobin-against-bleeding class of error, and it
      catches it by construction rather than by review.

  R3  dim(Z) >= dim(W), reported as a WARNING. This is the necessary form of the completeness
      condition in the linear/parametric case. For the nonparametric bridge used here,
      completeness concerns the richness of the Z->W conditional law rather than a dimension
      count, so a smaller Z can still identify. It is surfaced, not enforced -- but a deficient
      Z is the first thing to suspect when the bridge is unstable.

  R4  TEMPORALITY. W and Z must be pre-index by construction, which in this repo is carried by
      the naming convention (`*_baseline`, `prior_*`, `index_*`, `admit_*`, `incident_*`,
      `*_prior*`, `screening_*`). A name outside the convention is reported rather than
      rejected, because a legitimate pre-index column can always be named badly -- but it has
      to be looked at.

  R5  NON-DEGENERACY (requires the cohort). A constant proxy carries no information about U and
      silently contributes nothing; a proxy that is near-perfectly collinear with another is
      not a second proxy. Both are reported with the numbers.

  R6  MINIMUM COUNTS. Two W and two Z. A single proxy of either kind gives the bridge nothing
      to be identified from beyond a mean shift.

WHAT THIS MODULE DOES NOT DO. It cannot tell you a proxy is *strongly enough* associated with U
(W2/Z1), and it cannot rule out an unnamed path from W to Y that no family covers. It narrows
the space of errors to the ones a human still has to think about; it does not replace thinking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# ADE families. Each maps to the measurement/diagnosis tokens that sit on the causal path to
# that outcome and are therefore FORBIDDEN as W or Z for a track with that endpoint.
#
# Tokens are matched as substrings against the lowercased column name, so `hemoglobin` catches
# `hemoglobin_baseline` and `hgb_baseline_log` alike. Being over-inclusive here is the safe
# direction: a false alarm costs one line in a track config documenting why the column is
# genuinely off-path, while a miss costs the estimand.
# ---------------------------------------------------------------------------
# Influenza vaccination is not a bystander on a cardiovascular endpoint: randomised trials
# (IAMI and others) show it REDUCES cardiovascular events after myocardial infarction, and
# guidelines recommend it for exactly that reason. It is a cardioprotective INTERVENTION, so it
# sits on the path to those endpoints and cannot be a negative-control outcome for them --
# however clean its partial correlation looks, and it always looks clean, which is the point.
#
# Shared rather than repeated because it was in `mace` alone, and the W selection then handed
# it to four tracks whose endpoints include cardiac arrest, ventricular fibrillation or
# cardiogenic shock -- the same mechanism, a different family name.
_INFLUENZA = ("influenza", "vaccin")

ADE_FAMILIES: dict[str, set[str]] = {
    "bleeding": {
        "hemoglobin", "haemoglobin", "hgb", "hematocrit", "haematocrit", "hct",
        "platelet", "plt", "inr", "ptt", "aptt", "prothrombin", "transfusion",
        "anticoag", "antiplatelet", "prior_bleed", "gi_bleed",
        # Lower endoscopy is BOTH a cause of GI bleeding and its detector, and it was sitting
        # in ppi_c19ind_gibleed's W because no term here matched "screening_colonoscopy_prior".
        # Post-polypectomy haemorrhage is a recognised complication, so the proxy has a direct
        # arrow into the endpoint; and someone scoped last year is someone whose GI tract is
        # under surveillance, so a bleed is likelier to be found and coded. Either route alone
        # disqualifies it as a negative-control outcome.
        "colonoscopy", "endoscopy", "sigmoidoscopy", "polyp", "ulcer", "varice",
    },
    "renal": {
        "creatinine", "egfr", "gfr", "bun", "urea", "kdigo", "aki", "dialysis",
        "nephrotox", "potassium", "renal",
    },
    "qt_cardiac": {
        # Electrolytes are TEXTBOOK causes of QT prolongation and torsade -- hypokalaemia,
        # hypocalcaemia and hypomagnesaemia all lengthen repolarisation. A baseline electrolyte
        # is a CONFOUNDER of a QT endpoint (it belongs in X), never a negative-control outcome.
        "potassium", "calcium", "magnesium", "qt", "qtc", "ecg", "ekg",
        "troponin", "arrhythm", "torsade", "antiarrhythmic",
        # Hypothyroidism lengthens repolarisation and is a documented cause of acquired long-QT
        # and torsade. `prior_hypothyroid_dx` was serving as a W on the ondansetron track for
        # exactly the reason it must not: it looks like an unrelated chronic diagnosis, and no
        # term above matched it. A proxy that causes the outcome directly breaks the exclusion
        # restriction the whole proximal argument rests on.
        "hypothyroid", "thyroid",
        *_INFLUENZA,   # endpoint includes cardiac arrest and ventricular fibrillation
    },
    "mace": {
        "troponin", "ck_mb", "ckmb", "ecg", "ekg", "lvef", "ejection_fraction",
        "prior_mi", "prior_stroke", "mace",
        *_INFLUENZA,
    },
    "hepatic": {"alt", "ast", "bilirubin", "alkaline_phos", "alp", "inr", "albumin", "liver"},
    "myopathy": {"ck_", "_ck", "creatine_kinase", "ldh", "myoglobin", "myopath", "rhabdo"},
    "glycemic": {"glucose", "hba1c", "a1c", "insulin", "sulfonylurea", "hypoglyc"},
    "sedation_falls": {
        "benzodiazepine", "opioid", "hypnotic", "sedative", "fall", "fracture",
        "dementia", "delirium",
        # Weaker than the cardiovascular case and observational rather than randomised, but
        # the path is direct: influenza illness causes delirium, functional decline and falls
        # in older adults, and vaccination prevents influenza. On a falls/delirium endpoint
        # that is a route from the proxy to the outcome.
        *_INFLUENZA,
    },
    # Anticholinergic + CNS + orthostatic syndrome (tertiary-amine TCAs). Separate from
    # sedation_falls because this endpoint includes acute angle-closure glaucoma and
    # urinary retention: prior_glaucoma_dx sits in the W panel and would be an open
    # W -> Y path here, while on diazepam it is a perfectly good proxy (it is that
    # track's second-ranked W), so widening sedation_falls would cost diaz a proxy
    # for an endpoint it does not have.
    "anticholinergic": {"fall", "fracture", "delirium", "dementia", "sedative",
                        "hypnotic", "benzodiazepine", "opioid", "anticholinergic",
                        "glaucoma", "urinary", "ileus", "orthostatic", "syncope",
                        # "prostat" and "bladder" are here because the token has to match the
                        # COLUMN NAME, not the concept. Benign prostatic hyperplasia is the
                        # single largest risk factor for anticholinergic urinary retention,
                        # which is in this endpoint's regex -- an open W -> Y path -- yet
                        # `prior_benign_prostatic_dx` contains none of the outcome words, so
                        # the token list missed it and the correlation screen waved it through
                        # at 0.012. It came out as this track's TOP-RANKED W on the first run.
                        "prostat", "bladder",
                        "influenza", "vaccin"},
    "electrolyte": {
        "magnesium", "potassium", "calcium", "sodium", "phosph",
        # Same colonoscopy problem as `bleeding`, by a different mechanism: bowel preparation
        # is an osmotic purge, and sodium-phosphate and PEG preps are established causes of
        # hyperphosphataemia, hypokalaemia and hypomagnesaemia. On the PPI hypomagnesaemia
        # endpoint that is a direct arrow, and `screening_colonoscopy_prior` was in W.
        "colonoscopy", "endoscopy", "sigmoidoscopy", "bowel_prep", "diarrh",
    },
    # Rate/rhythm and blood-pressure endpoints. These were MISSING, which is worse than being
    # incomplete: ADE_FAMILIES.get(family, set()) returns an empty set for an unknown name, so
    # the metoprolol and carvedilol tracks were running the W screen with NO endpoint-family
    # rejection at all -- silently, since an empty forbidden set looks exactly like a family
    # whose members all passed.
    "bradycardia": {
        "ecg", "ekg", "heart_rate", "pacemaker", "av_block", "bradycard", "arrhythm",
        "digoxin", "av_nodal", "beta_blocker", "antiarrhythmic", "troponin",
        *_INFLUENZA,   # endpoint includes cardiogenic shock
    },
    "hypotension": {
        "blood_pressure", "systolic", "diastolic", "hypotensi", "orthostatic", "syncope",
        "antihypertensive", "diuretic", "vasodilator", "sodium", "hemoglobin", "haemoglobin",
        # anaemia and hyponatraemia cause dizziness and syncope directly -- this is the pair
        # that had to be taken out of n15's W
        *_INFLUENZA,   # endpoint includes cardiogenic shock
    },
    "neuropsych": {
        "psychiatric", "antidepress", "anxiolytic", "hypnotic", "self_harm",
        "depression", "anxiety", "insomnia", "suicid",
    },
    "none": set(),
}

# Column-name prefixes/suffixes that assert a column is fixed BEFORE index. Anything outside
# this vocabulary is flagged for review rather than rejected -- see R4.
_PREINDEX_PATTERNS = (
    r"_baseline(_log)?$", r"^prior_", r"_prior(_\w+)?$", r"^index_", r"^admit_",
    r"^incident_", r"^screening_", r"^dental_visit", r"^distance_to_",
    r"^insurance_", r"^language_", r"^prescriber_", r"^mail_order_", r"^site_",
    # `obs_years_before_index_log` is the length of observation BEFORE the index date, so it
    # is fixed by construction -- the R4 hit on it was a naming miss, not a temporality
    # problem. It is a Z on ssri_c19i_qt, ppi_c19i_hypomg and clop_ppi_mace, so every
    # replication run would have printed the same false warning and taught the reader to
    # ignore R4, which is the one rule that catches a genuinely post-treatment proxy.
    r"^obs_years_",
)


@dataclass
class ProxyViolation:
    rule: str
    severity: str            # "error" -> refuse to run; "warn" -> report and continue
    message: str


@dataclass
class ProxyReport:
    track: str
    ade_family: str
    n_x: int
    n_w: int
    n_z: int
    violations: list[ProxyViolation] = field(default_factory=list)

    @property
    def errors(self) -> list[ProxyViolation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        head = (f"[{self.track}] proxy rules: X={self.n_x} W={self.n_w} Z={self.n_z} "
                f"ade_family={self.ade_family!r}")
        if not self.violations:
            return head + "  -> all rules pass"
        lines = [head]
        for v in self.violations:
            lines.append(f"  {v.severity.upper():5} [{v.rule}] {v.message}")
        return "\n".join(lines)


def _hits(cols: Iterable[str], tokens: set[str]) -> dict[str, list[str]]:
    """Map each column to the forbidden tokens it contains."""
    out: dict[str, list[str]] = {}
    for c in cols:
        lc = c.lower()
        found = sorted(t for t in tokens if t in lc)
        if found:
            out[c] = found
    return out


def _looks_preindex(col: str) -> bool:
    lc = col.lower()
    return any(re.search(p, lc) for p in _PREINDEX_PATTERNS)


def validate_proxies(
    *,
    track: str,
    ade_family: str,
    x_cols: Sequence[str],
    w_cols: Sequence[str],
    z_cols: Sequence[str],
    df: pd.DataFrame | None = None,
    corr_threshold: float = 0.95,
) -> ProxyReport:
    """Run every rule. `df` enables the data-dependent checks (R5); omit for a config-only pass."""
    X, W, Z = list(x_cols), list(w_cols), list(z_cols)
    rep = ProxyReport(track=track, ade_family=ade_family, n_x=len(X), n_w=len(W), n_z=len(Z))
    add = rep.violations.append

    if ade_family not in ADE_FAMILIES:
        add(ProxyViolation("R2", "error",
            f"unknown ade_family {ade_family!r}; known: {sorted(ADE_FAMILIES)}"))
        return rep
    forbidden = ADE_FAMILIES[ade_family]

    # -- R1 disjointness ----------------------------------------------------------------
    for a, b, an, bn in ((X, W, "X", "W"), (X, Z, "X", "Z"), (W, Z, "W", "Z")):
        both = sorted(set(a) & set(b))
        if both:
            add(ProxyViolation("R1", "error",
                f"{an} and {bn} share {len(both)} column(s): {both}. A column cannot be a "
                f"confounder and a proxy simultaneously."))
    for name, cols in (("X", X), ("W", W), ("Z", Z)):
        dup = sorted({c for c in cols if cols.count(c) > 1})
        if dup:
            add(ProxyViolation("R1", "error", f"{name} contains duplicates: {dup}"))

    # -- R2 endpoint-family exclusion ---------------------------------------------------
    for name, cols in (("W", W), ("Z", Z)):
        bad = _hits(cols, forbidden)
        for col, toks in bad.items():
            add(ProxyViolation("R2", "error",
                f"{name} column {col!r} matches ade_family {ade_family!r} token(s) {toks}: it "
                f"lies on the path to the outcome, so the exclusion restriction fails. Move it "
                f"to X, or drop it."))

    # -- R3 completeness necessary condition ---------------------------------------------
    if len(Z) < len(W):
        add(ProxyViolation("R3", "warn",
            f"dim(Z)={len(Z)} < dim(W)={len(W)}. The outcome bridge is identified through a "
            f"completeness condition on Z given (W, A, X). dim(Z) >= dim(W) is the NECESSARY "
            f"form of that condition in the linear/parametric case; for a nonparametric bridge "
            f"completeness is about the richness of the Z->W conditional law and a smaller Z "
            f"can still suffice. Reported rather than enforced for that reason -- but a "
            f"deficient Z is the first thing to suspect if the bridge is unstable."))

    # -- R4 temporality -------------------------------------------------------------------
    for name, cols in (("W", W), ("Z", Z)):
        odd = [c for c in cols if not _looks_preindex(c)]
        if odd:
            add(ProxyViolation("R4", "warn",
                f"{name} column(s) {odd} do not match the pre-index naming convention. Confirm "
                f"they are fixed before index -- a proxy measured after treatment starts "
                f"violates W ⟂ A | (X,U) or lets Z absorb post-treatment information."))

    # -- R6 minimum counts ------------------------------------------------------------------
    if len(W) < 2:
        add(ProxyViolation("R6", "error",
            f"only {len(W)} W column(s). A single outcome proxy identifies little beyond a mean "
            f"shift; declare at least two."))
    if len(Z) < 2:
        add(ProxyViolation("R6", "error", f"only {len(Z)} Z column(s); declare at least two."))

    # -- R5 non-degeneracy (data) -------------------------------------------------------------
    if df is not None:
        for name, cols in (("W", W), ("Z", Z)):
            present = [c for c in cols if c in df.columns]
            for c in present:
                v = pd.to_numeric(df[c], errors="coerce").dropna()
                if len(v) and v.nunique() <= 1:
                    add(ProxyViolation("R5", "error",
                        f"{name} column {c!r} is CONSTANT ({v.iloc[0]!r}); it carries no "
                        f"information about the unmeasured confounder."))
            if len(present) >= 2:
                sub = df[present].apply(pd.to_numeric, errors="coerce")
                cm = sub.corr().abs()
                for i, a in enumerate(present):
                    for b in present[i + 1:]:
                        r = cm.loc[a, b]
                        if pd.notna(r) and r >= corr_threshold:
                            add(ProxyViolation("R5", "warn",
                                f"{name} columns {a!r} and {b!r} are near-collinear "
                                f"(|r|={r:.3f} >= {corr_threshold}); they count as one proxy, "
                                f"not two, for the completeness condition in R3."))
    return rep


if __name__ == "__main__":  # audit every registered track
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_track as rt

    bad = 0
    for key, cfg in rt.TRACKS.items():
        rep = validate_proxies(track=key, ade_family=getattr(cfg, "ade_family", "none"),
                               x_cols=cfg.x_cols, w_cols=cfg.w_cols, z_cols=cfg.z_cols)
        print(rep.render())
        bad += len(rep.errors)
    print(f"\n{len(rt.TRACKS)} track(s) audited; {bad} error-severity violation(s)")
    raise SystemExit(1 if bad else 0)
