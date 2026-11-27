#!/usr/bin/env python3
"""Canonical All of Us PGx file locations. One dict, imported everywhere.

WHY THIS FILE EXISTS. There were three copies of this mapping -- one in the runner, one in
aou_ddgi5_preflight, one merged on top in aou_candidate_preflight -- and All of Us renamed
CYP2D6's file in v9 to `cyp2d6_cohort_foxtrot_results.tsv`. Fixing the runner's copy left
the other two stale, so a screen of seventeen candidates silently reported "NO GENOTYPED
PERSONS" for all five CYP2D6 tracks: oxycodone (136,006 substrate users, 13,269 co-exposed,
1,820 events), ondansetron (175,312), metoprolol (61,403), tamsulosin, carvedilol. The five
largest candidates in the set, lost to a filename.

The failure mode is what makes it worth a module: a missing PGx file does not raise. It
warns, the genotype columns come back absent, sanitize_features fills them with zeros, and
the track reports a dead gene axis that looks exactly like a real one.

Paths are relative to CDR_STORAGE_PATH (gs://vwb-aou-datasets-controlled/v9 in RW 2.0).
A tuple means "try these in order" -- used where All of Us has moved a gene between
concordance tiers across releases, or renamed the caller. Verified against the v9
high_concordance and low_concordance listings on 2026-08-02.
"""
from __future__ import annotations

_HIGH = "wgs/short_read/snpindel/aux/pgx/high_concordance"
_LOW = "wgs/short_read/snpindel/aux/pgx/low_concordance"

PGX_REMOTE: dict[str, tuple[str, ...]] = {
    # --- confirmed in the v9 high_concordance listing ---
    "abcg2":   (f"{_HIGH}/abcg2_cohort_results.tsv", f"{_LOW}/abcg2_cohort_results.tsv"),
    "cyp2c9":  (f"{_HIGH}/cyp2c9_cohort_results.tsv",),
    # v9 renamed this to the Foxtrot caller's output; the v8 name is kept as a fallback.
    "cyp2d6":  (f"{_HIGH}/cyp2d6_cohort_foxtrot_results.tsv",
                f"{_HIGH}/cyp2d6_cohort_results.tsv"),
    "cyp2b6":  (f"{_HIGH}/cyp2b6_cohort_results.tsv",),
    "cyp3a5":  (f"{_LOW}/cyp3a5_cohort_results.tsv", f"{_HIGH}/cyp3a5_cohort_results.tsv"),
    "cyp4f2":  (f"{_LOW}/cyp4f2_cohort_results.tsv", f"{_HIGH}/cyp4f2_cohort_results.tsv"),
    "g6pd":    (f"{_HIGH}/g6pd_cohort_results.tsv",),
    "nudt15":  (f"{_HIGH}/nudt15_cohort_results.tsv",),
    "tpmt":    (f"{_HIGH}/tpmt_cohort_results.tsv",),
    "ugt1a1":  (f"{_HIGH}/ugt1a1_cohort_results.tsv",),
    "vkorc1":  (f"{_HIGH}/vkorc1_cohort_results.tsv",),
    "cacna1s": (f"{_HIGH}/cacna1s_cohort_results.tsv",),
    "cftr":    (f"{_HIGH}/cftr_cohort_results.tsv",),
    "ryr1":    (f"{_HIGH}/ryr1_cohort_results.tsv",),
    # rs12777823 in the CYP2C cluster -- a warfarin-dose marker, NOT a CYP2C8 star allele.
    "2c_cluster": (f"{_HIGH}/2c_cluster_cohort_results.tsv",),
    # --- low concordance: calls are noisier, so a PGx contrast built on these is
    # attenuated toward the null by non-differential misclassification ---
    "cyp2c19": (f"{_LOW}/cyp2c19_cohort_results.tsv", f"{_HIGH}/cyp2c19_cohort_results.tsv"),
    "dpyd":    (f"{_LOW}/dpyd_cohort_results.tsv",),
    "slco1b1": (f"{_LOW}/slco1b1_cohort_results.tsv", f"{_HIGH}/slco1b1_cohort_results.tsv"),
}
