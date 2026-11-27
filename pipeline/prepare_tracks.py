#!/usr/bin/env python3
"""Prepare every track's cohort -- extract, profile, select proxies, check power -- at once.

Getting clopidogrel ready took an extract, a data profile, a proxy selection and a power
check, in that order, with a decision after each. Doing that eight more times by hand
guarantees the steps drift apart -- which is precisely the failure this whole round has
been about. So it is one command, one rule, one report.

PER TRACK, IN ORDER, STOPPING EARLY WHEN A STEP MAKES THE NEXT MEANINGLESS:

  1 EXTRACT     Build the cohort from BigQuery (or reuse a cached one). The universal
                proxy panel rides along, so selection needs no second query.
  2 SHAPE       n, treated, events, follow-up, censoring at the cap. An endpoint nobody
                codes shows up here as an event count near zero, before anything is fitted.
  3 GENE AXIS   Is the at-risk column actually populated? All of Us ships no CYP2C8 call,
                so three of these tracks come back with a constant-zero genotype and must
                run as drug-drug studies. That is reported, not silently absorbed.
  4 DATA        The per-column profile: fill values, unit mixing, extreme tails, constants.
  5 PROXIES     select_proxies.choose -- the same function the single-track CLI calls, so
                the rule cannot drift between them.
  6 POWER       Schoenfeld on the cohort (the marginal claim) and on EVERY genotype level
                the ladder would report -> GO / MARGIN / NO-GO. Not on the {at-risk,
                treated} 2x2 cell: these tracks do not run a difference-in-differences, so
                that cell is not the bottleneck. See classify().

WHAT IT DELIBERATELY DOES NOT DO. It fits nothing. Every number here is a count, a
correlation or a power calculation, so the whole sweep costs minutes and can run while a
fit occupies the machine.

USAGE (All of Us Workbench VM, from the repo root)
    python pipeline/prepare_tracks.py                       # the five All of Us Discovery tracks
    python pipeline/prepare_tracks.py --tracks ssri_c19i_qt,diaz_c19i_sed
    python pipeline/prepare_tracks.py --no-extract           # profile cohorts already on disk
"""
from __future__ import annotations

import argparse
import logging
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LOGGER = logging.getLogger("prepare_tracks")

# The All of Us Discovery set. The three CYP2C8 tracks -- montelukast + clopidogrel,
# ibuprofen + gemfibrozil, hydroxychloroquine + CYP2C8 inhibitor -- are NOT here: All of
# Us ships no CYP2C8 star-allele call, so their genotype axis is constant zero, and the
# preflight found their co-exposed arms are tiny anyway (409, 127 and 251 treated, with
# 3, 2 and 21 events in the co-exposed cell). They stay in the registry for VUMC, where
# CYP2C8 may be callable.
DISCOVERY_AOU = ("ssri_c19i_qt", "diaz_c19i_sed", "ppi_c19i_hypomg",
                 "amitrip_ppi_conduction", "ppi_c19ind_gibleed")


def classify(cohort_power: float, level_powers: list[float], n_usable: int) -> str:
    """Gate for a SINGLE-AXIS design, which is what the Discovery tracks actually report.

    The old gate came from the 2x2 interaction framing: it asked for 60 people and 30
    events in the {at-risk, treated} cell, because that cell is the bottleneck of a
    difference-in-differences. These tracks do not run a DiD. Genotype is a covariate and
    subgroups are reported one axis at a time, so the binding constraint is not the
    smallest 2x2 cell -- it is whether each LEVEL we intend to report can carry its own
    estimate.

    So: the marginal claim needs cohort power, and the ladder needs at least two levels
    that are individually estimable, because a single estimable level is a number with
    nothing to compare it against and the SHAPE across levels is the evidence.
    """
    chp = cohort_power if cohort_power == cohort_power else 0.0
    best = max([p for p in level_powers if p == p], default=0.0)
    if chp >= 0.80 and n_usable >= 2 and best >= 0.80:
        return "GO"
    if chp >= 0.80 and n_usable >= 2:
        return "MARGIN"
    if chp >= 0.50 or n_usable >= 2:
        return "MARGIN"
    return "NO-GO"


def _cohort_spec(track: str, information_set: str | None = None,
                 outcome_variant: str | None = None) -> dict:
    """The inputs that determine what an extraction produces, hashed into the cache key.

    A cohort CSV was reused whenever the FILE existed, with no notion of what built it. So
    raising h_cap from 90 to 135 changed the SQL, changed nothing on disk, and every track was
    then fitted on a cohort still clipped at 90 -- silently, because a stale cohort reads
    exactly like a fresh one. It surfaced only because the degeneracy guard happened to fire
    on all nine. Anything that changes the extracted rows belongs in here.
    """
    import tracks as _dt
    import run_track as _rt
    from protocol import (DEFAULT_WASHOUT, FOLLOWUP_RULE_VERSION,
                                  INFORMATION_SET_VERSION, NEW_USER_LOOKBACK_DAYS,
                                  WASHOUT_DAYS, resolve_information_set)

    iset, offsets = resolve_information_set(information_set)

    cfg = _rt.TRACKS[track]
    b = _dt.CANDIDATES.get(getattr(cfg, "legacy_key", "") or track, {})
    return {
        "h_cap": int(b.get("h_cap", cfg.horizon)),
        "substrate": sorted(str(x).lower() for x in cfg.substrate),
        "inhibitors": sorted(str(x).lower() for x in cfg.inhibitors),
        "ade_regex": b.get("ade_regex", ""),
        "at_risk": b.get("at_risk", ""),
        # EVERY EMITTED COLUMN, read off the RENDERED SQL rather than re-derived here. The
        # spec used to hash b["x"] alone, so adding visit_inpatient to tamsulosin's ctx --
        # emitted, usable as a context axis, not modelled -- left the spec identical, the
        # cache intact, and the column absent from the cohort the fit then read. Replacing
        # that with a hand-maintained union of x/w/ctx/perp/substrate only moved the drift:
        # it then missed the descriptive columns, the per-inhibitor flags and the endpoint
        # component offsets. Parsing the builder's own output cannot drift.
        "emitted_cols": (_dt.emitted_columns(
            getattr(cfg, "legacy_key", "") or track,
            information_set=information_set, outcome_variant=outcome_variant)
            if not b.get("is_existing", True) else sorted(
                {c["n"] for k in ("x", "w", "ctx", "desc") for c in b.get(k, [])}
                | {"perp_strong", "perp_moderate", "perp_weak"}
                | {f"substrate_{d}" for d in b["substrate"]})),
        "lookback_days": int(NEW_USER_LOOKBACK_DAYS),
        "default_washout": int(DEFAULT_WASHOUT),
        # FOLLOW-UP RULE VERSION. The spec hash is what decides whether a cached cohort is
        # reused, and it hashes the columns and the windows -- not the arithmetic that turns
        # dates into (time, event). When the hard-stop/soft-stop split changed that
        # arithmetic, every emitted column stayed identical, so a cached cohort built under
        # the old rule would have been silently reused and the fix would have had no effect.
        # Bump this string whenever v2_assembled_sql's follow-up algebra changes.
        "followup_rule": FOLLOWUP_RULE_VERSION,
        # INFORMATION SET. Same reasoning as followup_rule: moving the exposure window from
        # index+-10d to "started before index and active on index" changes WHO is treated and
        # WHAT the baseline covariates say, but it changes no column NAME -- so a cohort
        # extracted under one preset is byte-indistinguishable in shape from the other and
        # would be reused. The resolved offsets are hashed too, not just the preset name, so
        # editing a preset's days in place also invalidates the cache.
        "information_set": iset,
        "information_set_version": INFORMATION_SET_VERSION,
        "information_set_offsets": {k: int(v) for k, v in sorted(offsets.items())},
        # ENDPOINT VARIANT. A variant changes what `event` MEANS (magnesium testing rather
        # than hypomagnesaemia), so a cohort built under one must never be fitted as the
        # other. None is the track's primary composite endpoint.
        "outcome_variant": outcome_variant or "composite",
        "washout": {k: WASHOUT_DAYS[k] for k in
                    sorted(set(map(str.lower, cfg.substrate)) | set(map(str.lower, cfg.inhibitors))
                           & set(WASHOUT_DAYS))},
    }


def cohort_dir_suffix(information_set: str | None = None,
                      outcome_variant: str | None = None) -> str:
    """`""` for the default definition, else `__<information_set>[__<variant>]`.

    Two cohort definitions must never share a directory: the second extraction would
    overwrite the first, and both would look perfectly well-formed afterwards.
    """
    from protocol import DEFAULT_INFORMATION_SET, resolve_information_set

    parts = []
    iset, _ = resolve_information_set(information_set)
    if iset != DEFAULT_INFORMATION_SET:
        parts.append(iset)
    if outcome_variant:
        parts.append(str(outcome_variant))
    return ("__" + "__".join(parts)) if parts else ""


def _spec_is_stale(track: str, out_dir: Path,
                   information_set: str | None = None,
                   outcome_variant: str | None = None) -> tuple[bool, str]:
    """(needs_reextraction, human-readable reason)."""
    f = out_dir / "cohort_spec.json"
    want = _cohort_spec(track, information_set, outcome_variant)
    if not f.exists():
        return True, "no cohort_spec.json beside the cohort (extracted before specs were recorded)"
    try:
        have = json.loads(f.read_text())
    except Exception as exc:                                        # noqa: BLE001
        return True, f"unreadable cohort_spec.json ({str(exc)[:60]})"
    diff = [k for k in want if have.get(k) != want[k]]
    verbose_keys = ("h_cap", "at_risk", "information_set", "followup_rule",
                    "outcome_variant")
    return bool(diff), ("spec changed: " + ", ".join(
        f"{k} {have.get(k)!r} -> {want[k]!r}" if k in verbose_keys else k
        for k in diff)) if diff else (False, "")


# Tracks whose W and Z are FROZEN. Their proxies are part of a published cohort design and
# an external site must estimate the same quantity, not a locally re-optimised one: two
# estimates built on different negative controls are not a replication of each other. The
# selection that produced these ran once, on All of Us, and is recorded in the manifests and
# in docs/. Re-selection on another site's data would silently redefine the design, and the
# drift is invisible -- the run completes, the numbers look reasonable, and nothing says they
# answer a different question. --write-back is opt-in, but a guard beats a convention.
# Emptied deliberately for the v3 re-selection, which is the path this guard's own error
# message describes. The frozen panels were chosen under the PREVIOUS X (15 covariates) and
# the previous perpetrator lists; v3 changed both, so every |corr(., A|X)| and
# |corr(., Y|X,A)| in the screen is a different number and the old winners are no longer the
# rule's output. On ssri the frozen W held the 9th- and 12th-ranked candidates out of 12.
#
# Re-selecting is NOT outcome-driven: the RANKING never touches Y, and the rejection step is
# a threshold fixed in advance rather than a choice among results. What the freeze protects
# against is redefining the design silently, so the deliberate removal is recorded here.
#
# RE-ADD ALL FOUR once the v3 panels are written back, or the next --write-back will move
# them again for no stated reason.
FROZEN_PROXY_TRACKS: frozenset[str] = frozenset({
    "ssri_c19i_qt", "diaz_c19i_sed", "ppi_c19i_hypomg", "amitrip_ppi_conduction",
})


def write_back_proxies(chosen: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
                       registry: Path = Path(__file__).resolve().parent / "run_track.py") -> int:
    """Rewrite each track's w_cols/z_cols in the TrackConfig registry from the selection.

    This script used to PROPOSE proxies and print them, leaving a human to copy nine pairs of
    tuples into another file. That step was missed once already, and the failure is silent: the
    fit runs on whatever seed panel is still in the config, produces a complete set of results,
    and nothing in the output says the selection was ignored. The seed panel at the time
    contained prior_osteoarthritis_dx, an indication for seven of the nine pairs and precisely
    what the selection rule had just been written to reject.

    Each column is checked against the track's own builder output first, so a proxy the
    extraction does not emit cannot be written in.
    """
    frozen = sorted(set(chosen) & FROZEN_PROXY_TRACKS)
    if frozen:
        for k in frozen:
            LOGGER.error("[%s] REFUSING write-back: this track's W/Z are frozen as part of a "
                         "published cohort design. Re-selecting them would redefine the "
                         "design without saying so. Remove it from FROZEN_PROXY_TRACKS "
                         "deliberately if that is really intended.", k)
            chosen = {k2: v for k2, v in chosen.items() if k2 not in FROZEN_PROXY_TRACKS}

    import re as _re
    import tracks as _dt
    import run_track as _rt

    src = registry.read_text()
    n = 0
    for key, (w, z) in chosen.items():
        cfg = _rt.TRACKS.get(key)
        if cfg is None:
            LOGGER.warning("[%s] not in the registry; not written back", key); continue
        bcfg = _dt.CANDIDATES.get(cfg.legacy_key)
        if bcfg is not None:
            emitted = {c["n"] for c in bcfg["x"] + bcfg["w"] + bcfg["ctx"]} | {
                "index_year_centered", "index_quarter", "admit_dow_weekend"}
            missing = [c for c in tuple(w) + tuple(z) if c not in emitted]
            if missing:
                LOGGER.error("[%s] refusing write-back, builder never emits %s", key, missing)
                continue
        if set(w) & set(z) or set(w) & set(cfg.x_cols) or set(z) & set(cfg.x_cols):
            LOGGER.error("[%s] refusing write-back, W/Z/X overlap", key); continue
        start = src.index(f'"{key}": TrackConfig(')
        end = src.index("\n    ),\n", start) + 7
        blk = src[start:end]
        fmt = lambda nm, cols: f'{nm}=(\n            ' + ", ".join(f'"{c}"' for c in cols) + ",\n        ),"
        # ANCHORED to a field at its own 8-space indent, because the unanchored pattern
        # matched prose. A comment inside this block that merely NAMED the field -- the one
        # explaining that notes must be kept outside the tuple, of all things -- gave the
        # regex an earlier "<field>=(" to latch onto, and `[^)]*` then ran from the comment
        # through the real tuple and rewrote a span that started mid-sentence. The result
        # still had balanced-looking text and was written to disk; it failed later, at import,
        # with a paren error pointing at a line hundreds above the damage. Requiring a line
        # start and the exact indentation means only a real field can match.
        #
        # subn, not equality: re-writing a panel that is ALREADY correct produces identical
        # text, and `nb == blk` would report that success as "field not found".
        nb, nw = _re.subn(r"(?m)^ {8}w_cols=\([^)]*\),", "        " + fmt("w_cols", w),
                          blk, count=1)
        nb, nz = _re.subn(r"(?m)^ {8}z_cols=\([^)]*\),", "        " + fmt("z_cols", z),
                          nb, count=1)
        if not (nw and nz):
            LOGGER.warning("[%s] w_cols/z_cols not found; not written back", key); continue
        src = src[:start] + nb + src[end:]
        n += 1
    registry.write_text(src)
    return n


def prepare(track: str, *, cohort_root: Path, pgx_dir: Path, extract: bool,
            target_hr: float, n_w: int, n_z: int,
            information_set: str | None = None,
            outcome_variant: str | None = None) -> dict:
    import run_track as rt
    from power_preflight import power_stats
    from profile_cohort_xwz import describe
    from select_proxies import choose

    cfg = rt.TRACKS[track]
    # ONE DIRECTORY PER COHORT DEFINITION. This used to be `cohort_root / track` with no
    # notion of the preset, so extracting `pre_index_sameday` after `pre_index` landed in the
    # same place: the spec hash correctly said "stale", the cohort was re-extracted, and the
    # PRIMARY cohort was overwritten by the sensitivity one. The spec hash prevents a stale
    # cohort being USED; it cannot prevent one being destroyed.
    #
    # Suffixed only when the definition differs from the default, exactly as
    # make_variant_suffix does for run directories -- so a plain invocation keeps writing
    # where it always did and existing cohorts are still found.
    out_dir = cohort_root / (track + cohort_dir_suffix(information_set, outcome_variant))
    csv = out_dir / "cohort_model_input.csv"
    row: dict = {"track": track, "h_cap": int(cfg.horizon), "gene": "", "verdict": "",
                 "reason": "", "cohort_dir": str(out_dir)}

    # ---- 1 EXTRACT ----------------------------------------------------
    stale, why = (_spec_is_stale(track, out_dir, information_set, outcome_variant)
                  if csv.exists() else (True, "no cohort on disk"))
    if csv.exists() and stale and not extract:
        LOGGER.error("[%s] cohort on disk is STALE (%s) and --no-extract was given; "
                     "results would describe a cohort the current spec does not build", track, why)
        row.update(verdict="BLOCKED", reason=f"stale cohort: {why}")
        return row
    if extract and stale:
        if csv.exists():
            LOGGER.warning("[%s] re-extracting: %s", track, why)
            csv.unlink()
        import nccsf_engine as engine
        from google.cloud import bigquery
        aou_key = getattr(cfg, "legacy_key", "") or track
        if aou_key not in engine.TRACKS:
            row.update(verdict="BLOCKED", reason=f"no AoU extraction spec for {aou_key!r}")
            return row
        out_dir.mkdir(parents=True, exist_ok=True)
        client = bigquery.Client(project=os.environ["GOOGLE_PROJECT"])
        engine.build_or_load_cohort(client, os.environ["WORKSPACE_CDR"],
                                    os.environ.get("CDR_STORAGE_PATH"),
                                    engine.TRACKS[aou_key], out_dir, pgx_dir, resume=True,
                                    information_set=information_set,
                                    outcome_variant=outcome_variant)
        if csv.exists():
            (out_dir / "cohort_spec.json").write_text(
                json.dumps(_cohort_spec(track, information_set, outcome_variant), indent=2))
    if not csv.exists():
        row.update(verdict="BLOCKED", reason="no cohort on disk (run without --no-extract)")
        return row

    df = pd.read_csv(csv, low_memory=False)

    # ---- 2 SHAPE -------------------------------------------------------
    n = len(df)
    A = pd.to_numeric(df["A"], errors="coerce").fillna(0).to_numpy(float)
    Y = pd.to_numeric(df["event"], errors="coerce").fillna(0).to_numpy(float)
    t = pd.to_numeric(df["time"], errors="coerce").fillna(0).to_numpy(float)
    row.update(n=n, treated=int((A == 1).sum()), events=int(Y.sum()),
               event_rate=round(float(Y.mean()), 4),
               median_followup=round(float(np.median(t)), 1),
               frac_censored_at_cap=round(float(np.isclose(t[Y == 0], cfg.horizon).mean())
                                          if (Y == 0).any() else float("nan"), 3))
    missing = [c for c in dict.fromkeys(list(cfg.x_cols) + list(cfg.w_cols) + list(cfg.z_cols))
               if c not in df.columns]
    row["missing_cols"] = ";".join(missing)

    # ---- 3 GENE AXIS ---------------------------------------------------
    ar_col = cfg.at_risk_col
    row["gene"] = ar_col
    if ar_col and ar_col in df.columns:
        ar = pd.to_numeric(df[ar_col], errors="coerce").fillna(0).to_numpy(float)
        row["at_risk_frac"] = round(float((ar == 1).mean()), 4)
        gene_axis_live = float(np.nanstd(ar)) > 1e-12
    else:
        ar = np.zeros(n)
        row["at_risk_frac"] = 0.0
        gene_axis_live = False
    row["gene_axis"] = "live" if gene_axis_live else "DEAD (constant)"

    # ---- 4 DATA PROFILE ------------------------------------------------
    declared = [c for c in dict.fromkeys(list(cfg.x_cols) + list(cfg.w_cols) + list(cfg.z_cols))
                if c in df.columns]
    prof = pd.DataFrame([describe(df[c], c) for c in declared])
    flagged = prof[prof.verdict.ne("ok")] if "verdict" in prof else prof.iloc[:0]
    row["n_flagged_cols"] = len(flagged)
    row["flagged"] = ";".join(f"{r.column}[{r.verdict.split('(')[0]}]"
                              for r in flagged.itertuples())

    # ---- 5 PROXIES -----------------------------------------------------
    try:
        sel = choose(df, cfg, n_w=n_w, n_z=n_z)
        row["W"] = ",".join(sel["chosen"]["W"])
        row["Z"] = ",".join(sel["chosen"]["Z"])
        row["survey_coverage"] = (round(sel["survey_coverage"], 3)
                                  if sel["survey_coverage"] == sel["survey_coverage"] else np.nan)
        row["completeness"] = ("OK" if len(sel["chosen"]["Z"]) >= len(sel["chosen"]["W"])
                               else "FAILS")
        row["_tables"] = sel["tables"]
    except Exception as exc:  # noqa: BLE001 -- one track must not stop the sweep
        row.update(W="", Z="", completeness="ERROR", reason=f"proxy selection: {exc}")

    # ---- 6 POWER -------------------------------------------------------
    coh = power_stats(int(Y.sum()), int((A == 1).sum()), n, target_hr=target_hr)
    row["cohort_power"] = round(coh["power_at_target"], 3) if coh["power_at_target"] == coh["power_at_target"] else np.nan
    row["cohort_mdes_hr"] = round(coh["mdes_hr"], 2) if coh["mdes_hr"] == coh["mdes_hr"] else np.nan
    if gene_axis_live:
        # Power for every level we would REPORT, not for one 2x2 cell. A level is usable
        # when its own events and treated count can carry an estimate.
        levels: list[tuple[str, np.ndarray]] = []
        for name, spec in cfg.gene_levels:
            col = spec.split(":")[0].split(">")[0].split("<")[0].split("=")[0].strip()
            if col not in df.columns:
                continue
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            if ":" in spec:
                lo, hi = spec.split(":")[1].strip("[]").split(",")
                mask = (v >= float(lo)) & (v <= float(hi))
            elif ">=" in spec:
                mask = v >= float(spec.split(">=")[1])
            else:
                mask = v == 1
            levels.append((name, mask))
        lvl_rows, powers, usable = [], [], 0
        for name, m in levels:
            ev, trt, nn = int(Y[m].sum()), int((A[m] == 1).sum()), int(m.sum())
            st = power_stats(ev, trt, nn, target_hr=target_hr)
            p = st["power_at_target"]
            powers.append(p)
            ok = ev >= 30 and trt >= 20
            usable += int(ok)
            lvl_rows.append(f"{name}:n={nn},trt={trt},ev={ev},pw="
                            + (f"{p:.2f}" if p == p else "-") + ("" if ok else "*"))
        row["gene_levels"] = " ".join(lvl_rows)
        row["n_levels_usable"] = usable
        row["best_level_power"] = round(max([p for p in powers if p == p], default=0.0), 3)
        row["verdict"] = classify(row["cohort_power"], powers, usable)
    else:
        # No usable genotype: the DDGI question cannot be asked, but the drug-drug one can.
        row["gene_levels"] = ""
        row["n_levels_usable"] = 0
        row["best_level_power"] = np.nan
        row["verdict"] = ("GO(DDI-only)" if (row["cohort_power"] or 0) >= 0.80
                          else "MARGIN(DDI-only)" if int(Y[A == 1].sum()) >= 10 else "NO-GO")
        row["reason"] = (row["reason"] + "; " if row["reason"] else "") + \
            f"{ar_col} is constant -- no genotype axis; run with --at-risk-col ''"
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default=",".join(DISCOVERY_AOU))
    ap.add_argument("--cohort-root", type=Path, default=Path("aou_cohorts_v2"))
    ap.add_argument("--pgx-dir", type=Path, default=Path("aou_cohorts/_pgx"))
    ap.add_argument("--no-extract", dest="extract", action="store_false",
                    help="use cohorts already on disk; do not query BigQuery")
    ap.add_argument("--target-hr", type=float, default=1.5)
    ap.add_argument("--n-w", type=int, default=3)
    ap.add_argument("--n-z", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=Path("aou_cohorts_v2/_prep"))
    ap.add_argument("--write-back", action="store_true",
                    help="write the selected W/Z into run_track.TrackConfig. Without this the fit uses whatever panel is already in the config, silently.")
    from protocol import INFORMATION_SETS
    ap.add_argument("--information-set", default=None, choices=sorted(INFORMATION_SETS),
                    help="baseline-window preset (protocol.INFORMATION_SETS): "
                         "pre_index (primary) | pre_index_sameday | legacy_pm10 (default, "
                         "reproduces the published +-10d/+-7d windows). Hashed into "
                         "cohort_spec.json, so switching forces re-extraction.")
    ap.add_argument("--outcome-variant", default=None,
                    help="alternative ENDPOINT declared in tracks "
                         "(`outcome_variants`), e.g. mg_test on ppi_c19i_hypomg: magnesium "
                         "TESTING as the outcome instead of hypomagnesaemia. Hashed into "
                         "cohort_spec.json; omit for the track's primary composite.")
    ap.add_argument("--detail", action="store_true",
                    help="also print each track's full candidate tables")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 250)

    keys = [k.strip() for k in args.tracks.split(",") if k.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in keys:
        print("\n" + "#" * 118)
        print(f"# {k}")
        print("#" * 118)
        try:
            r = prepare(k, cohort_root=args.cohort_root, pgx_dir=args.pgx_dir,
                        extract=args.extract, target_hr=args.target_hr,
                        n_w=args.n_w, n_z=args.n_z,
                        information_set=args.information_set,
                        outcome_variant=args.outcome_variant)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            r = {"track": k, "verdict": "ERROR", "reason": str(exc)[:200]}
        tables = r.pop("_tables", None)
        for label, keys_ in (("shape", ("n", "treated", "events", "event_rate",
                                        "median_followup", "frac_censored_at_cap")),
                             ("gene", ("gene", "gene_axis", "at_risk_frac")),
                             ("data", ("n_flagged_cols", "flagged", "missing_cols")),
                             ("proxies", ("W", "Z", "completeness", "survey_coverage")),
                             ("power", ("cohort_power", "cohort_mdes_hr",
                                        "n_levels_usable", "best_level_power")),
                             ("levels", ("gene_levels",))):
            vals = {kk: r.get(kk) for kk in keys_ if r.get(kk) not in (None, "")}
            if vals:
                print(f"  {label:8s} " + "  ".join(f"{kk}={vv}" for kk, vv in vals.items()))
        print(f"  VERDICT  {r.get('verdict')}" + (f"   [{r['reason']}]" if r.get("reason") else ""))
        if args.detail and tables:
            for role in ("W", "Z"):
                print(f"\n  --- {role} candidates ---")
                print(tables[role].to_string(index=False))
        rows.append(r)

    tab = pd.DataFrame(rows)
    print("\n" + "=" * 118)
    print("SUMMARY -- all tracks")
    print("=" * 118)
    show = [c for c in ("track", "n", "treated", "events", "event_rate", "gene_axis",
                        "at_risk_frac", "cohort_power", "n_levels_usable",
                        "best_level_power", "completeness", "n_flagged_cols", "verdict")
            if c in tab.columns]
    print(tab[show].to_string(index=False))
    dest = args.out_dir / "prepare_tracks.csv"
    tab.to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    label = "SELECTED proxies (written into the registry)" if args.write_back else \
            "PROPOSED proxies -- NOT written anywhere; the fit will use the panel already in " \
            "TrackConfig unless you pass --write-back"
    print(f"\n# {label}")
    for r in rows:
        if r.get("W"):
            print(f"  {r['track']:30s} W=({r['W']})  Z=({r['Z']})")

    if args.write_back:
        chosen = {r["track"]: (tuple(r["W"].split(",")), tuple(r["Z"].split(",")))
                  for r in rows if r.get("W") and r.get("Z")}
        n = write_back_proxies(chosen)
        print(f"\nwrote W/Z into {n}/{len(chosen)} TrackConfig(s) in run_track.py")
        if n != len(chosen):
            print("  !! some tracks were REFUSED -- see the errors above; do not fit until fixed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
