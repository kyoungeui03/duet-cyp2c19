#!/usr/bin/env python3
"""Render every track's cohort SQL for both sites, and the per-track specification.

WHY GENERATED AND NOT WRITTEN. A specification that is typed by hand drifts from the code
the moment anyone edits a track, and the drift is invisible: the collaborator runs what the
document says and reports a number that cannot be compared to ours. Everything here is read
out of `run_track.TRACKS` and `tracks.CANDIDATES` at build time, so regenerating
after any registry change produces a document that is correct by construction.

WHAT PORTS AND WHAT DOES NOT. All tracks are built by `build_v2_cohort_sql`, which takes
the CDR as a parameter and touches only standard OMOP CDM tables -- concept,
condition_occurrence, measurement, visit_occurrence, drug_exposure, observation. That is the
whole reason this is a one-parameter port rather than a rewrite.

Three things do not port, and each is called out in its own section of the output rather than
left for the collaborator to discover:

  1  GENOTYPE is not in the SQL at all. `merge_pgx()` joins it downstream, so BioVU supplies
     the same derived columns under the same names. That contract is written out per gene.
  2  AoU SURVEY columns (language, insurance, education) come from All of Us's participant
     survey and have no counterpart in a health-system CDR. Several tracks use them as Z, so
     the tracks that do are listed explicitly with what has to replace them.
  3  BigQuery BACKTICK quoting and a handful of BigQuery functions. Noted for translation.

USAGE
    python pipeline/render_sql.py            # writes sql/{aou,vumc}/ and docs/
    python pipeline/render_sql.py --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO / "pipeline"), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Information-set presets the SQL is rendered under (protocol.py).
from protocol import INFORMATION_SETS

# THE FOUR v3 DISCOVERY TRACKS, in the order they are reported (smallest cohort first, which
# is also the order they were run on All of Us).
#
# This list used to name ten tracks. Six were CYP2D6 and are PAUSED -- BioVU cannot call
# CYP2D6 without BAM/CRAM plus Cyrius, so shipping them would ask for something the site
# cannot deliver. `ppi_c19ind_gibleed` is an INDUCER track: a different mechanism, a
# different direction of effect, and it was dropped from this paper deliberately.
# `clop_ppi_mace` rides along because the site runs it in the same pass, but it is a
# SEPARATE PAPER and a separate FDR family -- it is not a fifth discovery track. Its
# perpetrator set is the two PPIs the FDA clopidogrel label names to avoid, not the
# nine-drug CYP2C19 set the discovery tracks share, and its |X| is 15 rather than 20.
#
# The four discovery tracks are exactly what ran on All of Us under the v3 design: one
# FDA-derived perpetrator set, |X| = 20 on every track, W/Z re-selected on the re-extracted
# cohorts and frozen.
TRACKS = [
    "amitrip_ppi_conduction",
    "diaz_c19i_sed",
    "ssri_c19i_qt",
    "ppi_c19i_hypomg",
    "clop_ppi_mace",
]

# Columns All of Us derives from its participant survey. A health-system CDR has no survey,
# so any track using one of these needs a substitute agreed in advance -- not a silent drop,
# because Z is the instrument side of the proximal design and dropping one changes the
# estimator, not just the covariate list.
AOU_SURVEY_COLS = {
    "language_english", "insurance_private", "insurance_medicaid",
    "education_college", "survey_answered",
}


def collect():
    import run_track as rt
    import tracks as v2
    from protocol import (WASHOUT_DAYS, NEW_USER_LOOKBACK_DAYS,
                                  FOLLOWUP_RULE_VERSION)

    out = []
    for key in TRACKS:
        cfg = rt.TRACKS[key]
        lk = getattr(cfg, "legacy_key", "") or key
        b = v2.CANDIDATES[lk]
        gene = b["gene"]
        pgx = v2.PGX_BY_GENE[gene]
        wash = {d: WASHOUT_DAYS.get(d) for d in b["inhibitors"]}
        out.append(dict(
            track=key, builder_key=lk, label=cfg.label, gene=gene,
            at_risk_col=b["at_risk"], ade_family=cfg.ade_family, ade_regex=b["ade_regex"],
            substrate=list(b["substrate"]), perpetrators=list(b["inhibitors"]),
            perpetrator_washout_days=wash,
            substrate_washout_days={d: WASHOUT_DAYS.get(d) for d in b["substrate"]},
            horizon_days=cfg.horizon, h_cap_days=int(b["h_cap"]),
            new_user_lookback_days=int(NEW_USER_LOOKBACK_DAYS),
            x_cols=list(cfg.x_cols), w_cols=list(cfg.w_cols), z_cols=list(cfg.z_cols),
            context_cols=list(cfg.context_cols),
            gene_levels=[list(g) for g in cfg.gene_levels],
            nc_population_level=getattr(cfg, "nc_population_level", None),
            pgx_columns_required=list(pgx["x_pgx"]),
            aou_survey_dependencies=sorted(
                (set(cfg.w_cols) | set(cfg.z_cols) | set(cfg.x_cols)) & AOU_SURVEY_COLS),
            n_boot=getattr(cfg, "n_boot", None),
            resample_scheme=cfg.resample_scheme,
            subgroup_estimands=list(cfg.subgroup_estimands),
            report_did=cfg.report_did,
        ))
    return out


def write_sql(dest: Path) -> list[str]:
    """Emit each track's cohort SQL for both sites and every information set.

    Two site flavours from one builder. They differ in exactly one place -- the columns All
    of Us derives from its participant survey, which VUMC reads from payer_plan_period and
    person instead. Everything else is identical by construction, which is the point: the
    collaborator runs `sql/vumc/` and gets the same cohort, not a similar one.

    THREE information sets per track, one file each, because the primary/sensitivity contrast
    has to be run at the external site too -- a primary analysis whose sensitivity analyses
    exist only on All of Us has not been replicated. The preset is in the FILENAME and in the
    SQL's own header comment, so a file cannot be run under the wrong label.
    """
    import tracks as v2
    import run_track as rt
    from protocol import INFORMATION_SETS
    written = []
    for site in ("aou", "vumc"):
        d = dest / site
        d.mkdir(parents=True, exist_ok=True)
        # Clear the directory first. Renaming the files from `<track>.sql` to
        # `<track>.<preset>.sql` left the old unsuffixed files sitting in the package, and an
        # unsuffixed file is the one thing a reader cannot tell the windows of -- it would be
        # run as "the SQL" and silently be legacy_pm10. Any stale name goes.
        for stale in sorted(d.glob("*.sql")) + sorted(d.glob("*.ERROR.txt")):
            stale.unlink()
        for key in TRACKS:
            lk = getattr(rt.TRACKS[key], "legacy_key", "") or key
            # None = the track's primary composite endpoint; a named variant swaps the
            # endpoint (magnesium TESTING instead of hypomagnesaemia) and is a separate
            # extraction, so it gets its own file rather than a flag on the primary one.
            variants = [None] + sorted(v2.CANDIDATES[lk].get("outcome_variants") or {})
            for iset in sorted(INFORMATION_SETS):
                for ov in variants:
                    stem = f"{key}.{iset}" + (f".{ov}" if ov else "")
                    try:
                        sql = v2.build_v2_cohort_sql("{cdr}", lk, site=site,
                                                    information_set=iset,
                                                    outcome_variant=ov)
                    except Exception as exc:                        # noqa: BLE001
                        (d / f"{stem}.ERROR.txt").write_text(f"{type(exc).__name__}: {exc}\n")
                        written.append(f"{site}/{stem}: FAILED ({exc})")
                        continue
                    (d / f"{stem}.sql").write_text(sql)
                    written.append(f"{site}/{stem}: {len(sql.splitlines())} lines")
    return written


def spec_md(rows: list[dict]) -> str:
    L = ["# Per-track specification",
         "",
         "Generated from the registries; regenerate with "
         "`python pipeline/render_sql.py` after any track edit.",
         "",
         "Sign convention throughout: tau = S1(h) - S0(h). **Negative is harm.** Death CENSORS "
         "(net risk); competing risk is not used.",
         ""]
    for r in rows:
        L += [f"## {r['track']}", "",
              f"{r['label']}", "",
              "| field | value |", "|---|---|",
              f"| gene | `{r['gene']}` |",
              f"| at-risk column | `{r['at_risk_col']}` |",
              f"| substrate | {', '.join(r['substrate'])} |",
              f"| perpetrators | {', '.join(r['perpetrators'])} |",
              f"| horizon h | **{r['horizon_days']} d** |",
              f"| h_cap | {r['h_cap_days']} d |",
              f"| ADE family | `{r['ade_family']}` |",
              f"| bootstrap | B={r['n_boot']}, {r['resample_scheme']} resampling |",
              f"| subgroup estimands | {', '.join(r['subgroup_estimands'])} |",
              f"| DiD reported | {r['report_did']} |",
              "",
              f"**ADE regex** — `{r['ade_regex']}`", "",
              f"**Perpetrator washout (5 x t½, days)** — "
              + ", ".join(f"{k} {v}" for k, v in r["perpetrator_washout_days"].items()), "",
              f"**X ({len(r['x_cols'])})** — " + ", ".join(f"`{c}`" for c in r["x_cols"]), "",
              f"**W ({len(r['w_cols'])})** negative-control outcomes — "
              + ", ".join(f"`{c}`" for c in r["w_cols"]), "",
              f"**Z ({len(r['z_cols'])})** negative-control exposures — "
              + ", ".join(f"`{c}`" for c in r["z_cols"]), "",
              f"**Context axes ({len(r['context_cols'])})** — "
              + ", ".join(f"`{c}`" for c in r["context_cols"]), "",
              f"**Genotype ladder** — "
              + "; ".join(f"{a} = `{b}`" for a, b in r["gene_levels"]), "",
              f"**PGx columns BioVU must supply** — "
              + ", ".join(f"`{c}`" for c in r["pgx_columns_required"]), ""]
        if r["nc_population_level"]:
            L += [f"**Negative-control population** — `{r['nc_population_level']}`. "
                  "The stratum in which the pharmacokinetic mechanism cannot operate; a "
                  "non-null effect there is residual confounding, not interaction.", ""]
        if r["aou_survey_dependencies"]:
            L += [f"> **PORTABILITY — this track uses All of Us survey columns**: "
                  + ", ".join(f"`{c}`" for c in r["aou_survey_dependencies"])
                  + ". These have no CDR counterpart. See `PORTABILITY.md`; a substitute must "
                    "be agreed before running, not dropped silently.", ""]
        L += ["---", ""]
    return "\n".join(L)


def portability_md(rows: list[dict]) -> str:
    users = {c: [r["track"] for r in rows if c in r["aou_survey_dependencies"]]
             for c in sorted(AOU_SURVEY_COLS)}
    users = {k: v for k, v in users.items() if v}
    genes = sorted({r["gene"] for r in rows})
    pgx = {g: sorted({c for r in rows if r["gene"] == g for c in r["pgx_columns_required"]})
           for g in genes}
    L = ["# Portability: All of Us to VUMC", "",
         "One builder emits both sites. It takes the CDR as a parameter and reads only "
         "standard OMOP CDM tables, so `sql/vumc/` reproduces the same cohort rather than a "
         "similar one. Two things need attention and one is already handled.", "",
         "## 1. Genotype", "",
         "Genotype is **not in the cohort SQL**; it is joined onto the extract by "
         "`person_id`. BioVU supplies ONE column per gene — the activity score — and the "
         "rest are **derived from it**. `run_track` does not derive them: it reads them, "
         "and `load_cohort` raises if any is absent. Derive them when you join.", "",
         "### Supply this", "",
         "- **`cyp2c19_activity`** — the **CPIC activity score**, on the CPIC scale, not a "
         "local recoding. The genotype ladders in `TRACKS.md` are cut from it and the "
         "cut-points are literal.", "",
         "### Then derive these, exactly", "",
         "```python",
         "df['cyp2c19_lof']        = df['cyp2c19_activity'].between(0.5, 1.0, "
         "inclusive='both').astype(float)",
         "df['cyp2c19_functional'] = (df['cyp2c19_activity'] >= 0.5).astype(float)",
         "```", "",
         "> **`cyp2c19_lof` is not what its name says, and this is the one place a silent "
         "wrong answer can enter.** The name is legacy. Its current definition is "
         "activity in [0.5, 1.0] — that is **NM + IM, the metabolizers who still have "
         "CYP2C19 for an inhibitor to knock down**, which is the at-risk group under the "
         "phenoconversion hypothesis. It is *not* loss-of-function carriage. Supplying a "
         "genuine LoF flag under this name inverts the at-risk stratum (PM/IM instead of "
         "NM/IM) and the run will **not** error — it will just answer a different "
         "question. Derive it with the line above rather than mapping a BioVU column onto "
         "the name.", "",
         "`cyp2c19_functional` (activity >= 0.5, i.e. everyone above the enzymatic floor) is "
         "the at-risk axis for `ppi_c19i_hypomg` only, where the PPI is itself the "
         "substrate: a PM already clears it slowly, so there is no reserve for an inhibitor "
         "to take away.", ""]
    L += ["",
          "## 2. Survey-derived columns — already substituted", "",
          "All of Us answers insurance and language from its participant survey, in "
          "`observation`. VUMC has the same facts in standard OMOP places, and `sql/vumc/` "
          "reads them there. Nothing to decide; this table is here so the substitution is on "
          "the record.", "",
          "| column | All of Us source | VUMC source | used as Z by |", "|---|---|---|---|"]
    src = {
        "insurance_medicaid": ("`observation` survey answer",
                               "`payer_plan_period` spanning index; `payer_concept_id` "
                               "or `payer_source_value`"),
        "insurance_private": ("`observation` survey answer",
                              "`payer_plan_period` spanning index; commercial/private/"
                              "employer/HMO/PPO"),
        "language_english": ("`observation` survey answer",
                             "`person.language_concept_id` or `language_source_value`"),
        "education_college": ("`observation` survey answer", "**no counterpart — omitted**"),
        "survey_answered": ("survey coverage diagnostic", "**no counterpart — omitted**"),
    }
    for c in sorted(AOU_SURVEY_COLS):
        a, v = src[c]
        who = ", ".join(users.get(c, [])) or "—"
        L.append(f"| `{c}` | {a} | {v} | {who} |")
    L += ["",
          "The two omitted columns are not used as W or Z by any reported track; they were "
          "candidates in the proxy panel, so VUMC's panel is two candidates smaller. They are "
          "OMITTED rather than filled with a constant, because a zero-variance column still "
          "looks like a real covariate to `select_proxies` and can be chosen as a proxy that "
          "carries no information.", "",
          "Payer standardisation is uneven between sites, so the payer match tests "
          "`payer_concept_id` **and** `payer_source_value` — the source string is often the "
          "only place the plan type survives. Check the realised prevalence before trusting "
          "it; `prepare_tracks.py` prints it, and a near-zero column should be dropped and Z "
          "re-selected rather than used.", "",
          "**If a substitute turns out to be unusable**, the defensible move is to re-run "
          "`select_proxies.py` on the VUMC extract and let the same pre-specified rule choose "
          "Z from what VUMC has. The rule stays fixed even where the realised Z differs, which "
          "is far better than hand-picking a replacement. Record the realised Z either way — "
          "it belongs in the methods.", "",
          "## 3. SQL dialect", "",
          "The emitted SQL is BigQuery: backtick-quoted `` `{cdr}.table` `` identifiers, plus "
          "`EXTRACT`, `DATE_DIFF`, `SAFE_CAST`, `REGEXP_CONTAINS` and `QUALIFY ROW_NUMBER()`. "
          "On another engine these need translating; `QUALIFY` has no standard equivalent and "
          "becomes a windowed subquery. The logic is otherwise plain OMOP.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO,
                    help="writes <out>/sql/{aou,vumc}/ and <out>/docs/")
    a = ap.parse_args(argv)

    rows = collect()
    a.out.mkdir(parents=True, exist_ok=True)
    sql_report = write_sql(a.out / "sql")
    docs = a.out / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "tracks.json").write_text(json.dumps(rows, indent=2) + "\n")
    (docs / "TRACKS.md").write_text(spec_md(rows))
    (docs / "PORTABILITY.md").write_text(portability_md(rows))

    print(f"wrote {a.out}")
    for s in sql_report:
        print(f"  sql/{s}")
    dep = [r["track"] for r in rows if r["aou_survey_dependencies"]]
    print(f"\n  {len(rows)} tracks; {len(dep)} depend on All of Us survey columns: {dep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
