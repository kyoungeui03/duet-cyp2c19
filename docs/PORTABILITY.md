# Portability: All of Us to VUMC

One builder emits both sites. It takes the CDR as a parameter and reads only standard OMOP CDM tables, so `sql/vumc/` reproduces the same cohort rather than a similar one. Two things need attention and one is already handled.

## 1. Genotype

Genotype is **not in the cohort SQL**; it is joined onto the extract by `person_id`. BioVU supplies ONE column per gene — the activity score — and the rest are **derived from it**. `run_track` does not derive them: it reads them, and `load_cohort` raises if any is absent. Derive them when you join.

### Supply this

- **`cyp2c19_activity`** — the **CPIC activity score**, on the CPIC scale, not a local recoding. The genotype ladders in `TRACKS.md` are cut from it and the cut-points are literal.

### Then derive these, exactly

```python
df['cyp2c19_lof']        = df['cyp2c19_activity'].between(0.5, 1.0, inclusive='both').astype(float)
df['cyp2c19_functional'] = (df['cyp2c19_activity'] >= 0.5).astype(float)
```

> **`cyp2c19_lof` is not what its name says, and this is the one place a silent wrong answer can enter.** The name is legacy. Its current definition is activity in [0.5, 1.0] — that is **NM + IM, the metabolizers who still have CYP2C19 for an inhibitor to knock down**, which is the at-risk group under the phenoconversion hypothesis. It is *not* loss-of-function carriage. Supplying a genuine LoF flag under this name inverts the at-risk stratum (PM/IM instead of NM/IM) and the run will **not** error — it will just answer a different question. Derive it with the line above rather than mapping a BioVU column onto the name.

`cyp2c19_functional` (activity >= 0.5, i.e. everyone above the enzymatic floor) is the at-risk axis for `ppi_c19i_hypomg` only, where the PPI is itself the substrate: a PM already clears it slowly, so there is no reserve for an inhibitor to take away.


## 2. Survey-derived columns — already substituted

All of Us answers insurance and language from its participant survey, in `observation`. VUMC has the same facts in standard OMOP places, and `sql/vumc/` reads them there. Nothing to decide; this table is here so the substitution is on the record.

| column | All of Us source | VUMC source | used as Z by |
|---|---|---|---|
| `education_college` | `observation` survey answer | **no counterpart — omitted** | amitrip_ppi_conduction |
| `insurance_medicaid` | `observation` survey answer | `payer_plan_period` spanning index; `payer_concept_id` or `payer_source_value` | clop_ppi_mace |
| `insurance_private` | `observation` survey answer | `payer_plan_period` spanning index; commercial/private/employer/HMO/PPO | amitrip_ppi_conduction, ssri_c19i_qt |
| `language_english` | `observation` survey answer | `person.language_concept_id` or `language_source_value` | amitrip_ppi_conduction, diaz_c19i_sed, ssri_c19i_qt, ppi_c19i_hypomg |
| `survey_answered` | survey coverage diagnostic | **no counterpart — omitted** | — |

The two omitted columns are not used as W or Z by any reported track; they were candidates in the proxy panel, so VUMC's panel is two candidates smaller. They are OMITTED rather than filled with a constant, because a zero-variance column still looks like a real covariate to `select_proxies` and can be chosen as a proxy that carries no information.

Payer standardisation is uneven between sites, so the payer match tests `payer_concept_id` **and** `payer_source_value` — the source string is often the only place the plan type survives. Check the realised prevalence before trusting it; `prepare_tracks.py` prints it, and a near-zero column should be dropped and Z re-selected rather than used.

**If a substitute turns out to be unusable**, the defensible move is to re-run `select_proxies.py` on the VUMC extract and let the same pre-specified rule choose Z from what VUMC has. The rule stays fixed even where the realised Z differs, which is far better than hand-picking a replacement. Record the realised Z either way — it belongs in the methods.

## 3. SQL dialect

The emitted SQL is BigQuery: backtick-quoted `` `{cdr}.table` `` identifiers, plus `EXTRACT`, `DATE_DIFF`, `SAFE_CAST`, `REGEXP_CONTAINS` and `QUALIFY ROW_NUMBER()`. On another engine these need translating; `QUALIFY` has no standard equivalent and becomes a windowed subquery. The logic is otherwise plain OMOP.
