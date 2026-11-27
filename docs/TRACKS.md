# Per-track specification

Generated from the registries; regenerate with `python pipeline/render_sql.py` after any track edit.

Sign convention throughout: tau = S1(h) - S0(h). **Negative is harm.** Death CENSORS (net risk); competing risk is not used.

## amitrip_ppi_conduction

tertiary-amine TCAs + CYP2C19 inhibitor -> anticholinergic / CNS / falls

| field | value |
|---|---|
| gene | `cyp2c19` |
| at-risk column | `cyp2c19_lof` |
| substrate | amitriptyline, clomipramine, doxepin, imipramine, trimipramine |
| perpetrators | fluconazole, fluvoxamine, ticlopidine, cenobamate, felbamate, voriconazole, omeprazole, pirtobrutinib |
| horizon h | **90 d** |
| h_cap | 135 d |
| ADE family | `anticholinergic` |
| bootstrap | B=1000, dirichlet resampling |
| subgroup estimands | CATE |
| DiD reported | False |

**ADE regex** — `(^|[^a-z])fall([^a-z]|$)|falls|falling|fracture|syncope|orthostatic hypotension|delirium|altered mental|acute confusion|urinary retention|paralytic ileus|angle.closure glaucoma`

**Perpetrator washout (5 x t½, days)** — fluconazole 6, fluvoxamine 4, ticlopidine 25, cenobamate None, felbamate 5, voriconazole 2, omeprazole 1, pirtobrutinib None

**X (21)** — `age`, `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `prior_med_count_log`, `prior_visit_count_log`, `cyp2c19_activity`, `anticholinergic_concurrent`, `opioid_concurrent`, `benzodiazepine_concurrent`, `dementia`, `depression_dx`, `gerd_dx`, `cyp2d6_inhibitor_concurrent`, `egfr_baseline`, `egfr_baseline_measured`

**W (3)** negative-control outcomes — `prior_dermatitis_dx`, `screening_mammography_prior`, `prior_cataract_dx`

**Z (3)** negative-control exposures — `language_english`, `insurance_private`, `education_college`

**Context axes (18)** — `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `anticholinergic_concurrent`, `opioid_concurrent`, `benzodiazepine_concurrent`, `dementia`, `depression_dx`, `gerd_dx`, `cyp2d6_inhibitor_concurrent`, `age>=65`, `age>=75`, `substrate_amitriptyline`

**Genotype ladder** — PM = `cyp2c19_activity:[0,0.25]`; IM = `cyp2c19_activity:[0.26,0.75]`; NM = `cyp2c19_activity:[0.76,1.25]`; RM_UM = `cyp2c19_activity>=1.5`; NM_IM = `cyp2c19_lof`

**PGx columns BioVU must supply** — `cyp2c19_activity`, `cyp2c19_lof`

**Negative-control population** — `PM`. The stratum in which the pharmacokinetic mechanism cannot operate; a non-null effect there is residual confounding, not interaction.

> **PORTABILITY — this track uses All of Us survey columns**: `education_college`, `insurance_private`, `language_english`. These have no CDR counterpart. See `PORTABILITY.md`; a substitute must be agreed before running, not dropped silently.

---

## diaz_c19i_sed

diazepam + CYP2C19 inhibitor -> oversedation/falls (CYP2C19)

| field | value |
|---|---|
| gene | `cyp2c19` |
| at-risk column | `cyp2c19_lof` |
| substrate | diazepam |
| perpetrators | fluconazole, fluoxetine, fluvoxamine, ticlopidine, cenobamate, felbamate, voriconazole, omeprazole, pirtobrutinib |
| horizon h | **60 d** |
| h_cap | 90 d |
| ADE family | `sedation_falls` |
| bootstrap | B=1000, dirichlet resampling |
| subgroup estimands | CATE |
| DiD reported | False |

**ADE regex** — `(^|[^a-z])fall([^a-z]|$)|falls|falling|fracture|syncope|sedation|altered mental|delirium|somnolence|respiratory depress|stupor`

**Perpetrator washout (5 x t½, days)** — fluconazole 6, fluoxetine 45, fluvoxamine 4, ticlopidine 25, cenobamate None, felbamate 5, voriconazole 2, omeprazole 1, pirtobrutinib None

**X (22)** — `age`, `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `prior_med_count_log`, `prior_visit_count_log`, `cyp2c19_activity`, `other_benzodiazepine_concurrent`, `opioid_concurrent`, `z_hypnotic_concurrent`, `dementia`, `gerd_dx`, `depression_dx`, `alt_baseline_log`, `albumin_baseline`, `alt_baseline_log_measured`, `albumin_baseline_measured`

**W (3)** negative-control outcomes — `screening_mammography_prior`, `prior_dermatitis_dx`, `dental_visit_prior`

**Z (3)** negative-control exposures — `index_year_centered`, `index_fill_ge90d`, `language_english`

**Context axes (16)** — `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `other_benzodiazepine_concurrent`, `opioid_concurrent`, `z_hypnotic_concurrent`, `dementia`, `gerd_dx`, `depression_dx`, `age>=65`, `age>=75`

**Genotype ladder** — PM = `cyp2c19_activity:[0,0.25]`; IM = `cyp2c19_activity:[0.26,0.75]`; NM = `cyp2c19_activity:[0.76,1.25]`; RM_UM = `cyp2c19_activity>=1.5`; NM_IM = `cyp2c19_lof`

**PGx columns BioVU must supply** — `cyp2c19_activity`, `cyp2c19_lof`

**Negative-control population** — `PM`. The stratum in which the pharmacokinetic mechanism cannot operate; a non-null effect there is residual confounding, not interaction.

> **PORTABILITY — this track uses All of Us survey columns**: `language_english`. These have no CDR counterpart. See `PORTABILITY.md`; a substitute must be agreed before running, not dropped silently.

---

## ssri_c19i_qt

citalopram/escitalopram + CYP2C19 inhibitor -> QT prolongation/torsade (CYP2C19)

| field | value |
|---|---|
| gene | `cyp2c19` |
| at-risk column | `cyp2c19_lof` |
| substrate | citalopram, escitalopram |
| perpetrators | fluconazole, fluoxetine, fluvoxamine, ticlopidine, cenobamate, felbamate, voriconazole, omeprazole, pirtobrutinib |
| horizon h | **60 d** |
| h_cap | 90 d |
| ADE family | `qt_cardiac` |
| bootstrap | B=1000, dirichlet resampling |
| subgroup estimands | CATE |
| DiD reported | False |

**ADE regex** — `qt prolong|prolonged qt|long qt|torsade|ventricular (tachycard|fibrill|arrhythmi)|cardiac arrest|syncope`

**Perpetrator washout (5 x t½, days)** — fluconazole 6, fluoxetine 45, fluvoxamine 4, ticlopidine 25, cenobamate None, felbamate 5, voriconazole 2, omeprazole 1, pirtobrutinib None

**X (23)** — `age`, `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `prior_med_count_log`, `prior_visit_count_log`, `cyp2c19_activity`, `cardiac_comorbidity`, `electrolyte_disturbance`, `diuretic_concurrent`, `qt_drug_concurrent`, `gerd_dx`, `potassium_baseline`, `calcium_baseline`, `magnesium_baseline`, `potassium_baseline_measured`, `calcium_baseline_measured`, `magnesium_baseline_measured`

**W (3)** negative-control outcomes — `prior_dermatitis_dx`, `screening_colonoscopy_prior`, `screening_mammography_prior`

**Z (3)** negative-control exposures — `index_year_centered`, `language_english`, `insurance_private`

**Context axes (16)** — `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `cardiac_comorbidity`, `electrolyte_disturbance`, `diuretic_concurrent`, `qt_drug_concurrent`, `gerd_dx`, `age>=65`, `age>=75`, `substrate_citalopram`

**Genotype ladder** — PM = `cyp2c19_activity:[0,0.25]`; IM = `cyp2c19_activity:[0.26,0.75]`; NM = `cyp2c19_activity:[0.76,1.25]`; RM_UM = `cyp2c19_activity>=1.5`; NM_IM = `cyp2c19_lof`

**PGx columns BioVU must supply** — `cyp2c19_activity`, `cyp2c19_lof`

**Negative-control population** — `PM`. The stratum in which the pharmacokinetic mechanism cannot operate; a non-null effect there is residual confounding, not interaction.

> **PORTABILITY — this track uses All of Us survey columns**: `insurance_private`, `language_english`. These have no CDR counterpart. See `PORTABILITY.md`; a substitute must be agreed before running, not dropped silently.

---

## ppi_c19i_hypomg

PPI + CYP2C19 inhibitor -> hypomagnesemia (CYP2C19)

| field | value |
|---|---|
| gene | `cyp2c19` |
| at-risk column | `cyp2c19_functional` |
| substrate | omeprazole, esomeprazole, lansoprazole, pantoprazole |
| perpetrators | fluconazole, fluoxetine, fluvoxamine, ticlopidine, cenobamate, felbamate, voriconazole, pirtobrutinib |
| horizon h | **90 d** |
| h_cap | 135 d |
| ADE family | `electrolyte` |
| bootstrap | B=1000, dirichlet resampling |
| subgroup estimands | CATE |
| DiD reported | False |

**ADE regex** — `hypomagnes(a?)em|magnesium deficiency`

**Perpetrator washout (5 x t½, days)** — fluconazole 6, fluoxetine 45, fluvoxamine 4, ticlopidine 25, cenobamate None, felbamate 5, voriconazole 2, pirtobrutinib None

**X (23)** — `age`, `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `prior_med_count_log`, `prior_visit_count_log`, `cyp2c19_activity`, `diabetes`, `diarrhea_ibd_shortbowel`, `loop_diuretic_concurrent`, `thiazide_concurrent`, `h2_concurrent`, `magnesium_baseline`, `potassium_baseline`, `egfr_baseline`, `magnesium_baseline_measured`, `potassium_baseline_measured`, `egfr_baseline_measured`

**W (3)** negative-control outcomes — `prior_cataract_dx`, `dental_visit_prior`, `screening_mammography_prior`

**Z (3)** negative-control exposures — `obs_years_before_index_log`, `language_english`, `index_year_centered`

**Context axes (16)** — `sex`, `race_white`, `ckd`, `liver_disease`, `fungal_infection_dx`, `alcohol_use_disorder`, `visit_inpatient`, `visit_emergency`, `diabetes`, `diarrhea_ibd_shortbowel`, `loop_diuretic_concurrent`, `thiazide_concurrent`, `h2_concurrent`, `age>=65`, `age>=75`, `substrate_omeprazole`

**Genotype ladder** — PM = `cyp2c19_activity:[0,0.25]`; IM = `cyp2c19_activity:[0.26,0.75]`; NM = `cyp2c19_activity:[0.76,1.25]`; RM_UM = `cyp2c19_activity>=1.5`; NM_IM = `cyp2c19_lof`

**PGx columns BioVU must supply** — `cyp2c19_activity`, `cyp2c19_lof`

**Negative-control population** — `PM`. The stratum in which the pharmacokinetic mechanism cannot operate; a non-null effect there is residual confounding, not interaction.

> **PORTABILITY — this track uses All of Us survey columns**: `language_english`. These have no CDR counterpart. See `PORTABILITY.md`; a substitute must be agreed before running, not dropped silently.

---

## clop_ppi_mace

clopidogrel + PPI -> MACE (CYP2C19)

| field | value |
|---|---|
| gene | `cyp2c19` |
| at-risk column | `cyp2c19_lof` |
| substrate | clopidogrel |
| perpetrators | omeprazole, esomeprazole |
| horizon h | **180 d** |
| h_cap | 365 d |
| ADE family | `mace` |
| bootstrap | B=250, iid resampling |
| subgroup estimands | CATE, CATT |
| DiD reported | False |

**ADE regex** — `myocardial infarct|stent thrombosis|cerebral infarct|\bstroke\b|acute coronary|unstable angina|in-stent`

**Perpetrator washout (5 x t½, days)** — omeprazole 1, esomeprazole 1

**X (15)** — `age`, `sex`, `race_white`, `ckd`, `cad`, `diabetes`, `heart_failure`, `atrial_fibrillation`, `gerd_dx`, `prior_peptic_ulcer`, `aspirin_concurrent`, `nsaid_concurrent`, `statin_concurrent`, `liver_disease`, `cyp2c19_activity`

**W (3)** negative-control outcomes — `prior_hearing_loss_dx`, `prior_cataract_dx`, `prior_back_pain_dx`

**Z (3)** negative-control exposures — `index_year_centered`, `insurance_medicaid`, `obs_years_before_index_log`

**Context axes (17)** — `cad`, `heart_failure`, `atrial_fibrillation`, `diabetes`, `ckd`, `gerd_dx`, `prior_peptic_ulcer`, `aspirin_concurrent`, `nsaid_concurrent`, `visit_inpatient`, `visit_emergency`, `race_white`, `sex`, `age>=75`, `statin_concurrent`, `liver_disease`, `age>=65`

**Genotype ladder** — PM = `cyp2c19_activity:[0,0.25]`; IM = `cyp2c19_activity:[0.26,0.75]`; NM = `cyp2c19_activity:[0.76,1.25]`; RM_UM = `cyp2c19_activity>=1.5`; NM_IM = `cyp2c19_lof`

**PGx columns BioVU must supply** — `cyp2c19_activity`, `cyp2c19_lof`

**Negative-control population** — `PM`. The stratum in which the pharmacokinetic mechanism cannot operate; a non-null effect there is residual confounding, not interaction.

> **PORTABILITY — this track uses All of Us survey columns**: `insurance_medicaid`. These have no CDR counterpart. See `PORTABILITY.md`; a substitute must be agreed before running, not dropped silently.

---
