-- DEPTH v2 cohort SQL | track=ppi_c19i_hypomg | site=aou | endpoint=composite (condition)
-- information_set=legacy_pm10 (exposure: start <= index+10d AND end >= index-10d)
-- concomitant-drug covariates: active between index-7d and index+7d
-- care-setting covariates: visit starting index-7d .. index+7d
WITH ingredient AS (
  SELECT LOWER(concept_name) AS ingredient, concept_id AS ingredient_concept_id
  FROM `{cdr}.concept`
  WHERE domain_id='Drug' AND standard_concept='S' AND concept_class_id='Ingredient'
    AND LOWER(concept_name) IN ('bumetanide', 'cenobamate', 'chlorthalidone', 'cimetidine', 'esomeprazole', 'famotidine', 'felbamate', 'fluconazole', 'fluoxetine', 'fluvoxamine', 'furosemide', 'hydrochlorothiazide', 'indapamide', 'lansoprazole', 'omeprazole', 'pantoprazole', 'pirtobrutinib', 'ranitidine', 'ticlopidine', 'torsemide', 'voriconazole')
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
  FROM drug_spans WHERE ingredient IN ('omeprazole', 'esomeprazole', 'lansoprazole', 'pantoprazole') GROUP BY person_id
),
inh_overlap AS (
  SELECT s.person_id, MAX(o.end_date) AS inh_end, MAX(CASE o.ingredient WHEN 'amiodarone' THEN 290 WHEN 'hydroxychloroquine' THEN 220 WHEN 'chloroquine' THEN 200 WHEN 'terbinafine' THEN 90 WHEN 'fluoxetine' THEN 45 WHEN 'azathioprine' THEN 34 WHEN 'mercaptopurine' THEN 34 WHEN 'ticlopidine' THEN 25 WHEN 'diazepam' THEN 21 WHEN 'clobazam' THEN 17 WHEN 'phenobarbital' THEN 16 WHEN 'primidone' THEN 16 WHEN 'itraconazole' THEN 12 WHEN 'efavirenz' THEN 11 WHEN 'mirabegron' THEN 10 WHEN 'digoxin' THEN 9 WHEN 'rifabutin' THEN 9 WHEN 'cinacalcet' THEN 8 WHEN 'sorafenib' THEN 8 WHEN 'amitriptyline' THEN 8 WHEN 'erlotinib' THEN 8 WHEN 'posaconazole' THEN 7 WHEN 'bupropion' THEN 7 WHEN 'citalopram' THEN 7 WHEN 'escitalopram' THEN 7 WHEN 'fluconazole' THEN 6 WHEN 'regorafenib' THEN 6 WHEN 'dronedarone' THEN 5 WHEN 'sertraline' THEN 5 WHEN 'phenytoin' THEN 5 WHEN 'felbamate' THEN 5 WHEN 'paroxetine' THEN 4 WHEN 'fluvoxamine' THEN 4 WHEN 'cyclosporine' THEN 4 WHEN 'ciclosporin' THEN 4 WHEN 'carbamazepine' THEN 4 WHEN 'irinotecan' THEN 4 WHEN 'nilotinib' THEN 4 WHEN 'rosuvastatin' THEN 4 WHEN 'duloxetine' THEN 3 WHEN 'cilostazol' THEN 3 WHEN 'modafinil' THEN 3 WHEN 'sulfasalazine' THEN 3 WHEN 'tamsulosin' THEN 3 WHEN 'quinidine' THEN 2 WHEN 'sulfamethoxazole' THEN 2 WHEN 'atazanavir' THEN 2 WHEN 'ketoconazole' THEN 2 WHEN 'voriconazole' THEN 2 WHEN 'trimethoprim' THEN 2 WHEN 'metronidazole' THEN 2 WHEN 'carvedilol' THEN 2 WHEN 'celecoxib' THEN 2 WHEN 'glyburide' THEN 2 WHEN 'glibenclamide' THEN 2 WHEN 'glimepiride' THEN 2 WHEN 'metoprolol' THEN 2 WHEN 'mesalamine' THEN 2 WHEN 'balsalazide' THEN 2 WHEN 'clarithromycin' THEN 1 WHEN 'erythromycin' THEN 1 WHEN 'gemfibrozil' THEN 1 WHEN 'cimetidine' THEN 1 WHEN 'omeprazole' THEN 1 WHEN 'esomeprazole' THEN 1 WHEN 'diltiazem' THEN 1 WHEN 'verapamil' THEN 1 WHEN 'lansoprazole' THEN 1 WHEN 'pantoprazole' THEN 1 WHEN 'glipizide' THEN 1 WHEN 'losartan' THEN 1 WHEN 'ondansetron' THEN 1 WHEN 'oxycodone' THEN 1 WHEN 'indinavir' THEN 1 WHEN 'olsalazine' THEN 1 WHEN 'rifampin' THEN 1 ELSE 5 END) AS wash,
    MAX(IF(o.ingredient IN ('fluconazole', 'fluoxetine', 'fluvoxamine', 'ticlopidine'), 1, 0)) AS perp_strong,
    MAX(IF(o.ingredient IN ('cenobamate', 'felbamate', 'voriconazole'), 1, 0)) AS perp_moderate,
    MAX(IF(o.ingredient IN ('pirtobrutinib'), 1, 0)) AS perp_weak,
    MAX(IF(o.ingredient = 'fluconazole', 1, 0)) AS inh_fluconazole,
    MAX(IF(o.ingredient = 'fluoxetine', 1, 0)) AS inh_fluoxetine,
    MAX(IF(o.ingredient = 'fluvoxamine', 1, 0)) AS inh_fluvoxamine,
    MAX(IF(o.ingredient = 'ticlopidine', 1, 0)) AS inh_ticlopidine,
    MAX(IF(o.ingredient = 'cenobamate', 1, 0)) AS inh_cenobamate,
    MAX(IF(o.ingredient = 'felbamate', 1, 0)) AS inh_felbamate,
    MAX(IF(o.ingredient = 'voriconazole', 1, 0)) AS inh_voriconazole,
    MAX(IF(o.ingredient = 'pirtobrutinib', 1, 0)) AS inh_pirtobrutinib
  FROM substrate_first s
  JOIN drug_spans o ON o.person_id=s.person_id
   AND o.ingredient IN ('fluconazole', 'fluoxetine', 'fluvoxamine', 'ticlopidine', 'cenobamate', 'felbamate', 'voriconazole', 'pirtobrutinib')
   AND o.start_date <= DATE_ADD(s.index_date, INTERVAL 10 DAY)
   AND o.end_date   >= DATE_SUB(s.index_date, INTERVAL 10 DAY)
  GROUP BY s.person_id
),
ade_concept AS (
  SELECT concept_id FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'hypomagnes(a?)em|magnesium deficiency')
),
event_first AS (
  SELECT s.person_id, MIN(co.condition_start_date) AS event_date
  FROM substrate_first s
  JOIN `{cdr}.condition_occurrence` co ON co.person_id=s.person_id AND co.condition_start_date > s.index_date
  JOIN ade_concept ac ON co.condition_concept_id=ac.concept_id
  GROUP BY s.person_id
),

death AS (SELECT person_id, death_date FROM `{cdr}.death`),
ade_component_concept AS (
  SELECT concept_id,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'hypomagnes(a?)em|magnesium deficiency'), 1, 0) AS is_hypomagnesaemia
  FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'hypomagnes(a?)em|magnesium deficiency')
),
ade_component_first AS (
  SELECT s.person_id,
      MIN(IF(acc.is_hypomagnesaemia = 1, co.condition_start_date, NULL)) AS first_hypomagnesaemia
  FROM substrate_first s
  JOIN `{cdr}.condition_occurrence` co ON co.person_id = s.person_id
   AND co.condition_start_date > s.index_date
  JOIN ade_component_concept acc ON co.condition_concept_id = acc.concept_id
  GROUP BY s.person_id
),
cond_concept AS (
  SELECT concept_id,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'chronic kidney|renal failure|ckd|nephropathy'), 1, 0) AS is_ckd,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'cirrhosis|hepatic failure|liver disease|hepatitis'), 1, 0) AS is_liver_disease,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'candidias|candidemia|aspergillos|cryptococc|histoplasm|blastomycos|coccidioidomycos|mycosis|fungal infection|fungemia'), 1, 0) AS is_fungal_infection_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'alcohol use disorder|alcohol dependence|alcoholic'), 1, 0) AS is_alcohol_use_disorder,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'diabetes'), 1, 0) AS is_diabetes,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'crohn|ulcerative colitis|short bowel|chronic diarrh|malabsorption|celiac|coeliac'), 1, 0) AS is_diarrhea_ibd_shortbowel,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'cataract'), 1, 0) AS is_prior_cataract_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'osteoarthritis|degenerative joint disease'), 1, 0) AS is_prior_osteoarthritis_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'hearing loss|deafness|presbycusis'), 1, 0) AS is_prior_hearing_loss_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'glaucoma'), 1, 0) AS is_prior_glaucoma_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'hypothyroid'), 1, 0) AS is_prior_hypothyroid_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'dermatitis|eczema|psoriasis'), 1, 0) AS is_prior_dermatitis_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'back pain|dorsalgia|lumbago|spondylosis'), 1, 0) AS is_prior_back_pain_dx,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'benign prostatic|prostatic hyperplasia'), 1, 0) AS is_prior_benign_prostatic_dx
  FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'chronic kidney|renal failure|ckd|nephropathy') OR REGEXP_CONTAINS(LOWER(concept_name), r'cirrhosis|hepatic failure|liver disease|hepatitis') OR REGEXP_CONTAINS(LOWER(concept_name), r'candidias|candidemia|aspergillos|cryptococc|histoplasm|blastomycos|coccidioidomycos|mycosis|fungal infection|fungemia') OR REGEXP_CONTAINS(LOWER(concept_name), r'alcohol use disorder|alcohol dependence|alcoholic') OR REGEXP_CONTAINS(LOWER(concept_name), r'diabetes') OR REGEXP_CONTAINS(LOWER(concept_name), r'crohn|ulcerative colitis|short bowel|chronic diarrh|malabsorption|celiac|coeliac') OR REGEXP_CONTAINS(LOWER(concept_name), r'cataract') OR REGEXP_CONTAINS(LOWER(concept_name), r'osteoarthritis|degenerative joint disease') OR REGEXP_CONTAINS(LOWER(concept_name), r'hearing loss|deafness|presbycusis') OR REGEXP_CONTAINS(LOWER(concept_name), r'glaucoma') OR REGEXP_CONTAINS(LOWER(concept_name), r'hypothyroid') OR REGEXP_CONTAINS(LOWER(concept_name), r'dermatitis|eczema|psoriasis') OR REGEXP_CONTAINS(LOWER(concept_name), r'back pain|dorsalgia|lumbago|spondylosis') OR REGEXP_CONTAINS(LOWER(concept_name), r'benign prostatic|prostatic hyperplasia')
),
cond_flags AS (
  SELECT co.person_id,
      MAX(cc.is_ckd) AS ckd,
      MAX(cc.is_liver_disease) AS liver_disease,
      MAX(cc.is_fungal_infection_dx) AS fungal_infection_dx,
      MAX(cc.is_alcohol_use_disorder) AS alcohol_use_disorder,
      MAX(cc.is_diabetes) AS diabetes,
      MAX(cc.is_diarrhea_ibd_shortbowel) AS diarrhea_ibd_shortbowel,
      MAX(cc.is_prior_cataract_dx) AS prior_cataract_dx,
      MAX(cc.is_prior_osteoarthritis_dx) AS prior_osteoarthritis_dx,
      MAX(cc.is_prior_hearing_loss_dx) AS prior_hearing_loss_dx,
      MAX(cc.is_prior_glaucoma_dx) AS prior_glaucoma_dx,
      MAX(cc.is_prior_hypothyroid_dx) AS prior_hypothyroid_dx,
      MAX(cc.is_prior_dermatitis_dx) AS prior_dermatitis_dx,
      MAX(cc.is_prior_back_pain_dx) AS prior_back_pain_dx,
      MAX(cc.is_prior_benign_prostatic_dx) AS prior_benign_prostatic_dx
  FROM substrate_first s2
  JOIN `{cdr}.condition_occurrence` co ON co.person_id = s2.person_id
   AND co.condition_start_date < s2.index_date
  JOIN cond_concept cc ON co.condition_concept_id = cc.concept_id
  GROUP BY co.person_id
),
lab_concept AS (
  SELECT concept_id, CASE WHEN REGEXP_CONTAINS(LOWER(concept_name), r'magnesium') THEN 'magnesium_baseline' WHEN REGEXP_CONTAINS(LOWER(concept_name), r'potassium') THEN 'potassium_baseline' WHEN REGEXP_CONTAINS(LOWER(concept_name), r'glomerular filtration') THEN 'egfr_baseline' ELSE NULL END AS analyte
  FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'magnesium') OR REGEXP_CONTAINS(LOWER(concept_name), r'potassium') OR REGEXP_CONTAINS(LOWER(concept_name), r'glomerular filtration')
),
labs_raw AS (
  SELECT m.person_id, lc.analyte AS analyte, m.measurement_date,
         CASE lc.analyte WHEN 'magnesium_baseline' THEN CASE WHEN m.value_as_number BETWEEN 0.5 AND 6.0 THEN m.value_as_number WHEN m.value_as_number BETWEEN 0.2 AND 0.49 THEN m.value_as_number * 2.43 ELSE NULL END WHEN 'potassium_baseline' THEN CASE WHEN m.value_as_number BETWEEN 1.5 AND 9.0 THEN m.value_as_number ELSE NULL END WHEN 'egfr_baseline' THEN CASE WHEN m.value_as_number BETWEEN 1.0 AND 200.0 THEN m.value_as_number ELSE NULL END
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
      MAX(IF(analyte='magnesium_baseline', val, NULL)) AS magnesium_baseline, MAX(IF(analyte='potassium_baseline', val, NULL)) AS potassium_baseline, MAX(IF(analyte='egfr_baseline', val, NULL)) AS egfr_baseline
  FROM labs_long WHERE rn = 1 AND analyte IS NOT NULL GROUP BY person_id
),
visit_concept AS (
  SELECT concept_id,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'inpatient|hospital admission'), 1, 0) AS is_visit_inpatient,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'emergency'), 1, 0) AS is_visit_emergency
  FROM `{cdr}.concept`
  WHERE domain_id = 'Visit' AND (REGEXP_CONTAINS(LOWER(concept_name), r'inpatient|hospital admission') OR REGEXP_CONTAINS(LOWER(concept_name), r'emergency'))
),
visit_flags AS (
  SELECT vo.person_id,
      MAX(vc.is_visit_inpatient) AS visit_inpatient,
      MAX(vc.is_visit_emergency) AS visit_emergency
  FROM substrate_first s7
  JOIN `{cdr}.visit_occurrence` vo ON vo.person_id = s7.person_id
   AND vo.visit_start_date BETWEEN DATE_SUB(s7.index_date, INTERVAL 7 DAY)
                               AND DATE_ADD(s7.index_date, INTERVAL 7 DAY)
  JOIN visit_concept vc ON vo.visit_concept_id = vc.concept_id
  GROUP BY vo.person_id
),
labcount_mg_test_pre_n AS (
  SELECT s8.person_id, COUNT(1) AS n_tests
  FROM substrate_first s8
  JOIN `{cdr}.measurement` m ON m.person_id = s8.person_id
   AND m.measurement_date <= DATE_SUB(s8.index_date, INTERVAL 1 DAY)
  JOIN `{cdr}.concept` lcc ON m.measurement_concept_id = lcc.concept_id
   AND REGEXP_CONTAINS(LOWER(lcc.concept_name), r'magnesium')
  GROUP BY s8.person_id
),
labcount_mg_test_pre_365_n AS (
  SELECT s8.person_id, COUNT(1) AS n_tests
  FROM substrate_first s8
  JOIN `{cdr}.measurement` m ON m.person_id = s8.person_id
   AND m.measurement_date >= DATE_SUB(s8.index_date, INTERVAL 365 DAY)
   AND m.measurement_date <= DATE_SUB(s8.index_date, INTERVAL 1 DAY)
  JOIN `{cdr}.concept` lcc ON m.measurement_concept_id = lcc.concept_id
   AND REGEXP_CONTAINS(LOWER(lcc.concept_name), r'magnesium')
  GROUP BY s8.person_id
),
labcount_mg_test_post90_n AS (
  SELECT s8.person_id, COUNT(1) AS n_tests
  FROM substrate_first s8
  JOIN `{cdr}.measurement` m ON m.person_id = s8.person_id
   AND m.measurement_date >= DATE_ADD(s8.index_date, INTERVAL 1 DAY)
   AND m.measurement_date <= DATE_ADD(s8.index_date, INTERVAL 90 DAY)
  JOIN `{cdr}.concept` lcc ON m.measurement_concept_id = lcc.concept_id
   AND REGEXP_CONTAINS(LOWER(lcc.concept_name), r'magnesium')
  GROUP BY s8.person_id
),
drugrx_influenza_vaccine_prior AS (
  SELECT DISTINCT s9.person_id
  FROM substrate_first s9
  JOIN `{cdr}.drug_exposure` de2 ON de2.person_id = s9.person_id
   AND de2.drug_exposure_start_date < s9.index_date
  JOIN `{cdr}.concept` dc ON de2.drug_concept_id = dc.concept_id
  WHERE REGEXP_CONTAINS(LOWER(dc.concept_name), r'influenza.*vaccin|vaccin.*influenza')
),
survey_language_english AS (
  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'language')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'english')
),
survey_insurance_private AS (
  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'insurance|health care coverage|coverage')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'employer|union|private|purchased')
),
survey_insurance_medicaid AS (
  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'insurance|health care coverage|coverage')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'medicaid')
),
survey_education_college AS (
  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'education|highest grade')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'college|bachelor|advanced degree')
),
survey_survey_answered AS (
  SELECT DISTINCT s8.person_id
  FROM substrate_first s8
  JOIN `{cdr}.observation` o ON o.person_id = s8.person_id
   AND o.observation_date <= s8.index_date
  JOIN `{cdr}.concept` qc ON o.observation_concept_id = qc.concept_id
  JOIN `{cdr}.concept` ac ON o.value_as_concept_id = ac.concept_id
  WHERE REGEXP_CONTAINS(LOWER(qc.concept_name), r'insurance|health care coverage|coverage|language|education|highest grade')
    AND REGEXP_CONTAINS(LOWER(ac.concept_name), r'.')
),
proc_concept AS (
  SELECT concept_id,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'dental|oral prophylaxis|scaling.*tooth|tooth'), 1, 0) AS is_dental_visit_prior,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'colonoscopy'), 1, 0) AS is_screening_colonoscopy_prior,
      IF(REGEXP_CONTAINS(LOWER(concept_name), r'mammograph'), 1, 0) AS is_screening_mammography_prior
  FROM `{cdr}.concept`
  WHERE REGEXP_CONTAINS(LOWER(concept_name), r'dental|oral prophylaxis|scaling.*tooth|tooth') OR REGEXP_CONTAINS(LOWER(concept_name), r'colonoscopy') OR REGEXP_CONTAINS(LOWER(concept_name), r'mammograph')
),
proc_flags AS (
  SELECT po.person_id,
      MAX(pc.is_dental_visit_prior) AS dental_visit_prior,
      MAX(pc.is_screening_colonoscopy_prior) AS screening_colonoscopy_prior,
      MAX(pc.is_screening_mammography_prior) AS screening_mammography_prior
  FROM substrate_first s6
  JOIN `{cdr}.procedure_occurrence` po ON po.person_id = s6.person_id
   AND po.procedure_date < s6.index_date
  JOIN proc_concept pc ON po.procedure_concept_id = pc.concept_id
  GROUP BY po.person_id
),
drug_loop_diuretic_concurrent AS (
  SELECT DISTINCT s4.person_id FROM substrate_first s4
  JOIN drug_spans o ON o.person_id = s4.person_id
   AND o.ingredient IN ('furosemide', 'bumetanide', 'torsemide')
   AND o.start_date <= DATE_ADD(s4.index_date, INTERVAL 7 DAY)
   AND o.end_date   >= DATE_SUB(s4.index_date, INTERVAL 7 DAY)
),
drug_thiazide_concurrent AS (
  SELECT DISTINCT s4.person_id FROM substrate_first s4
  JOIN drug_spans o ON o.person_id = s4.person_id
   AND o.ingredient IN ('hydrochlorothiazide', 'chlorthalidone', 'indapamide')
   AND o.start_date <= DATE_ADD(s4.index_date, INTERVAL 7 DAY)
   AND o.end_date   >= DATE_SUB(s4.index_date, INTERVAL 7 DAY)
),
drug_h2_concurrent AS (
  SELECT DISTINCT s4.person_id FROM substrate_first s4
  JOIN drug_spans o ON o.person_id = s4.person_id
   AND o.ingredient IN ('famotidine', 'ranitidine', 'cimetidine')
   AND o.start_date <= DATE_ADD(s4.index_date, INTERVAL 7 DAY)
   AND o.end_date   >= DATE_SUB(s4.index_date, INTERVAL 7 DAY)
),
util_counts AS (
  SELECT s5.person_id,
    (SELECT COUNT(DISTINCT v.visit_occurrence_id) FROM `{cdr}.visit_occurrence` v
       WHERE v.person_id = s5.person_id AND v.visit_start_date < s5.index_date) AS n_visit,
    (SELECT COUNT(DISTINCT de.drug_concept_id) FROM `{cdr}.drug_exposure` de
       WHERE de.person_id = s5.person_id AND de.drug_exposure_start_date < s5.index_date) AS n_med
  FROM substrate_first s5
),
cohort_seed AS (
  SELECT
    s.person_id, s.index_date, s.sub_end,
    op.observation_period_end_date AS obs_end_date,
    IF(io.person_id IS NOT NULL, 1, 0) AS A,
    IF(io.person_id IS NOT NULL, LEAST(s.sub_end, io.inh_end), s.sub_end) AS co_active_end,
    IF(io.person_id IS NOT NULL, io.wash, 1) AS wash,
    -- Which POTENCY TIER the co-prescribed inhibitor belonged to. Zero for every control by
    -- construction, so this is NOT a context axis: an axis has to be a pre-treatment stratum
    -- with both arms inside it, and no control has a tier. It is here to let the fit restrict
    -- the TREATED arm to one tier at a time (run_track --perp-tier) while the control arm
    -- stays whole -- three legitimate ATEs whose ordering is the dose-response test.
    COALESCE(io.perp_strong, 0) AS perp_strong,
    COALESCE(io.perp_moderate, 0) AS perp_moderate,
    COALESCE(io.perp_weak, 0) AS perp_weak,
    CAST(COALESCE(io.inh_fluconazole, 0) AS FLOAT64) AS inh_fluconazole,
    CAST(COALESCE(io.inh_fluoxetine, 0) AS FLOAT64) AS inh_fluoxetine,
    CAST(COALESCE(io.inh_fluvoxamine, 0) AS FLOAT64) AS inh_fluvoxamine,
    CAST(COALESCE(io.inh_ticlopidine, 0) AS FLOAT64) AS inh_ticlopidine,
    CAST(COALESCE(io.inh_cenobamate, 0) AS FLOAT64) AS inh_cenobamate,
    CAST(COALESCE(io.inh_felbamate, 0) AS FLOAT64) AS inh_felbamate,
    CAST(COALESCE(io.inh_voriconazole, 0) AS FLOAT64) AS inh_voriconazole,
    CAST(COALESCE(io.inh_pirtobrutinib, 0) AS FLOAT64) AS inh_pirtobrutinib,
    DATE_DIFF(acf.first_hypomagnesaemia, s.index_date, DAY) AS ade_cmp_hypomagnesaemia_day,
    IF(s.index_substrate = 'omeprazole', 1, 0) AS substrate_omeprazole,
    IF(s.index_substrate = 'esomeprazole', 1, 0) AS substrate_esomeprazole,
    IF(s.index_substrate = 'lansoprazole', 1, 0) AS substrate_lansoprazole,
    IF(s.index_substrate = 'pantoprazole', 1, 0) AS substrate_pantoprazole,
    CAST(EXTRACT(YEAR FROM s.index_date) - pd.year_of_birth AS FLOAT64) AS age,
    CAST(pd.sex AS FLOAT64) AS sex,
    CAST(pd.race_white AS FLOAT64) AS race_white,
    CAST(COALESCE(cf.ckd, 0) AS FLOAT64) AS ckd,
    CAST(COALESCE(cf.liver_disease, 0) AS FLOAT64) AS liver_disease,
    CAST(COALESCE(cf.fungal_infection_dx, 0) AS FLOAT64) AS fungal_infection_dx,
    CAST(COALESCE(cf.alcohol_use_disorder, 0) AS FLOAT64) AS alcohol_use_disorder,
    CAST(COALESCE(cf.diabetes, 0) AS FLOAT64) AS diabetes,
    CAST(COALESCE(cf.diarrhea_ibd_shortbowel, 0) AS FLOAT64) AS diarrhea_ibd_shortbowel,
    CAST(COALESCE(cf.prior_cataract_dx, 0) AS FLOAT64) AS prior_cataract_dx,
    CAST(COALESCE(cf.prior_osteoarthritis_dx, 0) AS FLOAT64) AS prior_osteoarthritis_dx,
    CAST(COALESCE(cf.prior_hearing_loss_dx, 0) AS FLOAT64) AS prior_hearing_loss_dx,
    CAST(COALESCE(cf.prior_glaucoma_dx, 0) AS FLOAT64) AS prior_glaucoma_dx,
    CAST(COALESCE(cf.prior_hypothyroid_dx, 0) AS FLOAT64) AS prior_hypothyroid_dx,
    CAST(COALESCE(cf.prior_dermatitis_dx, 0) AS FLOAT64) AS prior_dermatitis_dx,
    CAST(COALESCE(cf.prior_back_pain_dx, 0) AS FLOAT64) AS prior_back_pain_dx,
    CAST(COALESCE(cf.prior_benign_prostatic_dx, 0) AS FLOAT64) AS prior_benign_prostatic_dx,
    CAST(lb.magnesium_baseline AS FLOAT64) AS magnesium_baseline,
    CAST(IF(lb.magnesium_baseline IS NULL, 0, 1) AS FLOAT64) AS magnesium_baseline_measured,
    CAST(lb.potassium_baseline AS FLOAT64) AS potassium_baseline,
    CAST(IF(lb.potassium_baseline IS NULL, 0, 1) AS FLOAT64) AS potassium_baseline_measured,
    CAST(lb.egfr_baseline AS FLOAT64) AS egfr_baseline,
    CAST(IF(lb.egfr_baseline IS NULL, 0, 1) AS FLOAT64) AS egfr_baseline_measured,
    CAST(COALESCE(vf.visit_inpatient, 0) AS FLOAT64) AS visit_inpatient,
    CAST(COALESCE(vf.visit_emergency, 0) AS FLOAT64) AS visit_emergency,
    CAST(COALESCE(lct_mg_test_pre_n.n_tests, 0) AS FLOAT64) AS mg_test_pre_n,
    CAST(IF(COALESCE(lct_mg_test_pre_n.n_tests, 0) > 0, 1, 0) AS FLOAT64) AS mg_test_pre_n_any,
    CAST(COALESCE(lct_mg_test_pre_365_n.n_tests, 0) AS FLOAT64) AS mg_test_pre_365_n,
    CAST(IF(COALESCE(lct_mg_test_pre_365_n.n_tests, 0) > 0, 1, 0) AS FLOAT64) AS mg_test_pre_365_n_any,
    CAST(COALESCE(lct_mg_test_post90_n.n_tests, 0) AS FLOAT64) AS mg_test_post90_n,
    CAST(IF(COALESCE(lct_mg_test_post90_n.n_tests, 0) > 0, 1, 0) AS FLOAT64) AS mg_test_post90_n_any,
    CAST(IF(dr_influenza_vaccine_prior.person_id IS NULL, 0, 1) AS FLOAT64) AS influenza_vaccine_prior,
    CAST(IF(sv_language_english.person_id IS NULL, 0, 1) AS FLOAT64) AS language_english,
    CAST(IF(sv_insurance_private.person_id IS NULL, 0, 1) AS FLOAT64) AS insurance_private,
    CAST(IF(sv_insurance_medicaid.person_id IS NULL, 0, 1) AS FLOAT64) AS insurance_medicaid,
    CAST(IF(sv_education_college.person_id IS NULL, 0, 1) AS FLOAT64) AS education_college,
    CAST(IF(sv_survey_answered.person_id IS NULL, 0, 1) AS FLOAT64) AS survey_answered,
    CAST(IF(DATE_DIFF(s.index_span_end, s.index_date, DAY) >= 90, 1, 0) AS FLOAT64) AS index_fill_ge90d,
    LOG(1 + GREATEST(DATE_DIFF(s.index_date, op.observation_period_start_date, DAY) / 365.25, 0.0)) AS obs_years_before_index_log,
    CAST(EXTRACT(MONTH FROM s.index_date) AS FLOAT64) AS index_month,
    CAST(COALESCE(pf.dental_visit_prior, 0) AS FLOAT64) AS dental_visit_prior,
    CAST(COALESCE(pf.screening_colonoscopy_prior, 0) AS FLOAT64) AS screening_colonoscopy_prior,
    CAST(COALESCE(pf.screening_mammography_prior, 0) AS FLOAT64) AS screening_mammography_prior,
    CAST(IF(d_loop_diuretic_concurrent.person_id IS NULL, 0, 1) AS FLOAT64) AS loop_diuretic_concurrent,
    CAST(IF(d_thiazide_concurrent.person_id IS NULL, 0, 1) AS FLOAT64) AS thiazide_concurrent,
    CAST(IF(d_h2_concurrent.person_id IS NULL, 0, 1) AS FLOAT64) AS h2_concurrent,
    LOG(1 + GREATEST(COALESCE(uc.n_med, 0), 0)) AS prior_med_count_log,
    LOG(1 + GREATEST(COALESCE(uc.n_visit, 0), 0)) AS prior_visit_count_log,
    CAST(EXTRACT(YEAR FROM s.index_date) - 2020 AS FLOAT64) AS index_year_centered,
    CAST(EXTRACT(QUARTER FROM s.index_date) AS FLOAT64) AS index_quarter,
    CAST(IF(EXTRACT(DAYOFWEEK FROM s.index_date) IN (1, 7), 1, 0) AS FLOAT64) AS admit_dow_weekend
  FROM substrate_first s
  JOIN person_demo pd ON s.person_id = pd.person_id
  LEFT JOIN inh_overlap io ON io.person_id = s.person_id
  LEFT JOIN ade_component_first acf ON acf.person_id = s.person_id
  LEFT JOIN cond_flags cf ON cf.person_id = s.person_id
  LEFT JOIN labs lb ON lb.person_id = s.person_id
  LEFT JOIN proc_flags pf ON pf.person_id = s.person_id
  LEFT JOIN visit_flags vf ON vf.person_id = s.person_id
  LEFT JOIN drugrx_influenza_vaccine_prior dr_influenza_vaccine_prior ON dr_influenza_vaccine_prior.person_id = s.person_id
  LEFT JOIN survey_language_english sv_language_english ON sv_language_english.person_id = s.person_id
  LEFT JOIN survey_insurance_private sv_insurance_private ON sv_insurance_private.person_id = s.person_id
  LEFT JOIN survey_insurance_medicaid sv_insurance_medicaid ON sv_insurance_medicaid.person_id = s.person_id
  LEFT JOIN survey_education_college sv_education_college ON sv_education_college.person_id = s.person_id
  LEFT JOIN survey_survey_answered sv_survey_answered ON sv_survey_answered.person_id = s.person_id
  LEFT JOIN util_counts uc ON uc.person_id = s.person_id
  LEFT JOIN drug_loop_diuretic_concurrent d_loop_diuretic_concurrent ON d_loop_diuretic_concurrent.person_id = s.person_id
  LEFT JOIN drug_thiazide_concurrent d_thiazide_concurrent ON d_thiazide_concurrent.person_id = s.person_id
  LEFT JOIN drug_h2_concurrent d_h2_concurrent ON d_h2_concurrent.person_id = s.person_id
  LEFT JOIN labcount_mg_test_pre_n lct_mg_test_pre_n ON lct_mg_test_pre_n.person_id = s.person_id
  LEFT JOIN labcount_mg_test_pre_365_n lct_mg_test_pre_365_n ON lct_mg_test_pre_365_n.person_id = s.person_id
  LEFT JOIN labcount_mg_test_post90_n lct_mg_test_post90_n ON lct_mg_test_post90_n.person_id = s.person_id
  JOIN `{cdr}.observation_period` op ON s.person_id = op.person_id
   AND op.observation_period_start_date <= DATE_SUB(s.index_date, INTERVAL 180 DAY)
   AND op.observation_period_end_date   >= s.index_date
  -- DEPTH v2: new-onset (treatment-emergent) — exclude any prior history of the ADE before index.
  WHERE NOT EXISTS (
    SELECT 1 FROM `{cdr}.condition_occurrence` cph
    JOIN ade_concept ac ON cph.condition_concept_id = ac.concept_id
    WHERE cph.person_id = s.person_id
      AND cph.condition_start_date < s.index_date
  )
),

win AS (
  SELECT
    c.*,
    LEAST(DATE_ADD(c.index_date, INTERVAL 135 DAY), COALESCE(de.death_date, DATE '9999-12-31'), COALESCE(c.obs_end_date, DATE '9999-12-31')) AS hard_stop,
    LEAST(DATE_ADD(DATE_ADD(c.co_active_end, INTERVAL c.wash DAY), INTERVAL 14 DAY), LEAST(DATE_ADD(c.index_date, INTERVAL 135 DAY), COALESCE(de.death_date, DATE '9999-12-31'), COALESCE(c.obs_end_date, DATE '9999-12-31'))) AS followup_end,
    -- FOLLOW-UP AUDIT COLUMN. Days from index to the hard stop (death / observation end /
    -- administrative cap). A smoke check can then assert max(time) <= max(hard_stop_day)
    -- and time <= hard_stop_day row-wise using aggregates only, with nothing
    -- individual-level leaving the enclave. Computed here rather than in `assembled` so it
    -- is a bare column name there: the parity verifier splits that line on commas.
    GREATEST(DATE_DIFF(LEAST(DATE_ADD(c.index_date, INTERVAL 135 DAY), COALESCE(de.death_date, DATE '9999-12-31'), COALESCE(c.obs_end_date, DATE '9999-12-31')), c.index_date, DAY), 0) AS hard_stop_day,
    IF(COALESCE(ev.event_date, DATE '9999-12-31') <= COALESCE(de.death_date, DATE '9999-12-31'), COALESCE(ev.event_date, DATE '9999-12-31'), DATE '9999-12-31') AS composite_date
  FROM cohort_seed c
  LEFT JOIN event_first ev ON ev.person_id = c.person_id
  LEFT JOIN death de ON de.person_id = c.person_id
),
assembled AS (
  SELECT
    person_id,
    index_date AS index_date,
    A AS A,
    IF(composite_date > index_date AND composite_date <= followup_end, 1, 0) AS event,
    -- Event times are the RECORDED dates. `in_window` already bounds them by
    -- `followup_end`, which is itself bounded by `hard_stop`, so no clamp is possible
    -- or needed. Non-events end at `followup_end`, which never passes death or
    -- observation end. GREATEST(..., 0) only guards a same-day hard stop.
    -- `time` and `hard_stop_day` stay on ONE line with the covariate list. The handoff
    -- parity verifier anchors on "AS time, " and reads to end of line to recover the
    -- emitted-column list, so breaking this line silently blinds that check.
    -- `hard_stop_day` is the follow-up audit column: it lets a smoke check confirm, with
    -- aggregates only, that no subject is credited past death or observation end.
    GREATEST(DATE_DIFF(IF(composite_date > index_date AND composite_date <= followup_end, composite_date, followup_end), index_date, DAY), 0) AS time, hard_stop_day, age, sex, race_white, ckd, liver_disease, fungal_infection_dx, alcohol_use_disorder, diabetes, diarrhea_ibd_shortbowel, prior_cataract_dx, prior_osteoarthritis_dx, prior_hearing_loss_dx, prior_glaucoma_dx, prior_hypothyroid_dx, prior_dermatitis_dx, prior_back_pain_dx, prior_benign_prostatic_dx, magnesium_baseline, magnesium_baseline_measured, potassium_baseline, potassium_baseline_measured, egfr_baseline, egfr_baseline_measured, visit_inpatient, visit_emergency, mg_test_pre_n, mg_test_pre_n_any, mg_test_pre_365_n, mg_test_pre_365_n_any, mg_test_post90_n, mg_test_post90_n_any, influenza_vaccine_prior, language_english, insurance_private, insurance_medicaid, education_college, survey_answered, index_fill_ge90d, obs_years_before_index_log, index_month, dental_visit_prior, screening_colonoscopy_prior, screening_mammography_prior, loop_diuretic_concurrent, thiazide_concurrent, h2_concurrent, prior_med_count_log, prior_visit_count_log, index_year_centered, index_quarter, admit_dow_weekend, perp_strong, perp_moderate, perp_weak, substrate_omeprazole, substrate_esomeprazole, substrate_lansoprazole, substrate_pantoprazole, inh_fluconazole, inh_fluoxetine, inh_fluvoxamine, inh_ticlopidine, inh_cenobamate, inh_felbamate, inh_voriconazole, inh_pirtobrutinib, ade_cmp_hypomagnesaemia_day
  FROM win
)
SELECT * FROM assembled
WHERE time IS NOT NULL AND time >= 0
QUALIFY ROW_NUMBER() OVER (PARTITION BY person_id ORDER BY index_date ASC) = 1
