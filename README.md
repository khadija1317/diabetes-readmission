# Predicting 30-day readmission in diabetic inpatients

A classical-ML study on 101,766 hospital encounters: data cleaning, statistical EDA, four tuned classifiers (decision tree, logistic regression, random forest, XGBoost), decision-threshold analysis for a screening setting, and explanations (odds ratios, tree rules, SHAP).

**Result in one paragraph.** On a held-out 20% of encounters (n = 20,353; 2,271 early readmissions), the best model, XGBoost, reaches **ROC-AUC 0.690**. The four models sit between 0.661 and 0.690, and the three cross-validated scores available are closer still (0.661 to 0.671), so the ranking between models is weak evidence. Asking for 70% recall on early readmissions costs a precision of 0.16 to 0.17, against a base rate of 11%: about **5 false alarms per true early readmission**. The same two variables lead in all four models: prior inpatient visits (`number_inpatient`) and discharge destination (`discharge_disposition_id`).


## 1. Data

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) (UCI Machine Learning Repository, CC BY 4.0): 101,766 inpatient encounters, 50 columns, from 71,518 distinct patients. No duplicate rows.

Target: `readmitted` has three values (`NO` 54,864; `>30` 35,545; `<30` 11,357). This project is the binary problem **`<30` (1) vs everything else (0)**; the positive class is 11%.

The raw files (`diabetic_data.csv`, `IDs_mapping.csv`) are not included in this repository. Download them from the UCI page.

## 2. Pipeline

**Cleaning and features** (`eda.ipynb`)

| Step | What was done |
|---|---|
| Dropped columns | 16 of 50: 2 identifiers (`encounter_id`, `patient_nbr`), `weight` (96.9% missing), `medical_specialty` (49.1%), `payer_code` (39.6%), `max_glu_serum`, `A1Cresult`, and 9 near-constant drug columns |
| Dropped rows | 3 with invalid gender (101,766 to 101,763) |
| Missing values | `race` "?" (2,273) recoded to `Other` |
| Diagnoses | `diag_1/2/3` (717 / 749 / 790 distinct ICD-9 codes) grouped into 19 categories by ICD-9 chapter ranges, plus supplementary, external and other |
| Drugs | 14 drug columns encoded No = 0, Steady = 1, Up/Down = 2; `change` and `diabetesMed` as 0/1 |
| Age | 10 age bands to ordinal 1 to 10 |
| Gender | dropped after a negligible effect size (Cramér's V = 0.018) |

**Statistics.** With n > 100k, every chi-square p-value is about 0, so categorical variables were compared by Cramér's V instead. The strongest is `discharge_disposition_id` (V = 0.133, moderate); the other diagnosis, admission and race variables are weak (V = 0.036 to 0.075). Among the 8 numeric variables the largest correlation is 0.47 (`time_in_hospital` with `num_medications`), so no multicollinearity step was needed.

**Modelling** (`binary_model.ipynb`). Stratified 80/20 split (`random_state = 42`): 81,410 train, 20,353 test. Two feature sets: label-encoded for tree models (32 features) and one-hot plus standardized for logistic regression (137 features).

**Class imbalance**, compared on a pruned decision tree (test split):

| Strategy | ROC-AUC | Recall (class 1, threshold 0.5) |
|---|---|---|
| Class weights | 0.6607 | 0.68 |
| Random undersampling | 0.6636 | 0.66 |
| SMOTE | 0.5727 | 0.31 |
| SMOTE-NC | 0.6477 | 0.05 |

Class weights were used for all models (`scale_pos_weight = 7.96` for XGBoost): simplest, no synthetic records. Undersampling was effectively tied. This choice was read off the test split.

**Tuning**

| Model | Tuning |
|---|---|
| Decision tree | cost-complexity pruning, 100 candidate alphas from an 8,053-value path, 5-fold CV; unpruned tree (depth 52, 14,601 leaves) scored AUC 0.526 |
| Logistic regression | L1/L2 x C grid (12 candidates, 5-fold); best L1, C = 0.01 |
| Random forest | randomized search (20 iterations x 3 folds); 500 trees, `min_samples_leaf = 50` |
| XGBoost | grid of 36 combinations (3-fold), then early stopping (up to 2,000 rounds, patience 50), best iteration 1,103 |

## 3. Results

| Model | CV ROC-AUC (training data) | Test ROC-AUC |
|---|---|---|
| XGBoost | 0.671 | **0.690** |
| Logistic regression | 0.668 | 0.680 |
| Random forest | 0.661 | 0.676 |
| Decision tree (pruned) | not printed | 0.661 |

CV scores are the best score from each model's search on the training data; folds are 5 for the tree and logistic regression, 3 for the forest and XGBoost. Test scores are from a single split and one seed, with no confidence intervals. A gap of about 0.01 AUC (XGBoost vs logistic regression) should not be read as a real ranking, and logistic regression is a defensible choice when interpretability matters.

**Screening thresholds.** The notebook picks, for each model, the threshold that reaches recall of about 0.70 on the test split:

| Model | Threshold | Recall | Precision | F1 |
|---|---|---|---|---|
| XGBoost | 0.462 | 0.70 | 0.17 | 0.271 |
| Logistic regression | 0.454 | 0.70 | 0.16 | 0.266 |
| Random forest | 0.447 | 0.70 | 0.17 | 0.271 |
| Decision tree | 0.466 | 0.71 | 0.16 | 0.260 |

For XGBoost, the trade-off across thresholds:

| Threshold | Recall | Precision | F1 |
|---|---|---|---|
| 0.500 (default) | 0.61 | 0.19 | 0.284 |
| 0.530 (best F1) | 0.53 | 0.20 | 0.293 |
| 0.462 (recall 0.70) | 0.70 | 0.17 | 0.271 |

Precision of 0.17 against an 11% base rate is a lift of about 1.5x over contacting patients at random. These thresholds were chosen on the same data they are evaluated on, so the recall of 0.70 holds by construction; it is a picture of the precision cost of a recall target, not a validated operating point.

## 4. What the models say

- **Same two drivers everywhere.** `number_inpatient` is the root split of the decision tree, the top random-forest importance (Gini 0.212) and the largest logistic-regression odds ratio; `discharge_disposition_id` ranks second in the forest (0.105) and in the tree, and the notebook's XGBoost gain plot shows the same two on top. SHAP (TreeExplainer on the test set: beeswarm, bar, one patient's waterfall) is in `binary_model.ipynb`.
- **Odds ratio scale.** In logistic regression `number_inpatient` has an odds ratio of 1.44. The features were standardized and the model is L1-regularized (C = 0.01), so this is the change per **one standard deviation**, not per additional prior admission.
- **A data artefact, not an insight.** The strongest "protective" factor is discharge code 11 (patient expired; odds ratio 0.58). A patient who died cannot be readmitted, so this reflects how the data is labelled. Those patients were left in the data (see Limitations).
- **A ceiling shared by all models.** Four very different algorithms land within 0.03 AUC of each other. This is consistent with the administrative data lacking the most predictive factors (treatment adherence, social context, follow-up care), but that explanation is a hypothesis; the project did not test it.

## 5. Limitations

1. **Thresholds tuned on the test set.** Every threshold in section 3 comes from precision-recall curves on the test split. A separate validation split is needed to pick a threshold and then report it.
2. **XGBoost early stopping used the test set** as its evaluation set, so its 0.690 is slightly optimistic. The cross-validated scores (0.671, 0.668, 0.661) are the cleaner comparison.
3. **Patient overlap.** The split is by encounter. `patient_nbr` was dropped before splitting, and 101,766 encounters belong to 71,518 patients, so the same patient can be in train and test; the cross-validation is not grouped either. All AUCs may be optimistic.
4. **Choices read off the test split.** The imbalance strategy and the model comparison use the same test split as the final numbers.
5. **Single split, single seed, no confidence intervals.**
6. **Feature decisions on the full data.** The chi-square tests and the decision to drop `gender` used all rows before the split. The effect is likely negligible but it is not strictly clean.
7. **Expired patients kept.** Discharge code 11 patients remain in train and test; other death- or hospice-related discharge codes were not reviewed.
8. **Nominal codes as numbers.** For tree models, `admission_type_id`, `discharge_disposition_id` and `admission_source_id` are integer codes, so splits such as `discharge_disposition_id <= 1.5` cut across unordered categories.
9. **No calibration, cost model or external validation.** The data covers US hospitals from 1999 to 2008.

**Next steps:** patient-grouped split (or first encounter per patient only); threshold and early stopping selected on a validation split; exclude expired and hospice discharges; repeated grouped CV for confidence intervals; calibration; the three-class target (`<30`, `>30`, `NO`).

