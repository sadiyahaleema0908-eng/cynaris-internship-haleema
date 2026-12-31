# Model Card: Week 4 Tabular Classification Model (v1.0)

## 1. Model Details

- **Model Name:** Week 4 Tuned Classification Pipeline
- **Version:** 1.0 (December 2026)
- **Model Type:** Supervised Binary/Multi-Class Classifier (`StandardScaler` + `LogisticRegression` / `RandomForestClassifier` tuned via `GridSearchCV`)
- **Developer:** Haleema Sadiya (AI/ML Internship — Week 4)
- **License / Contact:** Internal educational & internship evaluation repository (`numpy-fundamentals`)

## 2. Intended Use

- **Primary Intended Uses:** Benchmarking classification performance, hyperparameter tuning, cross-validation stability, and fairness auditing on tabular datasets.
- **Primary Intended Users:** ML practitioners, code reviewers, and internship evaluators.
- **Out-of-Scope Uses:** Not validated or approved for automated real-world decisions affecting human livelihood, credit, hiring, legal outcomes, or medical diagnosis.

## 3. Factors & Protected Attributes

- **Relevant Factors:** Demographic and socioeconomic attributes (such as `sex`, `age`, `marital-status`, `education`, or proxy variables like regional/class codes).
- **Evaluation Factors:** Model predictions are disaggregated across binary gender subgroups (`Male` vs. `Female`) to audit disparate impact and error rate parity.

## 4. Metrics

- **Performance Metrics:** Overall Accuracy, Precision, Recall, F1-Score, and ROC-AUC on a held-out stratified test split.
- **Fairness Metrics:** Disparate Impact Ratio (four-fifths threshold $\ge 0.80$) and Equal Opportunity Difference (True Positive Rate parity across subgroups).

## 5. Training & Evaluation Data

- **Datasets:** Week 4 benchmark tabular datasets (e.g., UCI Adult Income / Heart Disease / Wine evaluation splits).
- **Preprocessing:** Missing value removal, `StandardScaler` normalization for numerical features, one-hot encoding for categorical variables, and 70/30 or 80/20 train-test splitting (`random_state=42`).

## 6. Quantitative Analyses

| Metric                      | Baseline Model | Mitigated Model (Reweighed) | Target Threshold |
| :-------------------------- | :------------: | :-------------------------: | :--------------: |
| **Test Accuracy**           |     ~84.8%     |           ~84.3%            |     Maximize     |
| **Disparate Impact Ratio**  | ~0.36 (Biased) |        ~0.85+ (Fair)        |    $\ge 0.80$    |
| **Equal Opportunity Diff.** | High disparity |      Reduced disparity      | Close to `0.00`  |

## 7. Ethical Considerations

- **Historical & Representation Bias:** Training datasets reflect historical socioeconomic imbalances (e.g., underrepresentation of women in higher-income brackets). Without mitigation, the model replicates and amplifies these disparities.
- **Mitigation Applied:** Pre-processing instance `Reweighing` (IBM AIF360) balances subgroup weights during training without dropping predictive signal.

## 8. Caveats & Recommendations

- **Limitations:** Trained on static historical tabular records; performance and fairness guarantees may degrade under distribution shift (deployment bias).
- **Recommendations:** Always pair automated predictions with human-in-the-loop review, monitor subgroup metrics continuously in production, and comply with data protection regulations (such as India's DPDP Act 2023).
