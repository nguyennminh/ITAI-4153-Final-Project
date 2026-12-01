<!-- PROVIDED: copy this file to docs/final_report.md and fill in every placeholder.
     About 1,500-2,500 words. Link the weekly documents instead of repeating them. -->

# Final report: a production credit-risk system

Team: Minh Nguyen, Krish Iyer, Calvin Zheng · Repository: https://github.com/nguyennminh/ITAI-4153-Final-Project (tag week7) · Service: https://credit-risk-api-4fq73qaaha-uc.a.run.app (URL)

## 1. The problem and the decision

The goal of this project was to build a credit-risk prediction system that helps a lender evaluate loan applications. The intended users are members of a lender's credit underwriting team. When an application arrives, the system estimates the applicant's probability of experiencing payment difficulties. Underwriters can use this probability as one piece of information when deciding whether to approve, reject, or refer an application for additional review.

The model is designed to support decisions rather than replace human judgment. Applicants with lower predicted risk may be approved, applicants with higher predicted risk may be rejected, and uncertain applications can be referred to a credit analyst for additional review.

We used a **10:1 cost ratio** to represent the business impact of incorrect decisions. Approving an applicant who eventually defaults costs 10 units, representing the lender's potential unpaid loan and collection expenses. Rejecting an applicant who would have repaid costs 1 unit, representing the profit lost from a good customer. Therefore, approving a defaulter is ten times more expensive than rejecting a good applicant.

This cost ratio explains why our decision threshold is much lower than 0.50. A lender should not wait until the model predicts a 50% default probability before considering rejection. Our final production threshold is 0.08, or 8%.

We measured success using ROC-AUC, PR-AUC, KS, and expected cost per applicant. ROC-AUC measures how well the model separates applicants who default from those who do not. PR-AUC focuses more directly on identifying the smaller default class. KS measures the separation between the two score distributions. Expected cost connects model performance to the lender's 10:1 business costs. Accuracy alone would be misleading because a model that predicts that nobody defaults could still achieve approximately 92% accuracy while failing to identify actual defaulters.

## 2. The system

The project developed from a downloaded dataset into a deployed prediction API and an automated monitoring and retraining workflow.

1. **Week 1 — Data acquisition and baseline.** We used the Kaggle Home Credit Default Risk dataset. We selected a reproducible sample of 5,000 applicants using seed 42, retaining their related records in the other tables. The sample contains 4,000 training applicants and 1,000 validation applicants. We examined missing values, unusual values, and the target distribution, and developed an initial logistic regression baseline. The data preparation and sample-generation process is documented in [`docs/data_card.md`](data_card.md).

2. **Week 2 — Feature engineering.** We combined applicant information with six related historical tables: bureau, bureau balance, previous applications, POS cash balance, installment payments, and credit card balance. We aggregated historical information by applicant and joined the resulting features into one applicant-level dataset. This created the feature store used by the model and API. The feature store is keyed by `SK_ID_CURR`, so the service can retrieve an applicant's features without repeating all the historical joins.

3. **Week 3 — Model development.** We compared baseline models and developed a tuned Histogram Gradient Boosting classifier. We used Optuna to search model hyperparameters, calibrated the final probabilities with isotonic calibration, and selected a decision threshold based on the 10:1 cost ratio. The final model and its metrics are described in [`docs/modeling_report.md`](modeling_report.md).

4. **Week 4 — Testing and CI.** We added unit, data, and model tests, along with a Cloud Build pull-request pipeline. Ruff checks code quality, pytest runs the applicable tests, and the quality gate checks evaluation metrics against configured limits. The pipeline also checks that evaluation metrics correspond to the current code fingerprint. See [`docs/ci_report.md`](ci_report.md) and [`docs/test_findings.md`](test_findings.md).

5. **Week 5 — API and deployment.** We built a FastAPI service with `/health`, `/model-info`, and `/predict` endpoints and deployed it to Google Cloud Run as `credit-risk-api`. The API retrieves precomputed applicant features from the feature store and returns a probability, decision, threshold, and model version. The deployment runs in `us-central1` in project `credit-risk-group4-513720`. See [`docs/api_design.md`](api_design.md) and [`docs/deployment.md`](deployment.md).

6. **Week 6 — Monitoring, explanations, and fairness.** We logged prediction information, evaluated production batches for feature and score drift, generated individual explanations, and compared decisions across gender and age groups. The monitoring process uses PSI and missingness measurements to identify changes in applicant data.

7. **Week 7 — Automated monitoring and retraining.** We added a Gen 2 `drift-check` function and a Cloud Scheduler job that runs hourly. The function retrieves recent prediction logs, compares monitored features and scores with a reference distribution, and can start the `retrain` Cloud Build trigger when configured alerts fire. The retraining pipeline downloads data, trains a challenger, evaluates it against the champion, and deploys only when the decision is to promote. See [`docs/automation.md`](automation.md).

The main commands used throughout the project include `python run.py final` to register the final model, `python run.py export` to export the serving bundle, `python run.py evaluate` to generate evaluation metrics, `python run.py fairness` to generate fairness results, and `python run.py explain` to generate individual explanations.

## 3. The model

We began with logistic regression as a baseline because it is relatively simple and provides a useful comparison. We then developed additional features from the historical tables, trained boosting models, and tuned the final Histogram Gradient Boosting classifier. The final production model uses 164 features and isotonic calibration.

The final validation results were:

| Metric | Final production model |
|---|---:|
| Validation applicants | 1,000 |
| Validation defaults | 81 |
| ROC-AUC | 0.7471 |
| ROC-AUC 95% confidence interval | 0.6929–0.8014 |
| PR-AUC | 0.2218 |
| KS | 0.3951 |
| Cross-validation ROC-AUC | 0.7454 ± 0.0213 |
| Expected cost per applicant | 0.533 |
| Approval rate | 74.9% |
| Decision threshold | 0.08 |

The tuned decision-tree comparison achieved a validation ROC-AUC of 0.7026, with a 95% confidence interval of 0.6450–0.7558. The production model had better observed ranking performance, although the paired AUC difference was 0.0445 with a 95% interval of -0.0131 to 0.1051. Because this interval includes zero, we cannot conclude that the improvement is statistically certain.

Calibration also improved slightly. The Brier score decreased from 0.0690 before calibration to 0.0687 afterward. The mean predicted risk after calibration was approximately 0.081, close to the observed validation default rate of 0.081.

The production model is registered as `credit-risk`, version `1`, with the `staging` alias. Its model URI is `models:/credit-risk@staging`. The latest confirmed deployment documentation identifies version 1 as the model served by Cloud Run. The separate `threshold.json` file contains a 0.09 threshold for an earlier uncalibrated configuration; it should not be confused with the final production threshold of 0.08.

## 4. Running it in production

The FastAPI service accepts an applicant's `SK_ID_CURR` through the `/predict` endpoint. It retrieves the corresponding row from the precomputed feature store and can optionally accept updated income, credit, and annuity amounts. When an amount is changed, the API recalculates the related financial ratios so that the model receives consistent features. Invalid requests return HTTP 422, and applicant IDs that do not exist in the feature store return HTTP 404.

The deployed service is available at:

https://credit-risk-api-196591733163.us-central1.run.app

The Week 5 latency report measured 100 API requests. The steady-request p50 was approximately 87.5 ms, and p95 was approximately 191.3 ms. The first request took approximately 20.3 seconds, demonstrating the impact of a Cloud Run cold start. The API recorded zero errors during that measurement. These results show that ordinary requests were much faster than the first cold-start request, although production traffic and higher concurrency would need additional testing.

Our CI pipeline runs on pull requests to `main`. It installs dependencies, runs Ruff, executes applicable tests, and checks the model evaluation metrics. The configured quality gate requires validation ROC-AUC of at least 0.70, expected cost no greater than 0.60, and limits the permitted AUC drop to 0.01. The documented test results show five unit tests and five data tests passing. The model tests recorded one pass and three known failures marked as strict expected failures (`xfail`). Those failures concern weekday sensitivity, gender sensitivity, and the effect of increasing income. Marking them as expected failures documents known problems; it does not mean the model has passed those requirements.

Week 6 monitoring analyzed 2,002 logged predictions across two batches of 1,000 applicants, with one additional record not assigned to a complete batch. Batch 1 showed little distribution change: its score PSI was 0.0132, its approval rate was 74.4%, and no features reached the major-drift threshold.

Batch 2 showed a different pattern. Its approval rate was 70.1%, and four features exceeded the major-drift PSI threshold of 0.25:

| Feature | Batch 2 PSI |
|---|---:|
| `AMT_INCOME_TOTAL` | 1.0969 |
| `EXT_SOURCE_3` | 0.5345 |
| `ANNUITY_INCOME_RATIO` | 0.4745 |
| `CREDIT_INCOME_RATIO` | 0.2605 |

The score PSI was only 0.0140, even though four input features showed major drift. This is important because stable prediction-score distributions do not guarantee that the input data is stable. The monitoring system therefore needs to examine both feature distributions and prediction scores.

The Week 7 automated workflow uses an hourly Cloud Scheduler job, a drift-check function, and a Cloud Build retraining trigger. The configured alert thresholds include feature PSI of 0.10, score PSI of 0.10, and a 10-percentage-point increase in missingness. At least 200 requests are required before a monitoring window is evaluated, and a six-hour cooldown prevents repeated retraining attempts.

The retraining code is designed to compare a challenger against the champion on both the fixed validation set and a recent holdout. It applies the quality gate and compares recent expected costs before making a promotion decision. However, the generated outcomes and champion-comparison reports were not available in the repository when this report was prepared. Therefore, we cannot responsibly claim a measured live AUC, a realized cost improvement after repayment outcomes, or a specific final challenger decision. The confirmed serving model remains version 1. Recent Cloud Build troubleshooting also showed that deployment can fail independently of model training when required permissions or dependencies are missing. The automation should be considered implemented, but not yet demonstrated as a completely successful end-to-end promotion.

## 5. Responsible AI

The model's predictions can affect whether applicants receive access to credit, so predictive performance alone is not enough to establish that it is appropriate for lending. We generated SHAP-based explanations to identify features contributing to individual rejection predictions. Important global features included `EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_1`, `DAYS_EMPLOYED`, and `PREV_REFUSED_RATE`. Individual explanations show how an applicant's values differ from typical values and which factors increase or decrease the model's risk score. Examples are available in [`reports/explain/explanations.md`](../reports/explain/explanations.md).

Our fairness analysis compared 1,000 validation applicants across gender and age groups. Female applicants had a 79.4% approval rate, compared with 65.9% for male applicants. The false-positive rate, representing good applicants incorrectly rejected, was 18.5% for females and 29.9% for males. Approval rates also differed across age groups, from 58.7% for applicants aged 18–29 to 91.9% for applicants aged 60 and older.

The analysis also identified proxy concerns. A model trained to predict gender using the other 163 features achieved an AUC of 0.863. This indicates that removing the direct gender feature would not necessarily remove gender-related information. Income, credit history, age, occupation, and regional characteristics can all contain demographic information.

Our model tests also found that changing gender could change an applicant's predicted default probability by as much as 0.118219, substantially exceeding the allowed difference of 0.01. The fairness findings and test results are documented in [`docs/fairness_analysis.md`](fairness_analysis.md) and [`docs/model_card.md`](model_card.md).

For these reasons, we would not recommend using the current model to independently approve or reject real loan applications. A real lender would need additional fairness testing, legal and compliance review, human underwriting oversight, an explanation and appeal process, and continuous monitoring of approval rates, false-positive rates, true-positive rates, and calibration across demographic groups. The lender should also investigate proxy features and test whether removing or modifying sensitive information improves fairness without creating unacceptable performance losses.

## 6. What went wrong, and what we learned

Several problems during development showed us that building a model is only one part of deploying a reliable system.

**First, the model did not satisfy every behavioral test.** The weekday test found a maximum probability change of 0.004806, above its 0.001 limit. The gender test found a maximum change of 0.118219, above its 0.01 limit. Increasing income by 50% also increased risk scores for 35 applicants, with a maximum increase of 0.049387. These results taught us that a model can achieve acceptable aggregate validation metrics while still behaving in undesirable ways for particular applicants or input changes. We need to investigate model behavior, not just its AUC.

**Second, our Cloud Build environment initially lacked dependencies and source files.** The Cloud SDK slim image did not include Python, causing the data step to fail with `python3: command not found`. Later builds also failed when required modules such as `src.champion` and `src.outcomes` were missing from the build environment. We learned that local success does not guarantee that a clean cloud build has every required dependency and file. Reproducible builds need explicit environment setup and complete source control.

**Third, deployment encountered an IAM permission problem.** A retraining build successfully completed its data and training steps but failed during deployment because the build service account lacked `artifactregistry.repositories.downloadArtifacts`. This taught us to distinguish model-training errors from infrastructure and permission errors. A successful training run does not automatically mean a new model is serving.

**Fourth, the first Cloud Run request was much slower than later requests.** The measured first request took about 20.3 seconds, while the steady-request p95 was about 191 ms. We learned that serverless deployment introduces cold-start behavior that local model-inference measurements do not capture. Latency must be measured through the actual deployed API.

## 7. Next steps

With another month, we would focus on improving reliability, fairness, and production readiness.

First, we would resolve the remaining CI and deployment issues and demonstrate a complete automated retraining cycle. That includes verifying the drift-check function, Cloud Scheduler job, Cloud Build trigger, service-account permissions, challenger comparison, and promotion behavior. We would also record the final `decision.json` and outcomes report so that the champion/challenger decision is supported by measured results.

Second, we would investigate the known model-test failures. We would test removing or modifying sensitive features and demographic proxies, examine the effect of application weekday, and investigate why higher income increases risk for some applicants. Each candidate would need to be evaluated for both predictive performance and fairness.

Third, we would improve production monitoring by including delayed repayment outcomes, more detailed fairness alerts, and longer-term drift trends. A drift alert should trigger investigation rather than automatically proving that a model is inaccurate. Retraining should use reliable labeled outcomes and a recent holdout.

Finally, before a real lender used the system, we would require human approval before promoting a challenger, a canary deployment, a documented rollback procedure, stronger audit records, and formal legal and compliance review. The current project demonstrates an end-to-end academic credit-risk system, but these additional controls are necessary before it could responsibly support real lending decisions.