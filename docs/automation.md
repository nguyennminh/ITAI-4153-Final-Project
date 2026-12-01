<!-- PROVIDED: copy this file to docs/automation.md and fill in every placeholder.
     The check reads the build link from here. -->

# The automated loop (Week 7)

Team: Group 4

# The automated loop (Week 7)

Team: Group 4

| Part | Value |
|---|---|
| Drift-check function URL | Cloud Run function `drift-check`, Gen 2, region `us-central1`. Retrieve its exact URL using `gcloud functions describe drift-check --gen2 --region=us-central1 --format='value(serviceConfig.uri)'`. |
| Function's service account and roles | `drift-check@credit-risk-group4-513720.iam.gserviceaccount.com`: Logs Viewer (`roles/logging.viewer`), Cloud Build Builds Editor (`roles/cloudbuild.builds.editor`), Storage Object Admin on `credit-risk-models-group4` (`roles/storage.objectAdmin`), and Service Account User on the retrain build account (`roles/iam.serviceAccountUser`). |
| Schedule | Cloud Scheduler job `drift-check`, region `us-central1`, schedule `0 * * * *` (every hour at minute 0). Uses OIDC authentication with the drift-check service account. |
| Retrain trigger | Name: `retrain`; ID: retrieve using `gcloud builds triggers describe retrain --region=global --format='value(id)'`. Configuration: `cloudbuild_retrain.yaml`; branch: `main`; bucket substitution: `_BUCKET=credit-risk-models-group4`; service account: the same account used by `pr-checks`, identified in the recent build logs as `cloud-build-ci@credit-risk-group4-513720.iam.gserviceaccount.com`. |
| A finished retrain build | [Cloud Build #942cc240-b586-4e4d-ba25-6c8201e46c17](https://console.cloud.google.com/cloud-build/builds;region=global/942cc240-b586-4e4d-ba25-6c8201e46c17?project=credit-risk-group4-513720) |
| What that build decided | The exact decision for build `942cc240-...` must be verified from its `decision.json`. The later build `db755d02-4ffb-472e-b846-2ffb3d037481` successfully completed data download and retraining, but deployment failed because the build account lacked Artifact Registry Reader permission. That failure alone does not establish whether its challenger was promoted or kept. |
| The version serving now | The last confirmed champion loaded by the retraining pipeline was `models/v1`. Confirm the current serving version with `curl -s "$URL/model-info"`; the later deployment failure means a new serving version cannot be assumed. |

## Our alert thresholds, and why

The alert thresholds are stored in `config/alerts.yaml`. The values below are the settings currently in the repository.

| Setting | Value | Reason |
|---|---:|---|
| `psi_alert` | `0.10` | Detects meaningful feature distribution changes before they reach the Week 6 major-drift threshold of 0.25. This is useful for catching changes early. |
| `missing_increase` | `0.10` | Triggers an alert when a feature's missing-value share increases by at least 10 percentage points compared with the training reference. This catches data quality problems without alerting on small fluctuations. |
| `score_psi_alert` | `0.10` | Detects changes in the distribution of predicted default probabilities. This can reveal changes in applicant populations or model behavior even when individual feature changes are less obvious. |
| `min_requests` | `200` | Requires at least 200 predictions before evaluating a window. This reduces unreliable PSI calculations and false alarms from very small samples. Week 6 used batches of 1,000 applicants. |
| `window_minutes` | `60` | Evaluates the most recent hour of prediction logs so that changes can be detected regularly. |
| `cooldown_hours` | `6` | Prevents repeated retraining builds from starting too frequently when an alert continues to fire. |
| `top_features` | `20` | Monitors the 20 most important features identified through Week 6 SHAP analysis. This focuses monitoring on features with meaningful model influence. |
| `extra_features` | `AMT_INCOME_TOTAL`, `EXT_SOURCE_3`, `ANNUITY_INCOME_RATIO`, `CREDIT_INCOME_RATIO` | Adds the features identified in the Week 6 batch 2 drift diagnosis. |

The Week 6 batch 2 diagnosis found the following PSI values:

| Feature | PSI |
|---|---:|
| `AMT_INCOME_TOTAL` | 1.0969 |
| `EXT_SOURCE_3` | 0.5345 |
| `ANNUITY_INCOME_RATIO` | 0.4745 |
| `CREDIT_INCOME_RATIO` | 0.2605 |

All four features exceeded the Week 6 major-drift reference of 0.25. This is why they were added to the extra monitoring features. The lower 0.10 alert threshold provides an earlier warning rather than waiting until drift becomes major.

The missing-value threshold also helps identify data quality problems, while the minimum request count prevents the system from reacting to unreliable measurements. The six-hour cooldown avoids unnecessary repeated retraining.

## The loop, end to end

1. **Cloud Scheduler starts the monitoring process.** The `drift-check` Scheduler job runs every hour at minute 0. It sends an authenticated HTTP request to the private Cloud Run function using the drift-check service account.

2. **The drift-check function retrieves monitoring data.** The function reads `monitoring/drift_reference.json` from the private Cloud Storage bucket `credit-risk-models-group4`. It also retrieves the last 60 minutes of prediction logs from Cloud Logging for the `credit-risk-api` service.

3. **The function calculates drift.** The `window_stats` function calculates PSI for monitored features and model prediction scores. It also measures changes in missing-value shares. The `alerts` function compares those measurements against the values in `config/alerts.yaml`. Windows with fewer than 200 predictions are ignored.

4. **The function saves its results.** Each check writes its results to `monitoring/last_check.json`. If an alert fires, it also writes a `drift_alert` entry with WARNING severity to Cloud Logging. The function checks `monitoring/state.json` to enforce the six-hour cooldown.

5. **The function starts retraining when necessary.** If an alert fires and the cooldown has expired, the function uses the Cloud Build API to start the `retrain` trigger. It runs under the drift-check service account, which has Cloud Build permission to start the trigger and Service Account User permission on the build account.

6. **Cloud Build downloads the training data.** The retrain pipeline uses `cloudbuild_retrain.yaml`. Its `data` step downloads `features.parquet`, `store_extension.parquet`, and `labels.parquet` from the private bucket. It also checks the Cloud Run service's `MODEL_BUCKET` setting to identify the currently serving champion model.

7. **The retraining pipeline evaluates a challenger.** The `retrain` step runs `python -m src.cloud_retrain`. It trains a challenger using the existing champion's recipe and the labeled production data. The retraining configuration uses labeled batches 1 and 2, with 30% of labeled production applicants reserved as a recent holdout.

8. **The quality gate and decision function evaluate the challenger.** The pipeline compares the challenger against the champion on validation and recent data, runs the model tests, applies the Week 4 quality gate, and calls `decide` from `src/champion.py`. The decision uses the recent expected cost and the configured maximum cost increase of `0.0`.

9. **The challenger is registered.** The pipeline saves the new model bundle under the next available `models/vN/` folder in Cloud Storage. It also saves `model_info.json` and `decision.json`. Registering a model does not automatically make it the serving model.

10. **Cloud Run is updated only if the decision is promote.** If the decision is `promote`, the pipeline writes the new model location into `promote.txt`. The deploy step updates the `MODEL_BUCKET` environment variable of `credit-risk-api`. If the decision is `keep`, no deployment happens, and the existing champion continues serving.

The function runs as `drift-check@credit-risk-group4-513720.iam.gserviceaccount.com`. The retraining build runs under the build service account, identified in the recent logs as `cloud-build-ci@credit-risk-group4-513720.iam.gserviceaccount.com`.

A person can stop the automated loop by disabling the Cloud Scheduler job to prevent future checks, disabling the `retrain` Cloud Build trigger to prevent new retraining builds, or removing the function's Cloud Build permission. A person can also prevent a deployment by withholding the build account's Cloud Run update permissions. The current pipeline automatically deploys when its decision is `promote`; it does not yet require a separate human approval.

## What we would change for a real lender

1. **Wait for actual loan outcomes before retraining.** A drift alert indicates that applicant data or prediction scores have changed, but it does not prove that the model is making incorrect predictions. A real lender should wait until repayment and default outcomes become available before using new production data to retrain and evaluate the model.

2. **Require human approval before promoting a model.** The automated pipeline should register a challenger and produce its comparison report, but a model risk analyst should review its performance, fairness, and business impact before allowing it to become the production champion.

3. **Add email or chat notifications.** The system should notify the appropriate data science and model risk teams when drift is detected, retraining starts, a challenger is registered, or a deployment fails. This would make it easier to respond without constantly checking Cloud Logging and Cloud Build.

4. **Use a canary deployment.** Instead of immediately replacing the existing production model, the lender could route a small percentage of traffic to the challenger. Its performance could then be monitored before gradually increasing traffic.

5. **Implement automated rollback and stronger audit controls.** If the new model causes unexpected behavior, the service should be able to return to the previous champion. Every promotion, rejection, configuration change, and approval should also be recorded for auditing and regulatory review.