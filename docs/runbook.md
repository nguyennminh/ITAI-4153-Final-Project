<!-- PROVIDED: copy this file to docs/runbook.md and fill in every placeholder.
     Written for a teammate who is woken up at 3 am: exact commands, no theory. -->

# Runbook: credit-risk service

# Runbook: credit-risk service

Team: Group 4 · Service: `credit-risk-api` · URL: retrieve using the command below · Project: `credit-risk-group4-513720` · Bucket: `credit-risk-models-group4`

**Quick service details**

- Region: `us-central1`
- Production endpoint: `https://YOUR-CLOUD-RUN-URL`
- Health endpoint: `/health`
- Model information: `/model-info`
- Prediction endpoint: `/predict`
- Current known champion folder: `gs://credit-risk-models-group4/models/v1`

Get the service URL:

```bash
gcloud run services describe credit-risk-api \
  --region=us-central1 \
  --project=credit-risk-group4-513720 \
  --format='value(status.url)'
```

## Who and where

**On-call:** Group 4 project team. The teammate assigned to monitor the service should coordinate with the other Group 4 members. No individual on-call contact or paging integration is configured in this project.

**Google Cloud dashboards and logs**

| Resource | Link |
|---|---|
| Cloud Run service | https://console.cloud.google.com/run/detail/us-central1/credit-risk-api/metrics?project=credit-risk-group4-513720 |
| Cloud Run revisions | https://console.cloud.google.com/run/detail/us-central1/credit-risk-api/revisions?project=credit-risk-group4-513720 |
| Logs Explorer – drift alerts | https://console.cloud.google.com/logs/query?project=credit-risk-group4-513720 |
| Cloud Build history | https://console.cloud.google.com/cloud-build/builds?project=credit-risk-group4-513720 |
| Cloud Storage models | https://console.cloud.google.com/storage/browser/credit-risk-models-group4/models?project=credit-risk-group4-513720 |

**Logs Explorer query for drift alerts**

```text
resource.type="cloud_run_revision"
resource.labels.service_name="drift-check"
severity>=WARNING
"drift_alert"
```

**Logs Explorer query for API errors**

```text
resource.type="cloud_run_revision"
resource.labels.service_name="credit-risk-api"
severity>=ERROR
```

## 1. A drift alert fires

**How to notice it**

The drift-check function runs hourly through Cloud Scheduler. A warning is written to Cloud Logging when monitored features or prediction scores exceed their configured thresholds. The function also writes its latest check to `monitoring/last_check.json` in the Cloud Storage bucket.

**First three things to check**

1. **Which features drifted?**
   - Open the latest drift report.
   - Identify the features with the highest PSI.
   - Pay particular attention to `AMT_INCOME_TOTAL`, `EXT_SOURCE_3`, `ANNUITY_INCOME_RATIO`, and `CREDIT_INCOME_RATIO`.
   - Check whether the score distribution also changed.

2. **How large is the drift?**
   - Compare feature PSI against `psi_alert: 0.10`.
   - Compare score PSI against `score_psi_alert: 0.10`.
   - A PSI of 0.25 or higher indicates major drift based on the Week 6 reference.
   - Check whether missing-value shares increased by at least 0.10 (10 percentage points).

3. **Is the data correct?**
   - Check the upstream feature generation and prediction logs.
   - Look for missing columns, incorrect data types, unexpected null values, duplicated applicants, or changes in feature calculation.
   - Determine whether the change is caused by a data pipeline bug or a genuine change in applicant characteristics.

**When to allow automated retraining**

Allow the retraining pipeline to proceed when:
- The incoming data is valid and correctly formatted.
- The drift is supported by enough requests (`min_requests: 200`).
- There is no known upstream data issue.
- The labeled training data and retraining configuration are available.
- The retraining pipeline can evaluate the challenger against the existing champion.

**When to stop retraining**

Stop or disable the automated process when:
- An upstream data pipeline is producing incorrect features.
- The drift is caused by a broken data source or incorrect missing-value handling.
- Training labels are invalid or incomplete.
- The retraining process repeatedly fails.
- A challenger fails the quality gate or has worse expected cost.

To stop future automated checks:

```bash
gcloud scheduler jobs pause drift-check \
  --location=us-central1 \
  --project=credit-risk-group4-513720
```

To disable the retrain trigger:

```bash
gcloud builds triggers delete retrain \
  --region=global \
  --project=credit-risk-group4-513720
```

Only delete the trigger when necessary; pausing Scheduler is the preferred first action.

**Who to notify**

Notify the Group 4 project team. Include the alert time, affected features, PSI values, missing-value changes, number of requests, and whether retraining was allowed or stopped.

## 2. The service is slow or failing

**What counts as slow**

Use the Week 5 latency report (`reports/latency.json`) as the service baseline.

- Week 5 measured p95: **[INSERT THE ACTUAL `p95_ms` VALUE FROM WEEK 5] ms**.
- Investigate sustained p95 latency above this baseline.
- Treat repeated HTTP 5xx responses, failed health checks, or an unavailable prediction endpoint as an incident.

The latency script measures the first request separately because it may include a Cloud Run cold start. The remaining requests provide the p50, p95, maximum, and mean response times.

To measure the live service again:

```bash
python run.py latency --url https://credit-risk-api-4fq73qaaha-uc.a.run.app
```

The results are written to:

```text
reports/latency.json
```

**Where to look**

1. Cloud Run metrics:
   https://console.cloud.google.com/run/detail/us-central1/credit-risk-api/metrics?project=credit-risk-group4-513720

2. Cloud Run logs:
   https://console.cloud.google.com/logs/query?project=credit-risk-group4-513720

3. Cloud Build history:
   https://console.cloud.google.com/cloud-build/builds?project=credit-risk-group4-513720

4. Service health:

```bash
curl -i https://credit-risk-api-4fq73qaaha-uc.a.run.app/health
```

5. Model information:

```bash
curl -i https://credit-risk-api-4fq73qaaha-uc.a.run.app/model-info
```

**Common causes and what to do**

| Cause | What to check | Action |
|---|---|---|
| Cold starts | First request is much slower than later requests | Allow the instance to finish starting and loading the model. Check startup logs and first-request latency. |
| Bad model bundle | Model fails to load, `/health` reports `model_loaded: false`, or `/model-info` fails | Check that `model.joblib`, `model_info.json`, and `feature_store.parquet` exist in the configured model folder. Roll back to a known-good model if necessary. |
| Instance limit | Cloud Run shows instance saturation, high concurrency, or resource pressure | Review instance and concurrency settings. Increase the configured capacity if justified. |
| Application error | Logs show Python exceptions or HTTP 500 responses | Identify the failing endpoint and exception. Fix the cause or roll back the latest model deployment. |
| Permission error | Logs show `PERMISSION_DENIED` or model download failures | Check the Cloud Run service account's Cloud Storage permissions and the configured bucket. |

**Important:** Do not repeatedly restart or redeploy the service without identifying the failure. Capture the logs first, unless the service is completely unavailable and immediate recovery is necessary.

## 3. A bad model is serving: roll back

Use rollback when a newly promoted model causes unexpected predictions, worse business cost, model loading failures, or other serious production issues.

The known champion folder from the project history is `models/v1`. Always verify the previous known-good version before rolling back.

**Step 1: Identify the version currently serving**

```bash
curl -s https://credit-risk-api-4fq73qaaha-uc.a.run.app/model-info
```

Record the current version and identify the previous known-good version.

**Step 2: Roll back the registered model locally**

From the repository root, run:

```bash
python run.py rollback --version N
```

Replace `N` with the previous known-good model version.

This restores the earlier registered model as the champion in the local project environment. It does not, by itself, update the live Cloud Run service.

**Step 3: Update Cloud Run from Cloud Shell**

Set the project and service details:

```bash
gcloud config set project credit-risk-group4-513720

SERVICE=credit-risk-api
REGION=us-central1
BUCKET=credit-risk-models-group4
VERSION=N
```

Update the service to load the previous model bundle:

```bash
gcloud run services update "$SERVICE" \
  --region="$REGION" \
  --project=credit-risk-group4-513720 \
  --update-env-vars="MODEL_BUCKET=gs://${BUCKET}/models/v${VERSION}"
```

Replace `N` with the actual previous known-good version.

**Step 4: Verify the rollback**

Check the service health:

```bash
curl -i https://credit-risk-api-4fq73qaaha-uc.a.run.app/health
```

Check the serving model:

```bash
curl -s https://credit-risk-api-4fq73qaaha-uc.a.run.app/model-info
```

The returned model version should match the version you selected for rollback.

Finally, send a test prediction:

```bash
curl -X POST https://credit-risk-api-4fq73qaaha-uc.a.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"SK_ID_CURR": 100021}'
```

Confirm that:
- The API returns HTTP 200.
- The returned `model_version` matches the previous version.
- The probability and decision fields are present.
- The service is no longer showing the original model failure.

**Step 5: Record rollback time**

Record the time the rollback started and the time the previous model was confirmed as serving.

Practiced rollback duration: **[INSERT ACTUAL TIME FROM YOUR ROLLBACK PRACTICE]**.

Do not claim a rollback duration until the procedure has been practiced and timed.

## 4. After an incident

After service is restored, document the incident in the project repository under `docs/incident_reports/`. Create a separate Markdown report for each incident.

Record:

1. Incident date and start/end times.
2. Who detected the issue and who responded.
3. The symptoms, affected endpoints, and impact on predictions.
4. Relevant Cloud Run logs and Cloud Build links.
5. The model version that was serving when the issue occurred.
6. The drift measurements, PSI values, and missing-value changes, if applicable.
7. The root cause, such as upstream data problems, a bad model bundle, or deployment permissions.
8. Whether automated retraining was allowed or stopped.
9. The actions taken to resolve the incident.
10. Whether rollback was necessary, including the previous and restored model versions.
11. The total time to restore service.
12. Follow-up tasks to prevent the same issue from happening again.

**After the report is complete:**
- Confirm `/health` returns a healthy response.
- Confirm `/model-info` reports the expected model version.
- Confirm `/predict` works with a valid applicant.
- Check Cloud Run logs for new errors.
- Notify the Group 4 team that the incident is resolved.
- Update this runbook if the recovery procedure changed.