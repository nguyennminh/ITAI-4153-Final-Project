<!-- PROVIDED: copy this file to docs/cost_note.md and fill in every placeholder.
     Source: Google Cloud Console -> Billing -> Reports (filter: this project; group by
     service; the last 30 days). Include a screenshot in docs/ if you like. -->

# Cost note

Team: Group 4 · Project: `credit-risk-group4-513720` · Period: November 2–December 1, 2026

## What we spent

The exact billed amounts must be copied from Google Cloud Console → Billing → Reports, filtered to project `credit-risk-group4-513720`, grouped by Service, for the last 30 days. The amounts below are intentionally marked as requiring the actual billing report; they cannot be determined from the deployment configuration alone.

| Service | Cost so far | What used it |
|---|---:|---|
| Cloud Run | Verify in Billing → Reports | The credit-risk API and drift-check function |
| Cloud Build | Verify in Billing → Reports | CI builds on pull requests and retraining builds |
| Artifact Registry | Verify in Billing → Reports | Stored container images for the API |
| Cloud Storage | Verify in Billing → Reports | Model bundles, training data, and feature-store files |
| Cloud Logging | Verify in Billing → Reports | API prediction logs, drift-check logs, and service logs |
| Cloud Scheduler | Verify in Billing → Reports | The hourly drift-check schedule |
| **Total** | **Verify in Billing → Reports** | Compare the billed total with the $300 project credit balance |

The amount of credit remaining should be checked separately in the Billing account's credit balance. The total billed amount and the amount of promotional credit consumed are not necessarily the same.

## What it would cost per month

For the current student-project setup, the expected monthly cost should be low because the API scales down when unused, the drift check runs only once per hour, and retraining happens only occasionally. A reasonable planning estimate is approximately **$0–$10 per month**, assuming the project stays within the applicable free tiers, stores relatively small model bundles, and does not generate unusually large logs or network traffic. This is an estimate, not an actual billing measurement.

For a real lender processing 10,000 applications per day:

- Monthly applications: 10,000 × 30 = **300,000 applications**.
- Assume one API request per application, 1 vCPU, 512 MiB memory, and an average processing time of 0.5 seconds.
- Monthly CPU usage: 300,000 × 0.5 seconds × 1 vCPU = **150,000 vCPU-seconds**.
- Monthly memory usage: 300,000 × 0.5 seconds × 0.5 GiB = **75,000 GiB-seconds**.
- Monthly requests: **300,000 requests**.

At the published Cloud Run request-based free-tier limits for `us-central1`, the example's 150,000 vCPU-seconds, 75,000 GiB-seconds, and 300,000 requests are below the respective monthly allowances. Therefore, the API compute and request charges could remain within the free tier under these assumptions. Actual usage will depend on model size, concurrency, processing time, and other workloads.

If average processing time increased to one second per application, CPU usage would become 300,000 vCPU-seconds. Subtracting the 180,000 vCPU-second free allowance leaves 120,000 billable vCPU-seconds. At $0.000024 per vCPU-second, that is approximately **$2.88 per month in CPU charges**, before considering other charges or free-tier usage shared by other projects.

Other services:

- **Cloud Build:** The first 2,500 build-minutes per billing account per month are free for the eligible default machine type. If CI and a few retraining builds use 500 minutes, the estimated build-minute charge is $0. Any usage above the allowance is charged separately.
- **Cloud Scheduler:** One hourly job runs approximately 24 × 30 = 720 times per month. Scheduler charges by job, not by execution. The first three jobs per billing account are free, so this one job can cost $0 if those free job slots are available.
- **Cloud Logging:** The first 50 GiB of eligible log ingestion per project per month is free. Logging costs can grow as the number of applications and prediction records increases.
- **Cloud Storage and Artifact Registry:** These costs depend on the size and number of stored datasets, model versions, and container images. They are mostly related to storage volume and retention rather than the number of API requests.

For the lender scenario, the costs that grow most directly with traffic are API compute, prediction logging, and any data transfer. Scheduler remains mostly fixed because it is still one hourly job. Build costs depend on how often CI and retraining run, while storage costs depend on how many model versions and datasets are retained.

The largest variable cost is expected to be API compute as application volume and processing time increase. Logging can become another significant expense if every prediction produces large records or logs are retained for a long time. These estimates exclude major changes such as additional infrastructure, paid data services, or unusually expensive retraining workloads.

## How we kept it cheap

We used several cost-control settings and practices:

- **Cloud Run minimum instances: 0.** The API can scale down to zero when it receives no traffic, avoiding the cost of keeping an idle instance running.
- **Cloud Run maximum instances: 2.** This limits the number of instances that can run simultaneously and helps prevent unexpected scaling costs. It also limits available capacity, so it would need to be reconsidered before serving a real lender.
- **Budget alert:** Use the project's configured Google Cloud budget alert to notify the team when spending approaches the budget limit. The alert threshold and notification recipients should be verified in Billing → Budgets & alerts.
- **Hourly drift checks:** The system uses one scheduled job rather than running the drift check continuously.
- **Controlled retraining:** Retraining is triggered by the configured monitoring workflow rather than being run continuously.
- **Cloud Build free tier:** Keep CI and retraining build minutes within the monthly free allowance where possible.
- **Storage cleanup:** Remove outdated container images, temporary files, and unnecessary model versions while retaining the versions needed for rollback.
- **Logging control:** Avoid writing unnecessary or excessively detailed records, and review log retention so that old logs do not accumulate unnecessarily.

The single change that would save the most money is keeping Cloud Run minimum instances at zero while the API is not receiving traffic. This avoids paying for idle compute. For a production lender, this decision should be balanced against cold-start latency and availability requirements.