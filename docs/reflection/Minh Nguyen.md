<!-- PROVIDED: EVERY team member copies this file to docs/reflections/<your-name>.md and
     writes their own (300-600 words). Individual: not written together. -->

# Individual reflection

**Name:** Minh Nguyen · **Team:** Group 4

## What I built

Throughout this project, I worked on several parts of the credit-risk system, especially the implementation, testing, and deployment components.

During the earlier weeks, I worked with the feature engineering and modeling portions of the project. I learned how to combine applicant information with historical financial records to create useful features for predicting credit risk. I also worked with the model evaluation process, including ROC-AUC, expected cost, calibration, and selecting a decision threshold based on the 10:1 cost ratio.

During the API and deployment weeks, I worked on the FastAPI application and its supporting components. This included understanding how the API retrieves applicant information from the feature store, accepts optional overrides, and returns a prediction. I also worked with prediction logging and monitoring so that the system could track its behavior after deployment.

In the final weeks, I spent considerable time working on the automated monitoring and retraining workflow. I helped complete missing implementation pieces, troubleshoot Cloud Build failures, and work through deployment configuration issues. I also contributed to the documentation for monitoring, automation, and the production runbook.

## The hardest problem I solved

One of the hardest problems I encountered was getting the automated retraining and deployment pipeline to work correctly in Google Cloud.

Initially, Cloud Build failed because the build environment did not have Python installed. After addressing that, additional errors appeared because required project modules were missing. Later, the training portion of the pipeline succeeded, but deployment failed because the Cloud Build service account did not have permission to download artifacts from Artifact Registry.

I found the causes by examining the Cloud Build logs and identifying which pipeline step failed. This helped me understand that not every deployment failure is caused by incorrect Python code or a problem with the model. Some problems come from the environment, missing dependencies, or cloud permissions.

If I were doing this again, I would test the pipeline in a clean environment earlier and verify all service-account permissions before attempting deployment.

## Something I understand now that I did not in Week 1

One important concept I understand much better now is that a model with good evaluation metrics does not necessarily make good decisions.

For example, our project used a 10:1 cost ratio, meaning approving someone who defaults is ten times more expensive than rejecting someone who would have repaid. This means selecting a decision threshold is just as important as choosing a model with a good ROC-AUC.

I also learned that monitoring the model after deployment is necessary. During batch 2, several features showed significant drift, including `AMT_INCOME_TOTAL` with a PSI of 1.0969. Interestingly, the prediction-score PSI remained relatively low. This showed me that prediction scores can appear stable even when the underlying applicant data changes significantly. A production system needs to monitor both its inputs and outputs.

## How the team worked

Our team was able to divide the project into different responsibilities and gradually combine the individual components into a complete system. Having separate weekly assignments and documentation helped us keep track of what needed to be completed.

One challenge was that different components sometimes depended on files or implementations that were not yet available or fully integrated. This made debugging more difficult, especially when a problem in one part of the project caused another part of the pipeline to fail.

In a future team project, I would recommend integrating everyone's work earlier and having regular checks to make sure all components work together. I would also establish clearer deadlines for completing individual components so that there is enough time for integration testing. Overall, this project helped me understand how much coordination is required to turn a machine learning model into a working production system.