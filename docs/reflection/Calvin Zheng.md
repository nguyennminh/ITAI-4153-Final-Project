<!-- PROVIDED: EVERY team member copies this file to docs/reflections/<your-name>.md and
     writes their own (300-600 words). Individual: not written together. -->

# Individual reflection

**Name:** Calvin Zheng · **Team:** Group 4

## What I built

In Week 2, I wrote the code that turns an applicant’s previous applications into one row of credit history. I calculated features such as the share of applications approved or refused, the average amount requested, and the status of the most recent application.

In Week 3, I worked on model training and evaluation. I implemented stratified cross-validation so each fold had roughly the same proportion of defaults. I also added an experiment with L2 regularization to test whether limiting the model’s fit to the training data would improve its performance on applicants it had not seen.

In Week 4, I built the quality gate and configured Cloud Build to install dependencies, run lint checks, run tests, and check the candidate model against our thresholds. In Week 6, I added prediction logging so we could trace which features, model version, and decision threshold produced a particular decision. I also implemented the population stability index (PSI) calculation we used to compare new data with our reference distribution.

## The hardest problem I solved

The hardest part for me was joining credit history to the training data without changing what a row represented. The training table had one row per applicant, but the history table could have several. A direct join could run without errors while quietly giving an applicant with five previous applications five times the weight of an applicant with one.

I addressed this by summarizing the history before joining it. I added checks for duplicate applicant IDs and verified that the completed table contained the same applicants and row count as the original. I also treated missing values differently depending on their meaning. Someone with no previous applications has a count of zero, but their average previous loan amount is unknown. Next time, I would start with a small example containing applicants with zero, one, and several previous applications so I could check those cases by hand.

## Something I understand now that I did not in Week 1

I now understand why we measure both ROC-AUC and the cost of lending decisions. Our candidate had a validation ROC-AUC of about 0.747. That tells me how well it ranked risky applicants, but it does not tell me where to set the cutoff for rejecting an application.

Using the same model on the same validation data, the expected cost per applicant was 0.800 at a threshold of 0.50 and 0.533 at 0.08. The ranking stayed the same, but the decisions changed. Seeing those numbers helped me understand why our quality gate checks both an AUC floor and a cost ceiling.

## How the team worked

The weekly checkpoints helped us divide the work. The quality gate gave us a shared definition of what a model change had to pass before merging. One difficulty I ran into was reconciling my local commit with changes already on `main`. Resolving a conflict in a generated report made it clear that the report also had to match the code that produced it.

On a future project, I would use smaller pull requests and agree on who regenerates each shared report. That would give teammates a clearer record of which code and results belong together.