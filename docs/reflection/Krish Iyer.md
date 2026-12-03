<!-- PROVIDED: EVERY team member copies this file to docs/reflections/<your-name>.md and
     writes their own (300-600 words). Individual: not written together. -->

# Individual reflection

**Name:** Krish Iyer · **Team:** Group 4

## What I built

In Week 1 I wrote the table summary for our 5,000-applicant sample (row counts and the sample
hash), worked through the EDA notebook, trained the logistic regression baseline (validation
AUC 0.710), and wrote the problem statement and data card.

In Week 2 I worked on the bureau and previous-application aggregations, the join and the
leakage table. I also moved the project from a `credit-risk-week1/` subfolder to the
repository root, where each week's starter expects it.

In Week 3 I added four boosting variations aimed at the default model's train AUC of 1.000 and
wrote the experiment notes from the 11 runs.

In Week 5 I wrote the Dockerfile, the `summarize` function for the latency script, finished
the API design note, and wrote `docs/api.md` and `docs/deployment.md`. After Minh deployed the
service, I measured its latency and filled in the live numbers. Minh and Calvin built most of
the Week 6 monitoring and the Week 7 retraining loop.

## The hardest problem I solved

The hardest problem was making sure the model would load in the container the same way it
loaded on a laptop. The exported bundle is a joblib pickle of a scikit-learn pipeline, and the
export writes the Python version it ran on into `requirements-api.txt`. My laptop runs Python
3.14 and Minh's runs 3.13. When I exported on mine, that line changed to 3.14.4 and no longer
matched the `python:3.13-slim` image. Without Docker installed I couldn't build the image to
catch it. I noticed only because git showed `requirements-api.txt` as changed. We kept the
image on 3.13, and the bundle in the bucket was exported on Minh's laptop. I wrote that rule into the "How to deploy a new model" steps. Next time I
would install Docker early, build the image before pushing, and agree on one Python version
for the team in Week 1.

## Something I understand now that I did not in Week 1

I now understand how much of a difference between two models can be chance. In Week 3 I
expected tuning to give clear wins. The best single change, `hgb_l2`, beat the default by 0.007
in cross-validated AUC, while the fold-to-fold standard deviation was about 0.03. On the
validation split, which has only 81 defaults, boosting runs with nearly equal CV AUC ranged from
0.697 to 0.756. Our final model's validation AUC is 0.747, but its 95% interval runs from 0.693
to 0.801. Its lead over the tuned tree (0.045) has an interval that includes zero. Now I check
the interval first and treat a gap smaller than the noise as no difference.

## How the team worked

Splitting each week into parts worked well, with one person bringing in the starter.
Requiring a green Cloud Build check before merging also kept broken code off `main`. The
repository layout gave us trouble in Week 2. Calvin and I restructured the code in different
ways at the same time, and merging the two took longer than writing the features. The other
weak point was cloud access. I didn't have access to the Google Cloud project, so deployment
and anything touching the bucket waited on Minh. On the Week 5 deadline the service had to be
live before I could measure latency or tag the release. In a future team I would give everyone
cloud access in the first week, agree on the folder layout before the first commit and keep
pull requests small.
