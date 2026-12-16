# An expected-loss rule cuts fraud cost 27% against the default 0.5 cut-off

On 284,807 card transactions (492 frauds), reviewing a transaction only when its fraud probability times its amount exceeds the cost of a review brought the cost of missed fraud plus reviews from €6,454 to €4,679, 27% less, on the held-out last 12 hours at an assumed €5 per review. It caught 74.9% of the fraud euros instead of 63.7%, with a similar number of alerts. The price is that it lets most small frauds through. The model is a Random Forest in scikit-learn, tested on a deduplicated, time-ordered split.

Project page: [sanjanamaini.github.io/fraud](https://sanjanamaini.github.io/fraud/?utm_source=github&utm_medium=readme&utm_campaign=fraud)

![Cost of four policies on the last 12 hours at a €5 and a €25 review cost; the expected-loss rule is cheapest in both](results/figures/policy_costs.png)

Missed fraud plus review cost on the last 12 hours, at €5 per review (left) and €25 (right). At €25 the threshold tuned on the validation window does worse than the default. Made by `notebooks/fraud_decisions.py`.

## The question

A fraud team does not need to know "is this fraud?" so much as which alerts are worth an analyst's time. A rule that treats a likely €1 card test and a likely €1,000 fraud the same spends that time where little money is at stake. The first version of this project answered the classification question. This one answers the decision, in euros, on transactions the model has never seen.

## The data

The ULB Machine Learning Group's [credit-card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Dal Pozzolo et al. 2015, Database Contents License): two days of European card traffic in September 2013, with 0.17% of transactions fraud. `V1` to `V28` are principal components of undisclosed features; only `Time` and `Amount` (euros) are raw. The 150 MB file is not committed. `scripts/get_data.py` downloads TensorFlow's public copy of it, which needs no account, and checks its SHA-256.

1,081 rows are exact duplicates, 19 of them frauds. Fraud money is concentrated: the median fraud is €9.25, but the 130 frauds above €100 carry 88.3% of the €60,128 stolen, and 27 frauds are for €0.

## How it works

Duplicates are dropped first, so no test row has a twin in training. The models train on the first 24 hours (272 frauds), calibrate and tune on hours 24 to 36 (87 frauds), and are tested once on the last 12 hours: 92,198 transactions, 114 frauds worth €16,412. The features are `V1` to `V28`, log(1 + amount) and the hour of day as a sine and cosine. Raw `Time` is dropped, because in a time split its test values lie outside anything seen in training.

Four models, with settings fixed in advance: logistic regression, a Random Forest (the first version's model type), gradient-boosted trees, and logistic regression on SMOTE-resampled data. With 0.17% fraud, accuracy is meaningless and ROC-AUC flatters, so they are ranked by average precision with 2,000 bootstrap resamples for the intervals.

Isotonic regression on the validation window turns the forest's scores into probabilities. Three policies then compete on the test window: flag at a score of 0.5, flag above the probability threshold that minimised cost on the validation window, or flag when the calibrated probability times the amount exceeds the review cost. A policy's cost is the fraud euros it misses plus the review cost times its alerts. The dataset carries no cost data, so review costs of €1, €5, €10 and €25 are all tried.

## What it found

The first version reported precision 0.974 and recall 0.765 on a random 20% split. Rerun with a fixed seed, the same design gives precision 0.963 and recall 0.786, so it holds up, but less precisely than it looks. Its test set held 98 frauds, which puts recall's 95% interval at 0.69 to 0.86, and 5 of those 98 had an identical twin in training.

On the honest test the Random Forest is still the best ranker: average precision 0.760 (95% interval 0.68 to 0.83), tied with gradient-boosted trees and more than 600 times the no-skill level of 0.0012. ROC-AUC sits between 0.963 and 0.972 for every model and hides the differences that average precision shows.

SMOTE lifts the logistic model's average precision from 0.60 to 0.70, but its scores average 0.090 when the real fraud rate is 0.0012, about 73 times too high. Read at face value they would flag 4,400 transactions in 12 hours. Resampling can help ranking; it is not calibration.

The decision rule matters more than the model:

| Review cost | Cost, 0.5 cut-off | Cost, best fixed threshold | Cost, expected-loss rule | Fraud euros caught (cut-off / rule) |
|---|---|---|---|---|
| €1 | €6,054 | €4,535 | €3,416 | 63.7% / 82.4% |
| €5 | €6,454 | €6,476 | €4,679 | 63.7% / 74.9% |
| €10 | €6,954 | €7,001 | €4,823 | 63.7% / 74.8% |
| €25 | €8,454 | €11,530 | €5,733 | 63.7% / 72.2% |

The expected-loss rule is cheapest at every review cost tried. At €5 it raises 112 alerts against the cut-off's 100 and spends them on large frauds instead of small ones. The fixed threshold, tuned on only 87 validation frauds, overfits and loses to the default at €25; the expected-loss rule needs no tuning beyond calibration.

The trade-off is in the count. At €5 the rule catches 35% of frauds against 68% for the cut-off. The 63 frauds of €10 or less are worth €123 together, and it lets 60 of them through while catching 25 of the 33 frauds over €100.

## What it does not show

Two days of data. The principal components were computed by the publisher over both days, a leak no user of this dataset can undo.

Review costs are assumptions, so a range is shown, and a caught fraud is assumed fully recovered.

A €0 card test has no expected loss, yet it is often the probe before a real fraud. Card testing needs its own pattern-based rule; amount-based triage answers a different question.

## Run it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/get_data.py     # downloads creditcard.csv (150 MB) and checks its SHA-256
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace fraud_decisions.ipynb
```

The notebook writes `results/metrics.json`, the two CSVs and the figures. Requirements are pinned and tested with Python 3.9.

## What is in here

```
scripts/get_data.py              downloads the data and checks its SHA-256
notebooks/fraud_decisions.py     the analysis (paired with fraud_decisions.ipynb, executed)
results/metrics.json             every number quoted above
results/ranking_quality.csv      average precision with its interval, and ROC-AUC, per model
results/decision_policies.csv    cost, alerts and catch rates per policy and review cost
results/figures/                 policy costs, precision-recall curves, transactions and frauds by hour
main.ipynb                       the first version, kept unchanged
```

Data credit: Machine Learning Group, Université Libre de Bruxelles (Dal Pozzolo et al. 2015), published on Kaggle under the Database Contents License.
