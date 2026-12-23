# Results summary

- Units: 1,567; fails: 104 (6.6%).
- Dates: 2008-07-19 to 2008-10-17.
- Sensors: 590 in file, 442 usable.
- p-chart: 1 of 14 weeks outside 3-sigma limits.
- Sensors differing after false-discovery correction (p < 0.05): 17.
- Top candidates to investigate: s059, s103, s510, s477.

## Model on later, unseen units

- logistic_regression: ROC AUC 0.60, PR AUC 0.12 (random 0.06); top 10% riskiest units contain 5 of 26 fails.
- random_forest: ROC AUC 0.56, PR AUC 0.07 (random 0.06); top 10% riskiest units contain 4 of 26 fails.

Note: no sensor stayed significant in the same-week check. See README.
