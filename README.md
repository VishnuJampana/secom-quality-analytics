# Manufacturing Defect Analysis: SPC, Root Cause and Failure Prediction

Which production weeks went out of control, which sensors are linked to failed units, and can
failures be predicted in advance? Built in Python and SQL on semiconductor production data.

## Key findings

1. **The data:** 1,567 units from 19 July to 17 October 2008, with 104 fails (6.6%).
2. **The process shifted.** The weekly fail rate was above average in the first six weeks and below it in seven of the last eight. One week (28 July: 10 fails in 48 units, 20.8%) was above the 3-sigma limit.
3. **The first sensor screen was misleading.** Comparing all failed and passed units, 17 of 442 usable sensors differed after false-discovery correction.
4. **None held up within the same week.** After comparing units made in the same week, 0 sensors passed the correction. Much of the first result may reflect sensors and fail rate changing over the same period. The closest leads are s059 and s021 (adjusted p = 0.11), which are not significant.
5. **Failures could not be reliably predicted.** On the later 30% of units (26 fails), logistic regression reached ROC AUC 0.60 and random forest 0.56, where 0.50 is guessing.

**What I would do next:** find out what changed on the line around late August, then collect more failed units before naming a root cause. Finding no significant sensor does not prove that none matters, because the number of fails is small.

![p-chart](outputs/charts/01_p_chart.png)
![First sensor screen, before the same-week check](outputs/charts/02_top_sensors.png)
![Control charts](outputs/charts/03_control_charts.png)

## Data

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) (McCann and Johnston, 2008, CC BY 4.0):
1,567 production units, sensor readings, a pass/fail test result and a timestamp. Sensor names are
anonymous, so results point to sensors to investigate, not to named machine parts.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
make data   # download from UCI
make run
PYTHONPATH=src python3 src/within_week.py
```

`make sample` runs on invented data to check the code. Never report those numbers.

## Method

1. **SQL** groups units and fails by week.
2. **p-chart** flags weeks whose fail rate is outside 3-sigma limits.
3. **Root-cause screen:** Mann-Whitney test per sensor with false-discovery correction.
4. **Same-week check:** a stratified rank-sum test with weeks as strata, to separate failure links from drift over time.
5. **Control charts** for the four sensors ranked top by the first screen.
6. **Models:** logistic regression and random forest, trained on the earlier 70% of units and
   tested on the later 30%, compared with random ranking.

## Limitations

- Fails are rare, so model scores are uncertain.
- A sensor linked to failure is a lead for an engineer, not proof of cause.
- Control limits are computed from the same period they are applied to.
