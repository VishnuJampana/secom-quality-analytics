"""Do sensors still differ between failed and passed units made in the SAME week?

A plain comparison can pick up sensors that merely drifted while the fail rate
changed. This is a stratified rank-sum (van Elteren style) test, weeks as strata.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import data
import rootcause

ROOT = Path(__file__).resolve().parents[1]


def stratified_test(df: pd.DataFrame, sensor: str, week: pd.Series) -> tuple:
    """Return (z, p). Positive z means higher readings on failed units."""
    excess = variance = 0.0
    for _, part in df[[sensor, "fail"]].groupby(week):
        part = part.dropna()
        n, n_fail = len(part), int(part["fail"].sum())
        if n_fail == 0 or n_fail == n:
            continue
        ranks = part[sensor].rank()
        excess += ranks[part["fail"] == 1].sum() - n_fail * ranks.mean()
        variance += n_fail * (n - n_fail) / (n * (n - 1)) * ((ranks - ranks.mean()) ** 2).sum()
    if variance <= 0:
        return 0.0, 1.0
    z = excess / np.sqrt(variance)
    return z, 2 * norm.sf(abs(z))


def check(df: pd.DataFrame) -> pd.DataFrame:
    sensors = data.usable_sensors(df)
    week = df["time"].dt.to_period("W")
    plain = rootcause.rank_sensors(df, sensors).set_index("sensor")
    rows = [(s, *stratified_test(df, s, week)) for s in plain.index]
    out = pd.DataFrame(rows, columns=["sensor", "z_within_week", "p_within_week"]).set_index("sensor")
    out["p_within_week_adj"] = rootcause.benjamini_hochberg(out["p_within_week"].to_numpy())
    out["p_overall_adj"] = plain["p_adjusted"]
    return out


def main() -> None:
    out = check(data.load(ROOT / "data" / "raw"))
    out.to_csv(ROOT / "outputs" / "tables" / "sensor_within_week.csv")
    overall = out["p_overall_adj"] < 0.05
    within = out["p_within_week_adj"] < 0.05
    print(f"Significant overall: {overall.sum()}")
    print(f"Still significant within week: {(overall & within).sum()}")
    print(f"Significant within week, all sensors: {within.sum()}")
    cols = ["z_within_week", "p_within_week_adj", "p_overall_adj"]
    print("\nTop 4 from the first screen:\n", out.loc[out.sort_values("p_overall_adj").index[:4], cols])
    print("\nTop 8 within week:\n", out.sort_values("p_within_week").head(8)[cols])


if __name__ == "__main__":
    main()
