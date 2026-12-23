"""Statistical process control: p-chart for fail rate, individuals chart for sensors."""
import numpy as np
import pandas as pd


def p_chart(weekly: pd.DataFrame) -> pd.DataFrame:
    """weekly needs columns units, fails. Limits widen for weeks with few units."""
    out = weekly.copy()
    pbar = out["fails"].sum() / out["units"].sum()
    sigma = np.sqrt(pbar * (1 - pbar) / out["units"])
    out["fail_rate"] = out["fails"] / out["units"]
    out["center"] = pbar
    out["ucl"] = (pbar + 3 * sigma).clip(upper=1)
    out["lcl"] = (pbar - 3 * sigma).clip(lower=0)
    out["out_of_control"] = (out["fail_rate"] > out["ucl"]) | (out["fail_rate"] < out["lcl"])
    return out


def individuals_limits(values: pd.Series) -> tuple:
    """Center and 3-sigma limits, sigma estimated from the average moving range."""
    v = values.dropna()
    center = v.mean()
    sigma = v.diff().abs().mean() / 1.128
    return center, center - 3 * sigma, center + 3 * sigma
