"""Rank sensors by how differently they read on failed and passed units."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """False-discovery-rate adjusted p-values (we test hundreds of sensors)."""
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1].clip(max=1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def rank_sensors(df: pd.DataFrame, sensors: list) -> pd.DataFrame:
    rows = []
    for s in sensors:
        fail = df.loc[df["fail"] == 1, s].dropna()
        ok = df.loc[df["fail"] == 0, s].dropna()
        if len(fail) < 10 or len(ok) < 10:
            continue
        u, p = mannwhitneyu(fail, ok, alternative="two-sided")
        rows.append({
            "sensor": s,
            "effect": 2 * u / (len(fail) * len(ok)) - 1,  # rank-biserial, -1 to 1
            "median_fail": fail.median(),
            "median_pass": ok.median(),
            "p_value": p,
        })
    out = pd.DataFrame(rows)
    out["p_adjusted"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out.sort_values(["p_value", "sensor"]).reset_index(drop=True)
