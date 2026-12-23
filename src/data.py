"""Load the UCI SECOM files (or a synthetic stand-in) into one tidy table."""
from pathlib import Path

import numpy as np
import pandas as pd


def load(raw_dir: Path) -> pd.DataFrame:
    x = pd.read_csv(raw_dir / "secom.data", sep=r"\s+", header=None)
    x.columns = [f"s{i:03d}" for i in range(x.shape[1])]
    y = pd.read_csv(raw_dir / "secom_labels.data", sep=r"\s+", header=None, names=["label", "time"])
    if len(x) != len(y):
        raise ValueError(f"{len(x)} sensor rows but {len(y)} labels")
    head = pd.DataFrame({
        "time": pd.to_datetime(y["time"], format="%d/%m/%Y %H:%M:%S"),
        "fail": (y["label"] == 1).astype(int),
    })
    return pd.concat([head, x], axis=1).sort_values("time", kind="stable").reset_index(drop=True)


def synthetic(n: int = 1500, sensors: int = 60, seed: int = 3) -> pd.DataFrame:
    """INVENTED data for testing only. s000 and s001 are wired to cause failures."""
    rng = np.random.default_rng(seed)
    x = rng.normal(100, 5, (n, sensors))
    z = (x[:, :2] - 100) / 5
    p = 1 / (1 + np.exp(-(-3.6 + 1.3 * z[:, 0] - 1.1 * z[:, 1])))
    x[rng.random(x.shape) < 0.03] = np.nan
    x[:, -1] = 7.0  # a constant sensor, as the real file has many
    head = pd.DataFrame({
        "time": pd.date_range("2008-07-01", periods=n, freq="90min"),
        "fail": (rng.random(n) < p).astype(int),
    })
    return pd.concat([head, pd.DataFrame(x, columns=[f"s{i:03d}" for i in range(sensors)])], axis=1)


def sensor_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("s") and c[1:].isdigit()]


def usable_sensors(df: pd.DataFrame, max_missing: float = 0.4) -> list:
    """Drop sensors that are mostly empty or never change."""
    return [c for c in sensor_columns(df)
            if df[c].isna().mean() <= max_missing and df[c].nunique() > 1]
