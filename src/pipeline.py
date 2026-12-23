"""Load -> SQL -> SPC -> root cause -> model -> CSVs, charts and summary."""
import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import data
import model
import rootcause
import spc

ROOT = Path(__file__).resolve().parents[1]

WEEKLY_SQL = """
SELECT date(time, 'weekday 0', '-6 days') AS week_start,
       COUNT(*) AS units,
       SUM(fail) AS fails
FROM units
GROUP BY week_start
ORDER BY week_start
"""


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(df: pd.DataFrame, out: Path, synthetic: bool) -> None:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    note = " (SYNTHETIC TEST DATA)" if synthetic else ""
    sensors = data.usable_sensors(df)

    with closing(sqlite3.connect(":memory:")) as conn:
        df[["time", "fail"]].assign(time=df["time"].astype(str)).to_sql("units", conn, index=False)
        weekly = spc.p_chart(pd.read_sql_query(WEEKLY_SQL, conn))
    ranked = rootcause.rank_sensors(df, sensors)
    scores = model.evaluate(df, sensors)

    weekly.to_csv(out / "tables" / "weekly_p_chart.csv", index=False)
    ranked.to_csv(out / "tables" / "sensor_ranking.csv", index=False)
    scores.to_csv(out / "tables" / "model_scores.csv", index=False)
    top = ranked["sensor"].head(4).tolist()
    df[["time", "fail"] + top].to_csv(out / "tables" / "top_sensor_readings.csv", index=False)

    x = pd.to_datetime(weekly["week_start"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, weekly["fail_rate"], marker="o", label="Weekly fail rate")
    ax.plot(x, weekly["center"], color="gray", label="Average")
    ax.step(x, weekly["ucl"], where="mid", color="firebrick", ls="--", label="3-sigma limits")
    ax.step(x, weekly["lcl"], where="mid", color="firebrick", ls="--")
    ax.set_title("p-chart of weekly fail rate" + note)
    ax.legend()
    fig.autofmt_xdate()
    save(fig, out / "charts" / "01_p_chart.png")

    head = ranked.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(head["sensor"], head["effect"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Sensors that differ most on failed units" + note)
    ax.set_xlabel("Effect size (positive = higher when failing)")
    save(fig, out / "charts" / "02_top_sensors.png")

    fig, axes = plt.subplots(len(top), 1, figsize=(10, 2.4 * len(top)), sharex=True, squeeze=False)
    for ax, s in zip(axes[:, 0], top):
        center, lcl, ucl = spc.individuals_limits(df.loc[df["fail"] == 0, s])
        ax.plot(df["time"], df[s], ".", ms=2, color="steelblue")
        bad = df[df["fail"] == 1]
        ax.plot(bad["time"], bad[s], "x", color="firebrick", ms=4)
        for level, style in ((center, "-"), (lcl, "--"), (ucl, "--")):
            ax.axhline(level, color="gray", ls=style, lw=0.8)
        ax.set_ylabel(s)
    axes[0, 0].set_title("Control charts, limits from passing units (x = fail)" + note)
    save(fig, out / "charts" / "03_control_charts.png")

    signals = int(weekly["out_of_control"].sum())
    significant = int((ranked["p_adjusted"] < 0.05).sum())
    lines = [f"# Results summary{note}", "",
             f"- Units: {len(df):,}; fails: {int(df['fail'].sum()):,} ({100 * df['fail'].mean():.1f}%).",
             f"- Dates: {df['time'].min():%Y-%m-%d} to {df['time'].max():%Y-%m-%d}.",
             f"- Sensors: {len(data.sensor_columns(df))} in file, {len(sensors)} usable.",
             f"- p-chart: {signals} of {len(weekly)} weeks outside 3-sigma limits.",
             f"- Sensors differing after false-discovery correction (p < 0.05): {significant}.",
             f"- Top candidates to investigate: {', '.join(top)}.", "",
             "## Model on later, unseen units", ""]
    for r in scores.itertuples():
        lines.append(f"- {r.model}: ROC AUC {r.roc_auc:.2f}, PR AUC {r.pr_auc:.2f} "
                     f"(random {r.pr_auc_random:.2f}); top 10% riskiest units contain "
                     f"{r.fails_caught_in_top_10pct} of {r.test_fails} fails.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="use invented test data")
    args = parser.parse_args()
    if args.sample:
        run(data.synthetic(), ROOT / "outputs" / "_sample", True)
        return 0
    raw = ROOT / "data" / "raw"
    if not (raw / "secom.data").exists():
        print("Data not found. Run: make data", file=sys.stderr)
        return 2
    run(data.load(raw), ROOT / "outputs", False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
