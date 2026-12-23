import numpy as np
import pandas as pd

import data
import model
import pipeline
import rootcause
import spc


def test_loader_reads_secom_format(tmp_path):
    (tmp_path / "secom.data").write_text("1.0 NaN\n2.0 3.0\n")
    (tmp_path / "secom_labels.data").write_text('1 "19/07/2008 12:32:00"\n-1 "19/07/2008 11:55:00"\n')
    df = data.load(tmp_path)
    assert df["fail"].tolist() == [0, 1]  # sorted by time, -1 means pass
    assert df["s000"].tolist() == [2.0, 1.0]


def test_usable_sensors_drops_constant_and_empty():
    df = pd.DataFrame({"s000": [1, 2, 3], "s001": [5, 5, 5], "s002": [np.nan, np.nan, 1.0]})
    assert data.usable_sensors(df) == ["s000"]


def test_p_chart_flags_a_bad_week():
    out = spc.p_chart(pd.DataFrame({"units": [200] * 10, "fails": [10] * 9 + [60]}))
    assert out["out_of_control"].tolist() == [False] * 9 + [True]


def test_individuals_limits():
    center, lcl, ucl = spc.individuals_limits(pd.Series([10, 12, 10, 12]))
    assert center == 11
    assert np.isclose(ucl - center, 3 * 2 / 1.128)
    assert np.isclose(center - lcl, ucl - center)


def test_benjamini_hochberg():
    got = rootcause.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(got, [0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_root_cause_finds_planted_sensors():
    df = data.synthetic()
    top = rootcause.rank_sensors(df, data.usable_sensors(df))["sensor"].head(2)
    assert set(top) == {"s000", "s001"}


def test_split_keeps_time_order():
    train, test = model.time_split(data.synthetic())
    assert train["time"].max() < test["time"].min()


def test_pipeline_end_to_end(tmp_path):
    pipeline.run(data.synthetic(), tmp_path, True)
    assert (tmp_path / "summary.md").exists()
    assert len(list((tmp_path / "charts").glob("*.png"))) == 3
