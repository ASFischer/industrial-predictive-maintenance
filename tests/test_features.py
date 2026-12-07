import numpy as np
import pandas as pd

from pdm.data import load_frame
from pdm.features import baseline_z, build_features
from pdm.labels import ABN, find_episodes, make_cls


def test_no_future_and_baseline_masking():
    f = load_frame().iloc[:8000]
    cls = make_cls(f.index, find_episodes(f.abn.astype(bool)))
    z, sd = baseline_z(f, cls)
    F = build_features(f, z, sd)
    t = 5000
    g = f.copy()
    num = g.columns.drop("abn")
    g.loc[g.index[t + 1:], num] = g.loc[g.index[t + 1:], num].astype(float) * 3 + 100  # destrói o futuro
    z2, sd2 = baseline_z(g, cls)
    F2 = build_features(g, z2, sd2)
    pd.testing.assert_frame_equal(F.iloc[:t + 1], F2.iloc[:t + 1])
    assert z.iloc[:287].isna().all().all()             # < 48h válidas -> NaN


def test_baseline_ignores_abnormal_rows():
    idx = pd.date_range("2018-01-01", periods=2000, freq="10min")
    f = pd.DataFrame({"med_01": 1.0 + np.random.default_rng(0).normal(0, .1, 2000),
                      "max_01": 1.0, "min_01": 1.0}, index=idx)
    f.loc[idx[1000:1200], "med_01"] = 1000.0
    cls = pd.Series(0, idx)
    cls.iloc[1000:1200] = ABN
    z, _ = baseline_z(f, cls)
    assert z["01"].iloc[1300:1500].abs().max() < 10    # sem a máscara a mediana/IQR explodiria
