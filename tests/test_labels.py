import pandas as pd

from pdm.data import load_frame
from pdm.labels import ABN, LATE, NORMAL, PRE, REC, find_episodes, make_cls


def test_seven_episodes_and_24h_label():
    f = load_frame()
    eps = find_episodes(f.abn.astype(bool))
    assert len(eps) == 7
    cls = make_cls(f.index, eps)
    for s, e in eps:
        assert (cls[s - pd.Timedelta("24h"):s - pd.Timedelta("10min")].isin([PRE, LATE])).all()
        assert cls[s - pd.Timedelta("1h"):s - pd.Timedelta("10min")].eq(LATE).all()  # última hora incluída
        assert cls[s - pd.Timedelta("24h10min")] == NORMAL
        assert cls[s] == ABN and cls[e] == REC and cls[e + pd.Timedelta("12h")] == NORMAL
