import numpy as np
import pandas as pd

from pdm.metrics import evaluate, recall_threshold, to_percentile

IDX = pd.date_range("2018-01-01", periods=1000, freq="10min")
START = IDX[600]


def run(alarm_at, cls_over=None):
    pct = pd.Series(0.0, IDX)
    pct[alarm_at] = 100
    cls = pd.Series(0, IDX)
    cls[(IDX >= START - pd.Timedelta("24h")) & (IDX < START - pd.Timedelta("1h"))] = 1
    cls[(IDX >= START - pd.Timedelta("1h")) & (IDX < START)] = 2
    cls[(IDX >= START) & (IDX < START + pd.Timedelta("1h"))] = 3
    return evaluate(pct, cls, [START], 90)


def test_detection_late_and_ignored():
    r = run(IDX[(IDX >= START - pd.Timedelta("5h")) & (IDX <= START - pd.Timedelta("4h50min"))])
    assert r["k"] == 1 and r["fa"] == 0 and 4.8 < r["lead_h"][0] < 5.2
    r = run(IDX[(IDX >= START - pd.Timedelta("30min")) & (IDX <= START - pd.Timedelta("20min"))])
    assert r["k"] == 0 and r["late"] == [True] and r["fa"] == 0      # tardio não conta
    r = run(IDX[(IDX >= START + pd.Timedelta("10min")) & (IDX <= START + pd.Timedelta("20min"))])
    assert r["fa"] == 0                                              # alarme na falha é ignorado


def test_false_alarm_cooldown_does_not_hide_event():
    fa = IDX[10:12].append(IDX[50:52])                               # 2 alarmes a < 24h: conta 1
    ev = IDX[(IDX >= START - pd.Timedelta("3h")) & (IDX <= START - pd.Timedelta("2h50min"))]
    r = run(fa.append(ev))
    assert r["fa"] == 1 and r["k"] == 1


def test_persistence_and_percentile():
    assert run(IDX[[10]])["fa"] == 0                                 # 1 janela só não dispara
    ref = np.arange(100)
    assert to_percentile(pd.Series([49.5, 200.0]), ref).tolist() == [50.0, 100.0]
    p = pd.Series(0.0, IDX)
    p[START - pd.Timedelta("5h"):START - pd.Timedelta("4h50min")] = 97
    assert recall_threshold(p, [START], margin=0.5) == 96.5
