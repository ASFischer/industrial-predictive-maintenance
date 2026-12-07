import numpy as np
import pandas as pd

from pdm.clean import apply_limits, fit_limits, flag_stuck, hampel_causal


def test_hampel_is_causal_and_keeps_rows():
    x = pd.Series(np.random.default_rng(0).normal(size=300))
    x[100] = 50
    a, spike = hampel_causal(x)
    y = x.copy()
    y[101:] += 1000
    b, _ = hampel_causal(y)
    assert len(a) == len(x) and spike[100] and abs(a[100]) < 5
    assert a[:101].equals(b[:101])  # mexer no futuro não muda o passado


def test_flatline_filters():
    n = 600
    df = pd.DataFrame(np.random.default_rng(1).normal(size=(n, 4)), columns=list("abcd"))
    df.loc[100:200, "a"] = 5.0                     # sensor travado isolado
    df.loc[300:400, :] = 1.0                       # sistema parado: todos juntos
    df["q"] = np.repeat(np.arange(n // 5), 5)      # quantizado: runs de 5 são normais
    s = flag_stuck(df, fit_rows=np.arange(n) < 100)
    assert s.loc[100:200, "a"].all()
    assert not s.loc[300:400, list("abcd")].any().any()
    assert not s["q"].any()


def test_limits():
    med = pd.DataFrame({"a": np.linspace(0, 1, 1000)})
    out = apply_limits(pd.DataFrame({"a": [0.5, 5.0]}), fit_limits(med))
    assert out["a"].tolist() == [False, True]
