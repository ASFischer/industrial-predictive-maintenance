"""Rótulos. cls: 0 normal | 1 pré-falha (detectável) | 2 última hora (tardia) | 3 falha | 4 recuperação."""
import numpy as np
import pandas as pd

from .config import BIN, HORIZON, MIN_LEAD, RECOVERY

NORMAL, PRE, LATE, ABN, REC = range(5)


def find_episodes(abn: pd.Series):
    """Lista de (início, fim_exclusivo) dos trechos contíguos de falha."""
    a = abn.to_numpy(bool)
    edges = np.flatnonzero(np.diff(np.r_[False, a, False].astype(int)))
    idx = abn.index
    return [(idx[s], idx[e - 1] + BIN) for s, e in zip(edges[::2], edges[1::2])]


def make_cls(index: pd.DatetimeIndex, episodes, horizon=HORIZON, min_lead=MIN_LEAD, recovery=RECOVERY):
    cls = pd.Series(NORMAL, index=index)
    for start, end in episodes:
        cls[(index >= start - horizon) & (index < start - min_lead)] = PRE
        cls[(index >= start - min_lead) & (index < start)] = LATE
    for start, end in episodes:
        cls[(index >= end) & (index < end + recovery)] = REC
    for start, end in episodes:
        cls[(index >= start) & (index < end)] = ABN
    return cls


def make_target(cls: pd.Series):
    """1 = pré-falha (inclui a última hora, de propósito: é o trecho mais parecido com o precursor)."""
    return cls.isin([PRE, LATE]).astype(int)
