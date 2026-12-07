"""Períodos e leave-one-event-out (LOEO) só no desenvolvimento."""
import numpy as np
import pandas as pd

from .config import DEV_END, PURGE
from .labels import LATE, NORMAL, PRE


def dev_mask(index):
    return np.asarray(index <= DEV_END)


def loeo_folds(index, cls, episodes):
    """Um fold por evento do desenvolvimento. Bloco = trecho contíguo ao redor do evento, cortado
    no meio entre eventos vizinhos. Treino = resto do dev, sem o bloco e sem 48h de cada lado."""
    eps = [e for e in episodes if e[0] <= DEV_END]
    start0, end0 = index[0], DEV_END + pd.Timedelta("1s")
    cuts = [start0] + [eps[i][1] + (eps[i + 1][0] - eps[i][1]) / 2 for i in range(len(eps) - 1)] + [end0]
    usable = np.asarray(cls.isin([NORMAL, PRE, LATE]))
    folds = []
    for k in range(len(eps)):
        block = np.asarray((index >= cuts[k]) & (index < cuts[k + 1]))
        near = np.asarray((index >= cuts[k] - PURGE) & (index < cuts[k + 1] + PURGE))
        folds.append(dict(event=k, block=block, train=dev_mask(index) & ~near & usable))
    return folds
