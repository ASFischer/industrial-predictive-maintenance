"""Limpeza que não depende de rótulo."""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import HAMPEL_K, HAMPEL_WIN, STUCK_MIN


def hampel_causal(s: pd.Series, win=HAMPEL_WIN, k=HAMPEL_K):
    """Mediana/MAD só do passado (janela termina em t). Devolve (série limpa, máscara de picos)."""
    x = s.to_numpy(float)
    pad = np.r_[np.full(win - 1, np.nan), x]
    w = sliding_window_view(pad, win)
    with warnings.catch_warnings():  # janelas só com NaN
        warnings.simplefilter("ignore")
        med = np.nanmedian(w, axis=1)
        mad = np.nanmedian(np.abs(w - med[:, None]), axis=1)
    spike = np.abs(x - med) > k * 1.4826 * mad
    spike &= ~np.isnan(x) & (mad > 0)
    return pd.Series(np.where(spike, med, x), s.index), pd.Series(spike, s.index)


def flag_stuck(df: pd.DataFrame, fit_rows=None, min_len=STUCK_MIN, sys_frac=0.5):
    """Sensor travado: constante por mais que o normal DELE (p99 do run-length) e sem que
    metade dos sensores esteja parada junto (isso é estado do sistema, não sensor morto)."""
    run = pd.DataFrame({c: df[c].groupby((df[c] != df[c].shift()).cumsum()).transform("size")
                        for c in df}, index=df.index).where(df.notna(), 1)
    ref = run if fit_rows is None else run[fit_rows]
    lim = np.maximum(ref.quantile(0.99), min_len)
    const = run.ge(lim, axis=1) & df.notna()
    system = const.mean(axis=1) >= sys_frac
    return const.mul(~system, axis=0).astype(bool)


def fit_limits(med: pd.DataFrame, margin=0.2):
    """Limites físicos estatísticos: p0.1/p99.9 do treino normal, alargados em 20% da faixa."""
    lo, hi = med.quantile(0.001), med.quantile(0.999)
    return lo - margin * (hi - lo), hi + margin * (hi - lo)


def apply_limits(med: pd.DataFrame, limits):
    lo, hi = limits
    return med.lt(lo, axis=1) | med.gt(hi, axis=1)
