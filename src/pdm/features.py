"""Features só com passado. Baseline móvel e janelas não dependem do fold;
só os limites físicos são fitados dentro do fold (fold_features)."""
import numpy as np
import pandas as pd

from .clean import apply_limits, fit_limits
from .config import BASELINE_BINS, BASELINE_MIN_VALID, DROP_SENSORS, OUT_Z, WIN
from .labels import ABN, REC


def sensors(frame):
    return [c[4:] for c in frame if c.startswith("med_") and c[4:] not in DROP_SENSORS]


def baseline_z(frame, cls):
    """robust z de cada sensor contra mediana/IQR dos 7 dias ANTERIORES (shift 1), ignorando
    falha e recuperação; NaN se houver < 48h válidas. Devolve (z, escala)."""
    ss = sensors(frame)
    med = frame[[f"med_{s}" for s in ss]].set_axis(ss, axis=1)
    r = med.mask(cls.isin([ABN, REC]), axis=0).rolling(BASELINE_BINS, min_periods=BASELINE_MIN_VALID)
    mu = r.median().shift(1)
    sd = ((r.quantile(0.75) - r.quantile(0.25)) / 1.349).shift(1).clip(lower=1e-6)
    return (med - mu) / sd, sd


def _roll(df, w, fn="mean"):
    r = df.rolling(w, min_periods=max(w // 2, 1))
    return getattr(r, fn)()


def build_features(frame, z, sd):
    ss = list(z.columns)
    rng = (frame[[f"max_{s}" for s in ss]].to_numpy() - frame[[f"min_{s}" for s in ss]].to_numpy()) / sd
    parts = {"z": z, "rng6h": _roll(pd.DataFrame(rng, z.index, ss), WIN["6h"]),
             "zstd6h": _roll(z, WIN["6h"], "std")}
    for k, w in WIN.items():
        parts[f"z{k}"] = _roll(z, w)
    parts["ztrend"] = parts["z1h"] - parts["z24h"]
    F = pd.concat({k: v for k, v in parts.items()}, axis=1)
    F.columns = [f"{a}_{b}" for a, b in F.columns]
    n_out = (z.abs() > OUT_Z).sum(axis=1).where(z.notna().any(axis=1))
    sysf = {"n_out": n_out, "spikes": frame["spikes"], "nanfrac": frame["nanfrac"], "stuck": frame["stuck"]}
    for k, w in WIN.items():
        sysf[f"n_out_{k}"] = _roll(n_out, w)
        sysf[f"spikes_{k}"] = frame["spikes"].rolling(w, min_periods=1).sum()
    sysf["nanfrac_6h"] = _roll(frame["nanfrac"], WIN["6h"])
    return pd.concat([F, pd.DataFrame(sysf)], axis=1)


def fold_features(F, frame, train_normal):
    """Acrescenta a contagem de valores fora dos limites (fitados no treino normal do fold)."""
    ss = [c[2:] for c in F if c.startswith("z_")]
    med = frame[[f"med_{s}" for s in ss]].set_axis(ss, axis=1)
    n_lim = apply_limits(med, fit_limits(med[train_normal])).sum(axis=1)
    return F.assign(n_lim=n_lim, n_lim_6h=_roll(n_lim, WIN["6h"]))


def aggregate(F):
    """Resumo por janela entre sensores (média, máx, q90, top5 de |z| etc.): não depende de QUAL sensor
    reagiu, só de quantos/quanto. Candidato a generalizar melhor entre eventos."""
    A = {}
    for k in ["z", "z1h", "z6h", "z24h", "zstd6h", "rng6h", "ztrend"]:
        a = F.filter(regex=rf"^{k}_\d")
        a = a if k in ("zstd6h", "rng6h") else a.abs()
        A[f"{k}_mean"], A[f"{k}_max"], A[f"{k}_q90"] = a.mean(axis=1), a.max(axis=1), a.quantile(0.9, axis=1)
        A[f"{k}_top5"] = np.sort(np.nan_to_num(a.to_numpy()), axis=1)[:, -5:].mean(axis=1)
    keep = [c for c in F if c in ("n_out", "spikes", "nanfrac", "stuck") or c.startswith(("n_out_", "spikes_", "nanfrac_"))]
    return pd.concat([pd.DataFrame(A, F.index), F[keep]], axis=1)
