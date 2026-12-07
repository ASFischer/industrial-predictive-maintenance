"""Cola tudo: carrega dados/rótulos/features e roda OOF (LOEO) e modelo final para cada modelo."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import lstm as L
from . import models as M
from .config import DEV_END
from .data import load_frame
from .features import aggregate, baseline_z, build_features, fold_features
from .labels import find_episodes, make_cls, make_target
from .metrics import to_percentile
from .splits import dev_mask, loeo_folds

NAMES = ["zrule", "iforest", "lgbm", "lgbm_agg", "lstm"]


def load_all():
    f = load_frame()
    eps = find_episodes(f.abn.astype(bool))
    cls = make_cls(f.index, eps)
    z, sd = baseline_z(f, cls)
    F = build_features(f, z, sd)
    c = SimpleNamespace(f=f, eps=eps, cls=cls, y=make_target(cls), z=z, sd=sd, F=F, dev=dev_mask(f.index))
    c.folds = loeo_folds(f.index, cls, eps)
    c.starts_dev = [e[0] for e in eps if e[0] <= DEV_END]
    c.starts_test = [e[0] for e in eps if e[0] > DEV_END]
    c.med = f[[f"med_{s}" for s in z.columns]].set_axis(z.columns, axis=1)
    c.usable = np.isin(cls, [0, 1, 2])
    c.A = aggregate(F)
    return c


def fit_score(name, c, train, param=None):
    """Treina em `train` (máscara) e devolve o score bruto em TODAS as linhas."""
    normal = train & (c.y.to_numpy() == 0)
    if name == "zrule":
        return M.zrule(c.F)
    if name == "iforest":
        return M.iforest(c.F, c.y, train)
    if name == "lgbm":
        return M.lgbm(fold_features(c.F, c.f, normal), c.y, train, param)[0]
    if name == "lgbm_agg":
        return M.lgbm(c.A, c.y, train, param)[0]
    X = L.prepare(c.med, normal)
    return L.score_all(L.train(X, c.y, train, param)[0], X, c.f.index)


def oof(name, c, param=None):
    """Percentil OOF no desenvolvimento: cada fold é pontuado só no bloco retido, em relação ao
    treino normal DO PRÓPRIO fold."""
    out = pd.Series(np.nan, c.f.index)
    for fo in c.folds:
        s = fit_score(name, c, fo["train"], param)
        ref = s[fo["train"] & (c.y.to_numpy() == 0)]
        out[fo["block"]] = to_percentile(s, ref)[fo["block"]]
    return out


def final(name, c, param=None):
    """Modelo final: treina em todo o desenvolvimento; percentil vs. o próprio treino normal."""
    train = c.dev & c.usable
    s = fit_score(name, c, train, param)
    return to_percentile(s, s[train & (c.y.to_numpy() == 0)])


def tune(name, c):
    """Nº de árvores/épocas no split auxiliar (treino: eventos 1-4, validação: evento 5)."""
    fo = c.folds[-1]
    val = fo["block"] & c.usable
    if name == "lgbm":
        F = fold_features(c.F, c.f, fo["train"] & (c.y.to_numpy() == 0))
        return M.tune_lgbm(F, c.y, fo["train"], val)
    if name == "lgbm_agg":
        return M.tune_lgbm(c.A, c.y, fo["train"], val)
    X = L.prepare(c.med, fo["train"] & (c.y.to_numpy() == 0))
    _, best, hist = L.train(X, c.y, fo["train"], 100, val=val)
    return best, hist
