"""Modelos tabulares. Todos: fn(F, y, train, score=None) -> score em todas as linhas (NaN onde não calculado)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .config import POS_WEIGHT, SEED

LGB = dict(learning_rate=0.05, num_leaves=8, min_child_samples=100, colsample_bytree=0.3,
           subsample=0.7, subsample_freq=1, scale_pos_weight=POS_WEIGHT, random_state=SEED, verbose=-1)


def zrule(F, y=None, train=None, score=None):
    """Regra de SCADA: média dos 5 maiores |z| de 1h entre os sensores."""
    a = np.sort(np.nan_to_num(F.filter(like="z1h_").abs().to_numpy(), nan=0.0), axis=1)[:, -5:]
    return pd.Series(a.mean(axis=1), F.index)


def iforest(F, y, train, score=None):
    X = F.filter(regex=r"^z(1h|6h|24h)_")
    normal = train & (y.to_numpy() == 0)
    sc = RobustScaler().fit(X[normal])
    X = np.nan_to_num(np.clip(sc.transform(X), -10, 10))
    m = IsolationForest(n_estimators=200, max_samples=512, random_state=SEED, n_jobs=-1).fit(X[normal])
    return pd.Series(-m.score_samples(X), F.index)


def tune_lgbm(F, y, train, val, max_iter=600):
    """Nº de árvores pelo PR-AUC no bloco de validação (só no split auxiliar)."""
    m = lgb.LGBMClassifier(n_estimators=max_iter, **LGB)
    m.fit(F[train], y[train], eval_set=[(F[val], y[val])], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return max(m.best_iteration_, 20)


def lgbm(F, y, train, n_iter=100):
    m = lgb.LGBMClassifier(n_estimators=n_iter, **LGB).fit(F[train], y[train])
    return pd.Series(m.predict(F, raw_score=True), F.index), m
