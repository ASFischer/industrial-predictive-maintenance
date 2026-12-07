"""Métricas por evento. Tudo recebe séries alinhadas no tempo (score em percentil, cls, inícios)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score

from .config import BIN, COOLDOWN, FA_BUDGET, HORIZON, MIN_LEAD, PERSIST, THRESHOLD_MARGIN
from .labels import NORMAL


def to_percentile(score: pd.Series, ref):
    """Percentil do score na distribuição `ref` (scores do treino normal do próprio modelo)."""
    ref = np.sort(np.asarray(ref, float)[~np.isnan(ref)])
    return pd.Series(np.searchsorted(ref, score.to_numpy(float), side="right") / len(ref) * 100,
                     score.index).where(score.notna())


def alarm_signal(pct, thr, n=PERSIST):
    hit = (pct >= thr).astype(float)
    return hit.rolling(n).sum() >= n


def evaluate(pct, cls, starts, thr):
    return evaluate_alarm(alarm_signal(pct, thr), cls, starts)


def evaluate_alarm(alarm, cls, starts):
    """Detecção por evento, lead, tardias e falsos alarmes (com cooldown de 24h)."""
    det, lead, late = [], [], []
    for s in starts:
        z = alarm[(alarm.index >= s - HORIZON) & (alarm.index <= s - MIN_LEAD)]
        det.append(bool(z.any()))
        lead.append((s - z[z].index[0]) / pd.Timedelta("1h") if z.any() else np.nan)
        t = alarm[(alarm.index > s - MIN_LEAD) & (alarm.index < s)]
        late.append(bool(t.any()) and not det[-1])
    fa, last = 0, None
    for t in alarm.index[alarm & (cls == NORMAL)]:
        if last is None or t - last >= COOLDOWN:
            fa += 1
            last = t
    weeks = (cls == NORMAL).sum() * BIN / pd.Timedelta("7D")
    return dict(k=sum(det), n=len(starts), detected=det, lead_h=lead, late=late, fa=fa,
                fa_week=fa / weeks if weeks else np.nan)


def sustained_max(pct, starts):
    """Maior percentil mantido por PERSIST janelas dentro da zona de detecção de cada evento."""
    s = pct.rolling(PERSIST).min()
    return [s[(s.index >= t - HORIZON) & (s.index <= t - MIN_LEAD)].max() for t in starts]


def recall_threshold(pct, starts, margin=THRESHOLD_MARGIN):
    """Threshold que pega todos os eventos do OOF: pior evento menos uma margem."""
    return min(sustained_max(pct, starts)) - margin


def curve(pct, cls, starts, grid=None):
    grid = np.round(np.r_[np.arange(50, 99, 0.5), np.arange(99, 100.001, 0.05)], 2) if grid is None else grid
    rows = [{"thr": g, **{k: v for k, v in evaluate(pct, cls, starts, g).items()
                          if k in ("k", "n", "fa", "fa_week")}} for g in grid]
    return pd.DataFrame(rows)


def budget_threshold(cv, budget=FA_BUDGET):
    """Melhor recall com FA/semana <= orçamento; empate -> menos FA, depois menor threshold."""
    ok = cv[cv.fa_week <= budget]
    if ok.empty:
        return np.nan
    best = ok[ok.k == ok.k.max()]
    return best.sort_values(["fa_week", "thr"]).iloc[0].thr


def pointwise(pct, y, thr):
    m = pct.notna()
    return dict(pr_auc=average_precision_score(y[m], pct[m]),
                f2=fbeta_score(y[m], pct[m] >= thr, beta=2))
