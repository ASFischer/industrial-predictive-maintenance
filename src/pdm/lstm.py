"""LSTM (PyTorch): janela de 24h (144 passos x sensores) -> logit de falha em 24h."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler
from torch import nn

from .config import POS_WEIGHT, SEED, WIN

L = WIN["24h"]
torch.set_num_threads(4)


class Net(nn.Module):
    def __init__(self, n_in, h=32):
        super().__init__()
        self.rnn, self.out = nn.LSTM(n_in, h, batch_first=True), nn.Linear(h, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1]).squeeze(-1)


def prepare(med, normal):
    """RobustScaler do treino normal do fold, clip ±10 só na entrada da rede, NaN -> 0."""
    sc = RobustScaler().fit(med[normal])
    return np.nan_to_num(np.clip(sc.transform(med), -10, 10)).astype(np.float32)


def _batch(X, idx):
    return torch.from_numpy(np.stack([X[i - L + 1:i + 1] for i in idx]))


def _predict(net, X, idx):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(_batch(X, idx[i:i + 1024])).numpy() for i in range(0, len(idx), 1024)])


def train(X, y, tr, epochs, val=None, bs=128, frac=0.33, patience=5):
    """Treina `epochs` (cada uma com 1/3 das janelas). Com `val`, devolve também a melhor época."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr = np.flatnonzero(tr)
    tr = tr[tr >= L - 1]
    vi = None if val is None else np.flatnonzero(val)[np.flatnonzero(val) >= L - 1]
    net = Net(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT))
    yt = torch.from_numpy(y.to_numpy(np.float32))
    best, best_ep, hist = -1, 0, []
    for ep in range(1, epochs + 1):
        net.train()
        for b in np.array_split(rng.permutation(tr)[: int(len(tr) * frac)], max(int(len(tr) * frac) // bs, 1)):
            opt.zero_grad()
            loss_fn(net(_batch(X, b)), yt[b]).backward()
            opt.step()
        if vi is not None:
            ap = average_precision_score(y.to_numpy()[vi], _predict(net, X, vi))
            hist.append(ap)
            if ap > best:
                best, best_ep = ap, ep
            elif ep - best_ep >= patience:
                break
    return net, best_ep, hist


def score_all(net, X, index):
    idx = np.arange(L - 1, len(X))
    s = pd.Series(np.nan, index)
    s.iloc[idx] = _predict(net, X, idx)
    return s
