import numpy as np

from pdm.config import DEV_END, PURGE
from pdm.data import load_frame
from pdm.labels import find_episodes, make_cls
from pdm.splits import loeo_folds


def test_loeo_no_test_rows_and_purge():
    f = load_frame()
    eps = find_episodes(f.abn.astype(bool))
    folds = loeo_folds(f.index, make_cls(f.index, eps), eps)
    assert len(folds) == 5
    for fo in folds:
        assert not f.index[fo["train"]].max() > DEV_END
        blk = f.index[fo["block"]]
        tr = f.index[fo["train"]]
        gap = np.minimum(abs(tr - blk[0]), abs(tr - blk[-1]))
        inside = (tr >= blk[0]) & (tr <= blk[-1])
        assert not inside.any() and gap.min() >= PURGE
    assert sum(fo["block"].sum() for fo in folds) == (f.index <= DEV_END).sum()
