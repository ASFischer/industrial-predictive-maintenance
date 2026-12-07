"""Do CSV bruto ao parquet de 10 min. Nada aqui depende de rótulo ou de split."""
import pandas as pd

from .clean import flag_stuck, hampel_causal
from .config import DATA, DEV_END, PROC, RESAMPLE


def load_wide():
    cols = {}
    for f in sorted(DATA.glob("TAG_iALL_PS_*.csv")):
        cols[f.stem[-2:]] = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.DataFrame(cols).asfreq("1min")  # grade regular de 1 min (EDA 01)


def load_target():
    t = pd.read_csv(DATA / "target_iALL_PS.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return (t == "ANORMAL").asfreq("1min", fill_value=False)


def build():
    raw, abn = load_wide(), load_target()
    clean = raw.copy()
    spikes = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    for c in raw:
        clean[c], spikes[c] = hampel_causal(raw[c])
    stuck = flag_stuck(clean, fit_rows=clean.index <= DEV_END)
    clean = clean.mask(stuck)
    r = clean.resample(RESAMPLE)
    out = pd.concat({"med": r.median(), "min": r.min(), "max": r.max()}, axis=1)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["spikes"] = spikes.resample(RESAMPLE).sum().sum(axis=1)
    out["nanfrac"] = raw.isna().resample(RESAMPLE).mean().mean(axis=1)
    out["stuck"] = stuck.resample(RESAMPLE).mean().mean(axis=1)
    out["abn"] = abn.resample(RESAMPLE).max()
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROC / "frame.parquet")
    return out


def load_frame():
    return pd.read_parquet(PROC / "frame.parquet")
