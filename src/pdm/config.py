"""Tudo que muda de um projeto para outro fica aqui."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA, PROC = ROOT / "data", ROOT / "data" / "processed"
MODELS, FIGS = ROOT / "models", ROOT / "reports" / "figures"

RESAMPLE = "10min"
BIN = pd.Timedelta(RESAMPLE)
HORIZON = pd.Timedelta("24h")      # antecedência máxima do alarme
MIN_LEAD = pd.Timedelta("1h")      # alarme com menos que isso é "detecção tardia"
RECOVERY = pd.Timedelta("12h")     # linhas pós-falha excluídas
PURGE = pd.Timedelta("48h")        # distância mínima treino <-> bloco retido (LOEO)
COOLDOWN = pd.Timedelta("24h")     # só para contar falsos alarmes
PERSIST = 2                        # janelas seguidas acima do threshold para disparar
FA_BUDGET = 2.0                    # falsos alarmes/semana tolerados
THRESHOLD_MARGIN = 0.5             # pontos de percentil abaixo do pior evento do OOF
DEV_END = pd.Timestamp("2018-07-04 23:59:59")   # depois disso é teste (intocado)

# janelas em nº de passos de 10 min
WIN = {"1h": 6, "6h": 36, "24h": 144}
BASELINE_BINS = 7 * 144            # baseline móvel de 7 dias
BASELINE_MIN_VALID = 2 * 144       # >= 48h de dados válidos na janela
OUT_Z = 3.0                        # |z| acima disso = sensor "fora"

HAMPEL_WIN, HAMPEL_K = 11, 6.0     # EDA 11: ruído é grande, 3σ apagaria sinal
STUCK_MIN = 30                     # min de valores iguais para suspeitar de travamento
DROP_SENSORS = ["15", "50"]        # 15: vazio; 50: morre em 08/07 (EDA 02)

POS_WEIGHT = 5.0                   # favorece recall
SEED = 0
