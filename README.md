# Manutenção preditiva — alarme até 24h antes da falha de uma bomba industrial

Projeto de ciência de dados sobre 52 sensores (1 amostra/min, 01/04–31/08/2018) com **7 falhas**. O objetivo é emitir um alarme até 24h antes da falha, priorizando **recall** (pegar todas as falhas) com no máximo ~2 falsos alarmes por semana.

> **Resultado em uma frase:** com 5 eventos para treinar (e eventos de natureza diferente entre si), **não foi possível** atingir recall ~100% com ≤ 2 falsos alarmes/semana. Dentro do orçamento, o melhor modelo (Isolation Forest) detecta **4/5** eventos no OOF e **0/2** no teste.

## Dados
`data/` (Git LFS): `TAG_iALL_PS_00..51.csv` (um por sensor; `PS_15` vazio) e `target_iALL_PS.csv` (`NORMAL`/`ANORMAL`). `ANORMAL` forma 7 episódios contíguos (quebra + recuperação); o início do episódio é tratado como o momento da falha.

| Período | Datas | Eventos | Uso |
|---|---|---|---|
| Desenvolvimento | 01/04 → 04/07 | 1–5 | EDA, validação leave-one-event-out, thresholds |
| Teste | 05/07 → 31/08 | 6–7 + ~1 mês normal | avaliado **uma única vez**, no fim |

## Como rodar
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # LSTM (CPU)
python -m ipykernel install --user --name pdm
python -c "import sys; sys.path.insert(0, 'src'); from pdm import data; data.build()"   # gera data/processed/frame.parquet
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb                 # em ordem, ~10 min
```

## Estrutura
```
src/pdm/    config · data · clean · labels · features · splits · metrics · models · lstm · pipeline
notebooks/  01_eda · 02_labeling_features · 03_baselines · 04_lstm · 05_evaluation
tests/      rótulos, limpeza, features (sem vazamento), splits, métricas
reports/    RELATORIO.md (raciocínio completo + playbook) · figures/ · sensor_summary.csv
```
O que muda de projeto para projeto fica em `src/pdm/config.py`. Os notebooks só contam a história; a lógica está em `src/pdm`.

## Como foi feito
- **Rótulo:** `1` em `[início − 24h, início)`; falha e 12h de recuperação ficam fora do treino. Detecção só conta até `início − 1h`.
- **Limpeza:** Hampel causal para picos curtos; nenhuma linha removida por outlier; sensor `PS_15` (vazio) e `PS_50` (morre em 08/07) descartados.
- **Features** (só passado): robust z contra um baseline móvel de 7 dias (ignora falha/recuperação), médias de 1h/6h/24h, tendência, nº de sensores fora, picos, NaN.
- **Validação:** leave-one-event-out nos eventos 1–5 com purge de 48h; o score vira percentil do treino normal do fold; threshold escolhido no OOF.
- **Modelos:** regra z-score → Isolation Forest → LightGBM (e variante com features agregadas) → LSTM (PyTorch, janela de 24h).

## Resultados
Recall sempre **por evento** (k/n). `FA/sem` = falsos alarmes por semana. "Acaso" = recall esperado de um alarme aleatório com a mesma taxa de FA.

| Modelo | OOF @ orçamento (≤2 FA/sem) | OOF @ recall (5/5), FA/sem | **Teste @ orçamento** | **Teste @ recall** (FA/sem; acaso) |
|---|---|---|---|---|
| Regra z-score | 2/5 | 6,0 | 0/2 | 1/2 (5,6; 54%) |
| **Isolation Forest** | **4/5** (acaso 24%) | 6,3 | **0/2** | 2/2 (6,4; 58%) |
| LightGBM | 0/5 | 6,8 | 0/2 | 1/2 (6,3; 58%) |
| LightGBM (agregados) | 2/5 | 7,0 | 0/2 | 2/2 (6,8; 61%) |
| LSTM | 3/5 | 5,0 | 0/2 | 0/2 (0,0) |

- O teste tem só 2 eventos: o resultado é 0/2, 1/2 ou 2/2.
- Pegar 5/5 no OOF exige ≈ 5–7 FA/semana, nível em que um alarme aleatório já acertaria ≈ 50–60%.
- O LightGBM supervisionado não generaliza entre eventos (PR-AUC abaixo da taxa-base): o precursor muda de evento para evento.

Detalhes, métricas descartadas, o que deu errado e o roteiro para outros dados: [reports/RELATORIO.md](reports/RELATORIO.md).
