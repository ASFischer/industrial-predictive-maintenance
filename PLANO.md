# Plano — Modelo preditivo de falhas (bomba industrial, 52 sensores)

## Context
O repo foi "reiniciado" (commit 6b7ff81): só restam `data/` (via Git LFS) e `.gitattributes`. Objetivo: estruturar um projeto de ciência de dados que **emita alarme até 24h antes de uma falha**, para a manutenção agir antes da quebra total. A comparação deve incluir deep learning (LSTM).

O que os dados mostram (verificado):
- 52 arquivos `data/TAG_iALL_PS_XX.csv` (`timestamp,valor`), 1 amostra/min, 2018-04-01 → 2018-08-31, 220.320 linhas cada. `PS_15` está vazio.
- `data/target_iALL_PS.csv`: `NORMAL` 205.836 / `ANORMAL` 14.484. **Há só 7 episódios de falha**:
  04-12 21:55 (945 min) · 04-18 00:30 (3111) · 05-19 03:18 (1313) · 05-25 00:30 (606) · 06-28 22:00 (8391) · 07-08 00:11 (42) · 07-25 14:00 (76)
- Já instalado: pandas 3.1, numpy, lightgbm, matplotlib. Falta: scikit-learn, torch (CPU), pyarrow, jupyter, pytest.

Decisões do usuário: horizonte **24h**; LSTM em **PyTorch**; markdown em **PT-BR**, código em **EN**; **sem análise de ROI/custos** (fica só com KPIs operacionais).

## Estrutura (mínima)
```
data/                      # brutos, ficam como estão (o padrão LFS data/*.csv continua valendo)
data/processed/            # parquet gerado (gitignored)
notebooks/
  01_eda.ipynb
  02_labeling_features.ipynb
  03_baselines_lightgbm.ipynb
  04_lstm.ipynb
  05_evaluation.ipynb
src/pdm/
  data.py        # load_raw(): junta os 53 CSVs → 1 DataFrame wide, resample 10 min, salva parquet
  labels.py      # find_episodes(), make_target(horizon=24h): pré-falha=1; linhas ANORMAL + 12h de recuperação = excluídas
  features.py    # rolling mean/std/min/max/slope (1h, 6h, 24h) + diff vs média móvel 7d
  splits.py      # split temporal + leave-one-event-out com purge
  metrics.py     # PR-AUC, métricas por evento, política de alarme
  lstm.py        # dataset de janelas + modelo LSTM + loop de treino
tests/test_labels.py, tests/test_metrics.py
models/, reports/figures/  # gitignored / saídas
requirements.txt, .gitignore, README.md
```
Os notebooks importam de `src/pdm` (sem lógica duplicada). Os notebooks contam a história e o código fica em `src`.

## Abordagem técnica (visão sênior)

**1. EDA (01):** missing por sensor (descartar PS_15 e os com >30% de NaN, a confirmar), sensores constantes/redundantes (correlação), comportamento dos sensores nas 24–48h antes de cada episódio (sobreposição dos 7 episódios), drift e sazonalidade diária, distribuição NORMAL vs pré-falha. Conclusão esperada: quais sensores mudam antes da falha.

**2. Rótulo e features (02):**
- Resample para 10 min (média): reduz ruído e tamanho (~22k linhas) e é resolução suficiente para um horizonte de 24h.
- Imputação: ffill com limite curto e sem bfill (vazaria o futuro).
- Alvo: `1` em `[início_episódio − 24h, início_episódio)`; linhas durante a falha e na recuperação **removidas** do treino (prever a falha que já está acontecendo é trivial e engana as métricas).
- Features só com janelas para trás (sem vazamento): rolling stats e tendência (slope).

**3. Validação: o ponto crítico com 7 eventos**
- Split temporal principal: **treino** abr→meados de jun (eventos 1–4), **validação** evento 5 (jun/28) para threshold e early stopping, **teste** 05/jul→31/ago (eventos 6–7 + ~1 mês normal para medir falso alarme).
- Robustez: leave-one-event-out com purge de 48h (LightGBM), deixando explícita a variância entre eventos.
- Scaler e seleção de features fitados só no treino.

**4. Modelos (03 e 04), do mais simples ao mais complexo:**
| # | Modelo | Por quê |
|---|---|---|
| 1 | Regra z-score por sensor vs baseline móvel | O que um SCADA faria; piso de comparação |
| 2 | Isolation Forest (só dados normais) | Não supervisionado; não depende dos 7 eventos |
| 3 | LightGBM nas features rolling, `scale_pos_weight` | Forte em dados tabulares, interpretável (SHAP/importância) |
| 4 | **LSTM (PyTorch)**: janelas de 24h (144 passos × sensores) → P(falha em 24h) | Aprende a dinâmica temporal direto da série; pos_weight na loss, early stopping na validação |

Fica de fora: autoencoder LSTM, Transformers e TCN. Com 7 eventos o ganho é improvável. Fica citado como próximo passo.

**5. Avaliação (05), métricas de negócio e não só de ML:**
- Pontual: **PR-AUC** (ROC engana com desbalanceamento).
- **Por evento** (o que importa para a operação):
  - eventos detectados / total, ou seja, se houve alarme dentro das 24h antes;
  - **lead time** mediano em horas (quanto tempo de aviso);
  - **falsos alarmes por semana** em período normal.
- Política de alarme: suavização + persistência (N janelas seguidas acima do threshold) + cooldown de 24h. O threshold é escolhido na validação para maximizar a detecção com falsos alarmes ≤ 1/semana.
- Tabela comparativa dos 4 modelos, timeline do score de risco com eventos marcados, importância de sensores (LightGBM), e uma recomendação final de qual modelo levar para produção e por quê.

## Arquivos críticos a criar
`src/pdm/{data,labels,features,splits,metrics,lstm}.py`, `notebooks/01..05`, `tests/test_labels.py`, `tests/test_metrics.py`, `requirements.txt` (pandas, numpy, pyarrow, scikit-learn, lightgbm, torch-cpu, matplotlib, jupyter, pytest), `.gitignore`, `README.md` (PT-BR: problema, dados, como rodar, resultados).

## Verificação
1. `pip install -r requirements.txt`
2. `pytest tests/`: o rótulo marca exatamente 24h antes de cada um dos 7 episódios; nenhuma feature usa dado futuro; as métricas por evento batem em casos sintéticos.
3. `jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb` em ordem, sem erros. O 05 gera a tabela comparativa e as figuras em `reports/figures/`.
4. Sanity: o LightGBM no teste deve superar a regra z-score em PR-AUC; se não superar, investigar antes de concluir.

## Riscos
- Com 7 eventos (só 2 no teste), toda métrica tem alta variância. O LOEO existe para expor isso, e o README vai dizer claramente.
- `ANORMAL` junta quebra e recuperação, então o início do episódio é tratado como o momento da falha.
