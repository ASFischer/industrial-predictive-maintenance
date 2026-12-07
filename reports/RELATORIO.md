# Relatório — alarme até 24h antes da falha (bomba industrial, 52 sensores)

> Todos os números vêm dos notebooks `01`–`05` (reproduzíveis). Tabelas completas: notebook 05. Figuras: `reports/figures/`.

## Resumo executivo
- **Objetivo:** emitir alarme até 24h antes de uma falha, priorizando **recall** (pegar todas as falhas), tolerando até 2 falsos alarmes (FA) por semana por modelo.
- **Dados:** 5 meses, 1 amostra/min, 51 sensores úteis, **7 falhas** (5 no desenvolvimento, 2 no teste, intocadas até o fim).
- **Resultado honesto:** com 5 eventos de treino e eventos de natureza diferente entre si, **não foi possível atingir recall ~100% com ≤ 2 FA/semana**.
  - Dentro do orçamento de FA, o melhor foi o **Isolation Forest (4/5 no OOF; acaso ≈ 24%)**, mas no **teste detectou 0/2**.
  - Para pegar 5/5 no OOF o threshold precisa baixar até ≈ 6 FA/semana (3× o orçamento); nesse ponto um alarme aleatório já acertaria ≈ 58%. No teste esse ponto detectou 2/2 (IF e `lgbm_agg`), com 6,4 FA/semana, o que **não se distingue do acaso**.
- **Recomendação:** não colocar nenhum destes modelos em produção como único mecanismo de alarme. Eles servem como piso de comparação e como diagnóstico do que falta (mais eventos, documentação dos sensores).

## 1. Enquadramento do problema
A pergunta de negócio é "a manutenção consegue agir antes da quebra?", então o problema virou **classificação com horizonte**: "vai haver falha nas próximas 24h?". Descartamos: (a) detectar a falha *em curso* (trivial, os sensores já mostram, não dá tempo de agir); (b) prever o tempo restante (RUL), que exige degradação monotônica e muitos ciclos até a falha, e aqui há 7 eventos. O alvo é `1` em `[início − 24h, início)`. A última hora fica positiva de propósito (é a mais parecida com o precursor), mas a métrica só conta detecção até `início − 1h` (`MIN_LEAD`): um alarme com menos de 1h de antecedência é "detecção tardia" e não conta.

## 2. Leitura das séries (EDA) — roteiro das 13 análises
Notebook `01_eda`. Para cada análise: pergunta → técnica → como ler → decisão.

| # | Análise | Figura-chave | Decisão |
|---|---|---|---|
| 1 | Integridade do índice | (tabela) | 53 arquivos com o mesmo índice, 1 min, sem buracos; grade regular |
| 2 | Missing no tempo | `01_missing` | `PS_15` vazio e `PS_50` morre em 08/07 → descartados; demais ficam |
| 3 | Visão geral | `03_small_multiples` | eventos aparecem em poucos sensores; há um regime rebaixado em PS_19 sem rótulo |
| 4 | Distribuição/quantização | `04_hist` | nenhum valor repetido; ruído grande, valores negativos; sem limites físicos fixos |
| 5 | Regimes | `05_regime` | KMeans k=2 (silhueta 0,47): segundo regime (PS_19–25) em ≈28/04–16/05 e de novo desde 26/06 |
| 6 | Estacionariedade | (tabela) | 31/50 sensores com drift mensal > 0,3σ → baseline **móvel** de 7 dias |
| 7 | Sazonalidade | `07_seasonal` | amplitude diária mediana 0,16σ → sem feature de hora |
| 8 | Autocorrelação | `08_acf` | dois tipos de sensor (ruído branco vs persistente) → resample 10 min, janelas 1h/6h/24h |
| 9 | Correlação | `09_corr` | máx. |ρ| = 0,67 → nenhum sensor redundante |
| 10 | Eventos alinhados (1–5) | `10_epoch_system` | eventos 3 e 5 têm precursor forte (21 e 30 sensores); 1, 2 e 4 quase não têm (2–4 sensores) |
| 11 | Outlier: artefato vs sinal | `11_hampel` | picos curtos são ruído (taxas iguais entre classes); desvio sustentado é sinal |
| 12 | Flatline e recuperação | `12_recovery` | sem flatline neste dado; recuperação ≤ 5,7h → 12h cobre com folga |
| 13 | Tabela por sensor | `reports/sensor_summary.csv` | ponte para o `config.py` |

**Conclusão do EDA que mais pesou depois:** o precursor **não é o mesmo entre eventos**. Só 3 sensores (PS_13, 28, 31) reagem em ≥ 3 dos 5 eventos, e nenhuma das 109 features testadas tem a mesma direção nos 5 eventos (notebook 02).

## 3. Caminho das métricas
- **Acurácia e ROC-AUC enganam:** 93% das linhas são normais e os 7 eventos são só 7 pontos; um modelo que diz sempre "normal" tem 93% de acurácia.
- **Recall medido por evento (k/n), não por linha:** basta um alarme por evento para a manutenção agir. Reportamos sempre `k/5` (OOF) e `k/2` (teste).
- **`MIN_LEAD = 1h` e detecção tardia:** alarme em `(início − 1h, início)` não conta como acerto nem como FA, mas é reportado à parte (mostra o "quase").
- **Falso alarme:** alarme em período normal, com cooldown de 24h entre FAs (um FA não esconde um evento logo depois: a detecção usa o sinal sem cooldown). FA/semana = FAs ÷ semanas de período normal contável (exclui pré-falha, falha e recuperação).
- **Persistência de 2 janelas** (20 min) para disparar; mais que isso atrasa e perde os eventos curtos 6 e 7.
- **Threshold em percentil:** a escala do score muda entre treinos. Cada modelo converte o score em percentil da distribuição do **seu** treino normal (ECDF). O threshold de recall é o **pior evento do OOF − 0,5 ponto** de percentil; o de orçamento é o maior recall com ≤ 2 FA/semana.
- **Piso de comparação (adicionado):** "recall ao acaso" = `1 − exp(−FA/semana × 23h/168h)`, o recall de um alarme aleatório com a mesma taxa de FA. Sem essa coluna, 5/5 parece bom; com ela, é ≈ 58%.
- **Descartadas:** acurácia, ROC-AUC (inflada pela classe majoritária), recall por linha como métrica principal. PR-AUC e F2 pontuais ficam como diagnóstico.

## 4. Outliers: artefato vs sinal
| Tipo | Tratamento |
|---|---|
| Pico de 1–5 amostras | Hampel **causal** (janela 11, 6σ) → mediana; 0,25% das amostras |
| Sensor travado | 3 filtros (regime, multivariado, run-length por sensor); **não dispara** neste dado (nenhum valor repetido) |
| Valor fora dos limites estatísticos | `n_lim` fitado no treino normal de cada fold |
| Mudança de regime | não é outlier; o regime de PS_19–25 não virou feature (só 2 intervalos) |
| Desvio sustentado | **é o sinal**: robust z vs baseline móvel de 7 dias (mascarado: ignora falha e recuperação, exige ≥ 48h válidas) |

Regra: **nunca remover linhas por outlier**. A evidência da EDA (análise 11): a taxa de picos e de |z|>6 é parecida entre normal, pré e falha (≈ 1%); o que separa é o desvio sustentado, e só nos eventos fortes.

## 5. Validação com poucos eventos
- Períodos fixados antes de modelar: **desenvolvimento** 01/04–04/07 (eventos 1–5) e **teste** 05/07–31/08 (eventos 6–7 + ~1 mês normal), avaliado **uma única vez** (célula do teste no notebook 05, depois de gravar `models/decision.json`).
- **LOEO só nos eventos 1–5**, com blocos contíguos e **purge de 48h**. Split aleatório vazaria: janelas vizinhas (10 min) são quase idênticas e uma cairia no treino, a outra na validação.
- Limites e scalers são fitados dentro de cada fold; baseline, janelas e z são causais (teste: mudar o futuro não altera features passadas).
- O nº de árvores/épocas vem do split auxiliar (treino eventos 1–4, validação evento 5). Isso usa o evento 5 duas vezes (escolha de iterações e fold OOF), e o efeito é pequeno (o resultado foi o mínimo, 20 árvores).

## 6. Modelos em ordem de complexidade
OOF (5 eventos, LOEO). PR-AUC por evento vs taxa-base (0,05–0,07):

| Modelo | PR-AUC por evento | Recall @ orçamento (≤2 FA/sem) | Recall @ threshold de recall (FA/sem) | Teste @ recall (FA/sem) |
|---|---|---|---|---|
| 1. Regra z-score | 0,09 / 0,05 / 0,13 / 0,04 / 0,20 | 2/5 (0,72) | 5/5 (6,0) | 1/2 (5,6) |
| 2. Isolation Forest | 0,15 / 0,05 / 0,14 / 0,03 / **0,95** | **4/5** (1,98) | 5/5 (6,3) | **2/2** (6,4) |
| 3. LightGBM | ≈ 0,045 em todos (< taxa-base) | 0/5 | 5/5 (6,8) | 1/2 (6,3) |
| 3b. LightGBM (agregados) | 0,05 / 0,07 / 0,05 / 0,07 / 0,05 | 2/5 (1,53) | 5/5 (7,0) | 2/2 (6,8) |
| 4. LSTM | 0,09 / 0,07 / 0,03 / 0,13 / 0,08 | 3/5 (1,98) | 5/5 (5,0) | 0/2 (0,0) |

No teste, todos no ponto de orçamento: **0/2**.

- **O que cada modelo acrescentou:** a regra z-score (sem treino) já separa os eventos fortes; o IF (sem rótulo) melhora e só ele chega perto no evento 5; o LightGBM **não acrescentou nada** (supervisionado em 4 eventos não generaliza para o quinto); o LSTM aprende um pouco e é **complementar** (pega os eventos 1, 2 e 4, onde os outros ficam no acaso), mas perde os fortes.
- **Expectativa registrada antes de rodar (LSTM abaixo do LightGBM):** o LSTM ficou *acima* do LightGBM em PR-AUC, mas abaixo do IF. A parte da expectativa que se confirmou: com 4 eventos de treino o deep learning não vale o custo. Só o ensemble IF OR LSTM mostrou algo diferente no OOF (5/5 a 3,7 FA/semana, acaso ≈ 40%), e no teste caiu para 0/2 no orçamento.
- **Ensemble OR:** aumenta o recall e custa FA, como esperado (IF OR z: 4/5 a 2,25 FA/sem no orçamento; IF OR LSTM: 5/5 a 3,7 FA/sem). Nenhum atende ≤ 2 FA/sem com 5/5.

## 7. O que deu errado / o que surpreendeu
- **O supervisionado ficou abaixo do acaso** (LightGBM com PR-AUC ≈ 0,045 vs taxa-base ≈ 0,06): sinal claro de memorização de eventos específicos.
- **Eventos 1, 2 e 4 praticamente não têm precursor visível** nos sensores (o sistema fica em |z| ≈ 1–2 até t=0). Nos eventos 3 e 5, o desvio já aparece 40–48h antes e **decai** até a falha (não é uma rampa).
- **5–7 FA/semana, uniformes ao longo das semanas** no ponto de recall: o regime rebaixado de maio não explica os FAs.
- **Teste:** os eventos 6 (42 min) e 7 (76 min) são curtos. O IF os detectou no ponto de recall (lead de 3,8h e 24h), mas a PR-AUC pontual no teste (≈ 0,02) é *menor* que a taxa-base (0,035).
- **Percentil in-sample:** o ECDF do treino normal subestima o score de dados novos → mais FA. Foi o caso do LightGBM, que no OOF só chega a FA ≤ 2/sem em percentil ≈ 100.

## 8. Playbook para outros dados
**Levantar com a operação antes de modelar:** definição de falha (o que é "ANORMAL": quebra ou recuperação?), horizonte útil, lead mínimo, FA tolerado e documentação dos sensores.

**Genérico (reaproveitar):** `labels.py`, `splits.py`, `metrics.py`, `clean.py`, o esqueleto de `features.py` e `pipeline.py`.

**Específico (refazer):** `DROP_SENSORS`, resample, janelas, parâmetros do Hampel/flatline, limites físicos (aqui, estatísticos).

**Centralizado em** `src/pdm/config.py`.

**Sinais de alerta (todos presentes neste projeto):** < 5 eventos; rótulo que mistura falha e recuperação; sensor que só existe em parte do período (PS_50); precursor diferente entre eventos; regime não rotulado.

**Próximos passos que fariam diferença:** mais eventos (coletar histórico), documentação dos sensores para escolher os que importam fisicamente, detecção de anomalia por sensor com limites de engenharia, tratar o regime PS_19–25 explicitamente. Autoencoder LSTM, Transformers e TCN ficaram de fora: com 7 eventos o ganho é improvável.
