# Plano — Modelo preditivo de falhas (bomba industrial, 52 sensores)

## Context
O repo foi "reiniciado" (commit 6b7ff81): só restam `data/` (via Git LFS) e `.gitattributes`. Objetivo: estruturar um projeto de ciência de dados que **emita alarme até 24h antes de uma falha**, para a manutenção agir antes da quebra total. A comparação deve incluir deep learning (LSTM).

O que os dados mostram (verificado):
- 52 arquivos `data/TAG_iALL_PS_XX.csv` (`timestamp,valor`), 1 amostra/min, 2018-04-01 → 2018-08-31, 220.320 linhas cada. `PS_15` está vazio.
- `data/target_iALL_PS.csv`: `NORMAL` 205.836 / `ANORMAL` 14.484. **Há só 7 episódios de falha**:
  04-12 21:55 (945 min) · 04-18 00:30 (3111) · 05-19 03:18 (1313) · 05-25 00:30 (606) · 06-28 22:00 (8391, termina ~07-04 17:51) · 07-08 00:11 (42) · 07-25 14:00 (76)
- Ambiente: o Python 3.12 global **não tem pandas**. O projeto roda num **venv**:
  `py -3.12 -m venv .venv` → `.venv\Scripts\activate` → `pip install -r requirements.txt` → `python -m ipykernel install --user --name pdm` (kernel dos notebooks).

Decisões do usuário:
- horizonte **24h**;
- LSTM em **PyTorch**;
- markdown em **PT-BR**, código em **EN**;
- **sem análise de ROI/custos** (fica só com KPIs operacionais);
- **prioridade é o recall**: detectar ~100% das falhas, com os 7 eventos considerados falhas reais (inclusive os curtos de 08/07 e 25/07);
- falsos alarmes tolerados: **≤ 2/semana, para cada modelo isolado** (e também reportado para o ensemble OR);
- antecedência mínima útil (`min_lead`): **1h**;
- sem documentação dos sensores, então os limites físicos saem dos dados;
- o foco é o que os dados mostram; hipóteses sobre o que aconteceu na planta (ex.: troca de peça no evento 5) ficam fora.

## Períodos (fixos, definidos antes de qualquer modelagem)
| Período | Datas | Eventos | Uso |
|---|---|---|---|
| **Desenvolvimento** | 01/04 → 04/07 | 1–5 | EDA de precursores, LOEO, threshold, hiperparâmetros |
| **Teste** | 05/07 → 31/08 | 6–7 + ~1 mês normal | **uma única avaliação, no final**. Nada é escolhido olhando para ele |

Dentro do desenvolvimento, um split temporal auxiliar (treino: eventos 1–4 / validação: evento 5) só serve para fixar o nº de iterações/épocas (early stopping).

## Estrutura (mínima)
```
.venv/                     # ambiente virtual (gitignored)
data/                      # brutos, ficam como estão (o padrão LFS data/*.csv continua valendo)
data/processed/            # parquet gerado (gitignored)
notebooks/
  01_eda.ipynb
  02_labeling_features.ipynb
  03_baselines_lightgbm.ipynb
  04_lstm.ipynb
  05_evaluation.ipynb
src/pdm/
  config.py      # HORIZON, MIN_LEAD, FA_BUDGET, RESAMPLE, WINDOWS, DEV_END, BASELINE_MIN_VALID, THRESHOLD_MARGIN: tudo que muda de projeto para projeto
  data.py        # só o que NÃO depende de rótulo: junta os 53 CSVs → wide, Hampel causal, marca flatline, resample 10 min, salva parquet
  clean.py       # hampel_causal(), flag_stuck() (3 filtros), fit_limits()/apply_limits()
  labels.py      # find_episodes(), make_target(horizon=24h): pré-falha=1; ANORMAL + 12h de recuperação = excluídas
  features.py    # pipeline fitado POR FOLD: limites, rolling stats, baseline móvel mascarado, features de outlier, scaler
  splits.py      # períodos dev/teste, split temporal auxiliar, LOEO (eventos 1–5) com purge
  metrics.py     # recall por evento, detecção tardia, lead time, FA/semana, PR-AUC, F2, política de alarme, threshold OOF em percentil
  lstm.py        # dataset de janelas + modelo LSTM + loop de treino
tests/test_labels.py, tests/test_metrics.py, tests/test_clean.py, tests/test_features.py, tests/test_splits.py
models/, reports/figures/  # gitignored / saídas
reports/RELATORIO.md       # relatório final de raciocínio + roteiro para outros dados
requirements.txt, .gitignore, README.md
```
Os notebooks importam de `src/pdm` (sem lógica duplicada). Os notebooks contam a história e o código fica em `src`.

**Ordem do pipeline (por que importa):** `data.py` não sabe nada de rótulo nem de split, então só faz transformações que valem igual em qualquer fold. Tudo que é "fitado" (limites estatísticos, scaler, seleção de features) depende de quais linhas são treino normal, então mora em `features.py` e é refeito **dentro de cada fold**.

## Abordagem técnica (visão sênior)

### 1. EDA (01): entender as séries antes de modelar
O EDA é a parte mais importante do projeto e é escrito como material de estudo: **cada análise tem uma célula markdown com 4 partes** — *Pergunta* (o que queremos saber), *Como* (técnica e por que ela), *Como ler o gráfico* (o que é normal, o que é suspeito) e *Decisão* (o que muda no pipeline por causa disso). A ideia é que o mesmo roteiro sirva para outro conjunto de sensores.

**Regra anti-vazamento do EDA:** tudo que olha para comportamento pré-falha (análises 10–12) usa **só os eventos 1–5**. No período de teste o EDA só confere qualidade do dado (gaps, missing, faixa), sem olhar o que acontece antes dos eventos 6 e 7.

Roteiro, na ordem em que deve ser feito:

1. **Integridade do índice temporal.** Pergunta: a série é realmente 1 amostra/min, sem buracos nem duplicatas? Como: `diff()` do timestamp, contagem de intervalos ≠ 1 min, duplicatas. Por que primeiro: toda janela rolling assume passo constante; um buraco de 2h faz uma "janela de 1h" virar outra coisa. Decisão: reindexar para grade regular de 1 min.
2. **Missing ao longo do tempo, não só em %.** Pergunta: quando falta dado, e falta em vários sensores ao mesmo tempo? Como: heatmap sensor × dia da fração de NaN. Como ler: faixas verticais = parada do sistema de aquisição (todos juntos); faixas horizontais = sensor ruim; NaN concentrado perto dos eventos = o próprio missing pode ser precursor. Decisão: descartar PS_15 e sensores com > 30% de NaN no período de dev; criar feature de fração de NaN.
3. **Visão geral de cada sensor.** Pergunta: qual o "jeito" de cada série? Como: small multiples (um painel por sensor) da série inteira com os episódios ANORMAL sombreados. Como ler: nível, tendência, degraus (mudança de regime), ruído, picos, trechos retos. Decisão: primeira lista de sensores suspeitos de ruído, travamento ou redundância.
4. **Distribuição e quantização.** Pergunta: o sensor é contínuo ou anda em degraus? Como: histograma por sensor, nº de valores únicos, menor passo entre valores distintos. Por que: um sensor quantizado fica constante por longos trechos de forma legítima, e isso não é flatline. Decisão: alimenta o filtro 3 do flatline (run-length típico por sensor).
5. **Regimes de operação (parada/partida/carga).** Pergunta: a bomba tem estados distintos? Como: olhar sensores-chave juntos, histograma bimodal, regra simples (ex.: maioria dos sensores abaixo de um nível) ou KMeans com 2–3 clusters nos dados normalizados. Como ler: blocos em que todos os sensores mudam juntos. Decisão: feature `regime` (se fizer sentido) e filtro 1 do flatline.
6. **Tendência e estacionariedade.** Pergunta: a média e a variância de cada sensor mudam ao longo dos meses? Como: média e desvio móveis de 7d sobre a série; boxplot por mês. Conceito: uma série é estacionária quando suas estatísticas não dependem do tempo; se há drift, um limite fixo calculado em abril fica errado em agosto. Decisão: justifica o baseline **móvel** de 7d para o robust z.
7. **Sazonalidade (dia/semana).** Pergunta: o sensor tem ciclo diário ou semanal (turnos, temperatura ambiente)? Como: perfil médio por hora do dia e por dia da semana; decomposição STL (tendência + sazonal + resíduo) em 3–4 sensores representativos. Como ler: se o componente sazonal é grande, um desvio às 14h pode ser só "o normal das 14h". Decisão: se houver ciclo forte, incluir hora do dia como feature ou comparar com o mesmo horário.
8. **Memória da série (autocorrelação).** Pergunta: por quanto tempo o valor de agora ainda "lembra" o passado? Como: ACF/PACF em 1 min e em 10 min. Como ler: decaimento lento = série com muita inércia; picos periódicos = sazonalidade. Decisão: justifica o resample para 10 min (pouca perda de informação se a ACF em 10 min ainda é alta) e as janelas de 1h/6h/24h.
9. **Relação entre sensores.** Pergunta: quais sensores medem praticamente a mesma coisa? Como: matriz de correlação (Spearman, robusta) com clustering hierárquico; repetir só no NORMAL. Decisão: sensores redundantes (|ρ| > 0,95) podem ser descartados ou agrupados; a contagem de "sensores fora ao mesmo tempo" precisa considerar que sensores correlacionados saem juntos.
10. **Análise alinhada nos eventos (superposed epoch), eventos 1–5.** Pergunta: o que acontece com cada sensor nas horas antes da falha? Como: para cada evento, recortar −48h → +12h com t=0 no início, normalizar pelo robust z vs os 7 dias anteriores ao recorte, e sobrepor os 5 eventos (linhas finas) com a mediana (linha grossa). Como ler: um sensor útil se afasta de 0 **antes** de t=0 e de forma parecida entre eventos; se só muda em t ≥ 0, ele descreve a falha, não a prevê. Decisão: lista de sensores candidatos a precursor e quanto tempo antes eles reagem (valida o horizonte de 24h).
11. **Outliers: artefato vs sinal (eventos 1–5).** Pergunta: picos e valores extremos são ruído ou aviso? Como: taxa de |robust z| > 6 por sensor em NORMAL vs pré-24h vs ANORMAL; exemplo antes/depois do Hampel causal num trecho com pico. Como ler: outlier concentrado no pré-24h = precursor (não pode ser apagado); espalhado no NORMAL = ruído. Decisão: confirma a tabela da seção 2b.
12. **Flatline e recuperação.** Pergunta: trechos constantes são sensor travado ou bomba parada? Quanto tempo depois de um ANORMAL os sensores voltam ao normal? Como: distribuição de run-length de valores iguais por sensor, cruzada com o regime; robust z nas horas após o fim de cada ANORMAL. Decisão: parâmetros dos 3 filtros de flatline e confirmação (ou ajuste) das 12h de recuperação excluídas.
13. **Tabela-resumo por sensor.** Uma linha por sensor: mantém/descarta, % missing, quantizado?, sazonal?, redundante com quem?, precursor? (e com quanto tempo), ruidoso?. É a ponte entre o EDA e o `config.py`.

Conclusão esperada: quais sensores mudam antes da falha, com quanta antecedência, e quais outliers são ruído.

### 2. Rótulo e features (02)
- Resample para 10 min: reduz o tamanho (~22k linhas) e é resolução suficiente para um horizonte de 24h. Usar a **mediana**, que é robusta, e guardar também `min` e `max` da janela, porque picos curtos antes da falha somem na média.
- Imputação: ffill com limite curto e sem bfill (vazaria o futuro).
- Alvo: `1` em `[início_episódio − 24h, início_episódio)`. **A última hora fica positiva de propósito**, embora a métrica só conte detecção até `início − 1h`: o comportamento dessa hora é o mais parecido com o precursor e tirá-la reduziria ainda mais os já poucos positivos. Linhas durante a falha e na recuperação (12h) são **removidas** do treino, porque prever a falha que já está acontecendo é trivial e engana as métricas.
- Features só com janelas para trás (sem vazamento): rolling stats e tendência (slope).

### 2b. Outliers: separar artefato de sinal

Nesta série, outlier e sinal de falha se confundem, e limpar de forma ingênua apaga o precursor e derruba o recall. Por isso a regra é: **nunca remover linhas por critério de outlier**.

| Tipo | Onde | Como detectar | Tratamento |
|---|---|---|---|
| Pico isolado de 1–2 amostras (ruído elétrico) | `data.py` (1 min, antes do resample) | filtro Hampel **causal** (mediana e MAD só do passado, k=5) | substitui pela mediana; a contagem de picos por janela vira feature |
| Sensor travado (flatline) | `data.py` | 3 filtros, em ordem (abaixo) | → NaN + feature `stuck_frac` (sensor que morre pode ser precursor) |
| Valor fisicamente impossível | `features.py`, por fold | fora dos limites estatísticos (p0.1/p99.9 do treino normal do fold, margem de 20% da faixa) | → NaN + flag |
| Mudança de regime (parada/partida, carga) | — | todos os sensores mudam juntos | não é outlier: mantém; a EDA decide se vira feature `regime` |
| Desvio sustentado (degradação) | `features.py` | robust z vs baseline móvel de 7d | **é o sinal: não mexe**, vira feature |

**Flatline: 3 filtros, em ordem.** Um trecho constante só vira NaN se passar pelos três:
1. **Regime:** se a bomba está parada (regime da EDA), valores constantes são legítimos → não é flatline.
2. **Multivariado:** se muitos sensores (ex.: ≥ 50%) estão constantes ao mesmo tempo, é estado do sistema (parada, aquisição congelada) e não um sensor morto → não é flatline do sensor (vira flag de sistema).
3. **Por sensor:** o trecho constante precisa ser mais longo que o normal **daquele sensor** (p99 do run-length de valores iguais no período de treino, mínimo de 30 min). Isso protege os sensores quantizados.

Os parâmetros dos filtros usam só datas do período de desenvolvimento e nenhum rótulo, então podem morar no `data.py`.

**Dois baselines, cada um com seu papel:**
| Baseline | Como é calculado | Vale para |
|---|---|---|
| **Estático** (por fold) | fitado uma vez no treino NORMAL do fold, congelado | limites de valor impossível; `RobustScaler` do LSTM e do Isolation Forest |
| **Móvel 7d mascarado** | mediana e MAD dos 7 dias anteriores (estritamente passado), **ignorando linhas ANORMAL e as 12h de recuperação**; exige ≥ 48h de dados válidos na janela, senão NaN | `robust_z`, contagens de |z| > 3, nº de sensores fora, regra z-score (modelo 1) |

Mascarar o ANORMAL do passado é legítimo: em produção a manutenção sabe quando a bomba estava quebrada. O mínimo de 48h importa logo depois do evento 5 (~5,8 dias): a janela de 7d no começo do teste fica quase toda mascarada, e sem esse mínimo o baseline sairia de poucas horas de dado.

- Features derivadas de outlier, que são as candidatas mais fortes a precursor:
  - `robust_z` por sensor vs baseline móvel;
  - contagem de |z| > 3 nas últimas 1h/6h/24h;
  - **nº de sensores simultaneamente fora** (sinal multivariado);
  - fração de NaN na janela (missing indicator).
- Escala por modelo:
  - LightGBM: sem scaler e sem clip. Árvores são invariantes a transformações monotônicas, e clipar só perde informação.
  - LSTM e Isolation Forest: `RobustScaler` (baseline estático do fold) e depois clip em ±10 só na entrada da rede, para manter o gradiente estável.

### 3. Validação: o ponto crítico com 7 eventos
- **Teste (eventos 6–7) só é usado uma vez, no final.** Nenhum threshold, hiperparâmetro ou feature é escolhido olhando para ele.
- **Leave-one-event-out só nos eventos 1–5** (5 folds). Cada fold é um bloco contíguo de tempo com um evento (corte no meio entre eventos vizinhos), com **purge de 48h** nas bordas do bloco retido. Como cada bloco tem período normal, os scores OOF servem para escolher o threshold **e** para estimar FA/semana. Preço aceito: o threshold sai de 5 eventos, não de 7.
- Split temporal auxiliar (treino 1–4, validação 5): só fixa o nº de iterações (LightGBM) e de épocas (LSTM). Esses números são usados nos folds do LOEO e no modelo final.
- Limites, scaler e seleção de features são fitados **dentro de cada fold**, só no treino normal do fold.
- **Modelo final:** treinado em todo o período de desenvolvimento (eventos 1–5) com os hiperparâmetros fixados, e aplicado uma vez no teste.

### 4. Modelos (03 e 04), do mais simples ao mais complexo
| # | Modelo | Por quê |
|---|---|---|
| 1 | Regra z-score por sensor vs baseline móvel mascarado | O que um SCADA faria; piso de comparação |
| 2 | Isolation Forest (só dados normais) | Não supervisionado; não depende dos eventos |
| 3 | LightGBM nas features rolling, `scale_pos_weight` | Forte em dados tabulares, interpretável (SHAP/importância) |
| 4 | **LSTM (PyTorch)**: janelas de 24h (144 passos × sensores) → P(falha em 24h) | Aprende a dinâmica temporal direto da série; pos_weight na loss |

Fica de fora: autoencoder LSTM, Transformers e TCN. Com 7 eventos o ganho é improvável. Fica citado como próximo passo.

`scale_pos_weight` / `pos_weight` são ajustados para favorecer o recall. O early stopping (só no split auxiliar) usa PR-AUC, que é estável. A **seleção de modelo** usa o recall por evento com FA dentro do orçamento.

**Expectativa do LSTM, registrada antes de rodar:** em cada fold do LOEO ele treina com 4 eventos, ~576 linhas positivas (4 × 144) e janelas muito sobrepostas. O resultado provável é ficar abaixo do LightGBM. Se isso acontecer, é um achado (pouco dado para deep learning), não uma falha do projeto, e o relatório trata assim.

### 5. Avaliação (05): recall em primeiro lugar

**Contagem de acertos e falsos alarmes** (sobre o sinal de alarme depois da persistência N=2):
| Alarme cai em… | Conta como |
|---|---|
| `[início − 24h, início − 1h]` | **detecção** do evento |
| `(início − 1h, início)` | **ignorado** (nem acerto nem FA); reportado à parte como **detecção tardia** do evento |
| ANORMAL ou recuperação (12h) | **ignorado** (nem acerto nem FA) |
| qualquer outro momento (período normal) | **falso alarme** |

- O **cooldown de 24h é só uma regra de contagem de FA**: alarmes de FA a menos de 24h do anterior não contam de novo. A detecção usa o sinal sem cooldown, então um FA não "esconde" um evento logo depois.
- FA/semana = nº de FA / semanas de período normal contável (exclui pré-falha, ANORMAL e recuperação).

- **Métrica primária: recall por evento**, sempre como **k/n eventos** (k/5 no OOF, k/2 no teste), nunca só em %. O recall pontual (por linha) é secundário, porque basta 1 alarme por evento.
- Métricas que acompanham o recall:
  - **lead time** mediano, em horas;
  - **detecções tardias** por evento (mostra quando o modelo "quase" pegou, útil nos eventos curtos 6 e 7);
  - **falsos alarmes/semana**, por modelo, reportado como o custo do recall;
  - PR-AUC como diagnóstico;
  - F2 (β=2, pesa o recall) no nível pontual.
- **Escolha do threshold, em percentil:** a escala do score bruto de LightGBM/LSTM/IF muda entre treinos, então um threshold bruto vindo dos 5 modelos do LOEO não vale para o modelo final. Cada modelo converte seu score em **percentil da distribuição dos seus próprios scores no seu treino NORMAL** (ECDF). Nos OOF: para cada evento, pega o maior percentil sustentado por 2 janelas seguidas em `[início − 24h, início − 1h]`; o threshold é o **mínimo entre os 5 eventos, menos `THRESHOLD_MARGIN`** (em pontos de percentil, no `config.py`). O modelo final usa o mesmo threshold em percentil. O z-score não treina e usa threshold bruto.
- **Política de alarme:** persistência de N=2 janelas seguidas (N alto atrasa e perde os eventos curtos 6 e 7). Também entra a opção de ensemble **OR** (alarme se o LightGBM *ou* o z-score dispara): aumenta o recall e o custo em FA fica medido. O orçamento de ≤ 2 FA/semana vale **para cada modelo isolado**; o OR é reportado à parte.
- Saídas:
  - **curva recall por evento × FA/semana** para cada modelo (a figura principal), no OOF;
  - tabela comparativa dos 4 modelos: OOF (k/5) e teste (k/2), lead time, tardias, FA/semana;
  - timeline do score de risco com os eventos marcados;
  - importância dos sensores (LightGBM);
  - recomendação final, decidida **com os números do OOF**: o modelo com maior recall por evento e menor FA/semana, dentro do orçamento. O teste só confirma ou não, e o resultado é reportado como saiu.

### 6. Entregável final: `reports/RELATORIO.md`

Escrito em PT-BR depois de rodar o 05, com os números reais. O relatório tem dois objetivos: explicar **por que** cada decisão foi tomada e servir de **roteiro para repetir o projeto em outros dados**. Seções:
1. **Enquadramento do problema.** Por que o problema virou "alarme até 24h antes" (classificação com horizonte), e não "detectar a falha em curso" nem "prever RUL". Qual pergunta de negócio cada escolha responde.
2. **Leitura das séries (EDA).** O roteiro das 13 análises, com a figura-chave e a decisão que cada uma gerou. Escrito para alguém repetir em outros sensores.
3. **Caminho das métricas.** Por que a acurácia e a ROC-AUC enganam com 7 eventos e 93% de NORMAL. Por que o recall é medido por evento (k/n), e não por linha. Por que existe `MIN_LEAD` e o que é detecção tardia. Como o FA é contado. Como o threshold sai dos OOF em percentil. Cada métrica descartada aparece com o motivo do descarte.
4. **Outliers: artefato vs sinal.** A tabela de tipos, os 3 filtros de flatline e os dois baselines, com a evidência da EDA.
5. **Validação com poucos eventos.** Por que o teste fica intocado, por que LOEO só em 1–5 com purge, e o que daria errado com um split aleatório (vazamento entre janelas vizinhas).
6. **Modelos em ordem de complexidade.** O que cada um acrescentou de fato, inclusive se o LSTM valeu ou não o custo (a expectativa registrada antes de rodar entra aqui).
7. **O que deu errado / o que surpreendeu.** Eventos perdidos, sensores que enganaram, hipóteses que caíram.
8. **Playbook para outros dados.**
   - O que levantar com a operação antes de modelar: definição de falha, horizonte útil, lead mínimo, falsos alarmes tolerados e se existe documentação dos sensores.
   - O que é genérico e se reaproveita: `labels.py`, `splits.py`, `metrics.py`, `clean.py` e o esqueleto de `features.py`.
   - O que é específico do dado e deve ser refeito: limites físicos, frequência de resample, janelas das features, parâmetros do flatline e sensores descartados.
   - O que muda por projeto fica centralizado em `src/pdm/config.py`.
   - Sinais de alerta: menos de ~5 eventos, rótulo que mistura falha e recuperação, sensores que só existem em parte do período.

## Arquivos críticos a criar
- Código: `src/pdm/{config,data,clean,labels,features,splits,metrics,lstm}.py`
- Notebooks: `notebooks/01..05`
- Testes: `tests/test_{labels,metrics,clean,features,splits}.py`
- Relatório: `reports/RELATORIO.md`
- `requirements.txt`: pandas, numpy, pyarrow, scikit-learn, lightgbm, statsmodels, torch-cpu, matplotlib, jupyter, ipykernel, pytest
- `.gitignore`, incluindo `.venv/`
- `README.md` em PT-BR: problema, dados, como rodar com o venv e resultados (recall como **k/2 eventos** no teste e k/5 no OOF)

## Verificação
1. Criar e ativar o venv: `py -3.12 -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, registrar o kernel `pdm`. Todos os passos abaixo rodam dentro do venv.
2. `pytest tests/`:
   - o rótulo marca exatamente 24h antes de cada um dos 7 episódios (última hora incluída);
   - nenhuma feature usa dado futuro;
   - o Hampel causal não olha o futuro (alterar `x[t+1:]` não muda `out[t]`) e não remove linhas;
   - flatline: bomba parada e sensor quantizado **não** viram NaN; sensor travado isolado vira;
   - baseline móvel ignora linhas ANORMAL/recuperação e dá NaN com < 48h válidas;
   - LOEO não contém nenhuma linha do período de teste; purge de 48h aplicado;
   - métricas em casos sintéticos: alarme em `(início − 1h, início)` é tardio e não conta; alarme no ANORMAL não é FA; cooldown não esconde um evento; threshold em percentil.
3. `jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb` em ordem, sem erros. O 05 gera a tabela comparativa, a curva recall × FA/semana e as figuras em `reports/figures/`.
4. Ordem garantida no 05: threshold e modelo recomendado ficam definidos (e salvos) com o OOF **antes** da célula que avalia o teste. O teste roda uma vez e o resultado é reportado como saiu, sem voltar para ajustar.
5. `reports/RELATORIO.md` preenchido com os números do 05 e com as 8 seções presentes.

## Riscos
- Com 7 eventos (5 no LOEO, 2 no teste), toda métrica tem alta variância. O teste é 0/2, 1/2 ou 2/2; o README mostra assim.
- O threshold é escolhido com 5 eventos e pode não generalizar; a margem e a curva recall × FA/semana deixam esse custo visível.
- O threshold em percentil usa a ECDF do treino normal; scores in-sample tendem a ser mais baixos, então no teste o percentil fica inflado → mais FA (erra para o lado do recall). Fica medido, não escondido.
- Os eventos 6 (42 min) e 7 (76 min) são falhas reais, mas curtos: o precursor pode ser mais fraco e eles são os mais prováveis de não serem detectados (a contagem de detecções tardias mostra se foi por pouco).
- Logo depois do evento 5 o baseline móvel tem pouco dado válido; o mínimo de 48h evita z-scores absurdos, mas o começo do teste pode ter features NaN.
- `ANORMAL` junta quebra e recuperação, então o início do episódio é tratado como o momento da falha.
