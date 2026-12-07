# Relatório — alarme até 24h antes da falha (bomba industrial, 52 sensores)

> Todos os números deste relatório vêm dos notebooks `01`–`05`, que podem ser reexecutados para reproduzi-los. As tabelas completas estão no notebook 05 e as figuras em `reports/figures/`. O código está em `src/pdm/`; os notebooks só importam esse código e contam a história.

---

## 0. Como ler este relatório

O relatório segue a ordem em que o projeto foi feito. Cada etapa responde a quatro perguntas:

1. **O que foi feito** (técnica e parâmetros).
2. **Por que** (qual problema a técnica resolve e o que daria errado sem ela).
3. **O que saiu** (números reais).
4. **Como reaplicar em outra base de dados** (o que copiar e o que recalibrar).

Se quiser só a conclusão, leia a seção 1 (resumo) e a seção 12 (o modelo passou na validação?). Se quiser repetir o projeto em outros dados, a seção 14 traz um passo a passo.

### Glossário de siglas e termos

| Sigla / termo | Significado | Em uma frase |
|---|---|---|
| **EDA** | *Exploratory Data Analysis* (Análise Exploratória de Dados) | Estudar os dados antes de modelar. |
| **FA** | Falso Alarme | Alarme disparado quando não havia falha a caminho. |
| **FA/semana** | Falsos Alarmes por semana | Custo operacional do alarme. O orçamento aqui é ≤ 2. |
| **OOF** | *Out-Of-Fold* (fora da dobra) | Previsão feita sobre um trecho que o modelo não viu no treino. |
| **LOEO** | *Leave-One-Event-Out* (deixar um evento de fora) | Validação cruzada em que cada rodada esconde um evento de falha. |
| **RUL** | *Remaining Useful Life* (vida útil restante) | Prever "quantas horas faltam" até a falha. Não foi o caminho escolhido. |
| **ROC-AUC** | *Receiver Operating Characteristic – Area Under the Curve* (área sob a curva ROC) | Métrica de ordenação que engana quando há muito mais normais que falhas. |
| **PR-AUC** | *Precision-Recall – Area Under the Curve* (área sob a curva precisão × recall) | Métrica de ordenação adequada a classes raras. Ao acaso, vale a taxa-base. |
| **AP** | *Average Precision* (precisão média) | Forma de calcular a PR-AUC usada no código (`average_precision_score`). |
| **AUC** | *Area Under the Curve* (área sob a curva) | Aqui, usada por feature: 0,5 = não separa; longe de 0,5 = separa. |
| **F2** | F-score com β = 2 | Média entre precisão e recall que dá peso 2× ao recall. |
| **Recall** | Revocação / sensibilidade | Fração das falhas que o alarme pegou (aqui, contada **por evento**). |
| **ECDF** | *Empirical Cumulative Distribution Function* (função de distribuição acumulada empírica) | Converte um score em percentil, comparando com scores de referência. |
| **IF** | *Isolation Forest* (Floresta de Isolamento) | Modelo de detecção de anomalias que não usa rótulos. |
| **LightGBM / LGBM** | *Light Gradient Boosting Machine* (máquina de *gradient boosting* leve) | Modelo supervisionado de árvores de decisão em sequência. |
| **LSTM** | *Long Short-Term Memory* (memória de longo e curto prazo) | Rede neural recorrente para séries temporais. |
| **SCADA** | *Supervisory Control and Data Acquisition* (sistema de supervisão e aquisição de dados) | O sistema de alarmes "clássico" da planta, baseado em limites. |
| **MAD** | *Median Absolute Deviation* (desvio absoluto mediano) | Medida de dispersão robusta a outliers. |
| **IQR** | *Interquartile Range* (intervalo interquartil, p75 − p25) | Outra medida de dispersão robusta. |
| **σ** | Desvio-padrão (sigma) | Unidade de "quão longe do normal". |
| **pXX** | Percentil XX | Ex.: p99 = valor abaixo do qual estão 99% dos dados. |
| **ACF / PACF** | *Autocorrelation Function / Partial Autocorrelation Function* (função de autocorrelação / autocorrelação parcial) | Quanto a série "lembra" do próprio passado. |
| **STL** | *Seasonal-Trend decomposition using Loess* (decomposição sazonal-tendência por regressão local) | Separa série em tendência + sazonal + resíduo. |
| **NaN** | *Not a Number* (valor ausente) | Dado faltante. |
| **PS_XX** | Prefixo das tags dos sensores no dado bruto (`TAG_iALL_PS_XX.csv`) | Não há documentação do significado físico de cada sensor. |
| **CSV** | *Comma-Separated Values* (valores separados por vírgula) | Formato dos arquivos brutos. |
| **OR** | "OU" lógico | Ensemble em que basta um modelo disparar para soar o alarme. |
| **BCE** | *Binary Cross-Entropy* (entropia cruzada binária) | Função de perda usada para treinar o LSTM. |
| **Adam** | *Adaptive Moment Estimation* (estimativa adaptativa de momentos) | Otimizador usado no LSTM. |
| **SHAP** | *SHapley Additive exPlanations* (explicações aditivas de Shapley) | Técnica de explicabilidade; citada no plano, aqui usamos importância por ganho. |
| **TCN** | *Temporal Convolutional Network* (rede convolucional temporal) | Arquitetura de deep learning que ficou de fora. |
| **KPI** | *Key Performance Indicator* (indicador-chave de desempenho) | Ex.: recall por evento, FA/semana, lead time. |
| **Lead time** | Antecedência | Quantas horas antes da falha o alarme disparou. |
| **Purge** | Expurgo | Faixa de dados descartada entre treino e validação para evitar vazamento. |
| **Vazamento (*leakage*)** | — | Quando informação do futuro ou da validação entra no treino e infla o resultado. |

---

## 1. Resumo executivo

- **Objetivo:** disparar um alarme até **24h antes** de uma falha da bomba, com pelo menos **1h** de antecedência útil. A prioridade é o **recall** (pegar todas as falhas), tolerando até **2 FA (Falsos Alarmes) por semana** por modelo.
- **Dados:** 5 meses (01/04/2018 a 31/08/2018), 1 amostra por minuto, 52 sensores (51 úteis depois da limpeza, 50 usados nos modelos) e **apenas 7 falhas**: 5 no período de desenvolvimento e 2 no período de teste, que ficou intocado até o final.
- **Plano:** EDA (Análise Exploratória de Dados) com 13 análises → limpeza que separa ruído de sinal → rótulo "vai falhar nas próximas 24h?" → features só com dados do passado → validação LOEO (*Leave-One-Event-Out*) nos 5 eventos de desenvolvimento → 5 modelos em ordem crescente de complexidade → escolha do modelo e do threshold **antes** de olhar o teste → uma única avaliação no teste.
- **Resultado:**
  - Dentro do orçamento de 2 FA/semana, o melhor modelo no OOF (*Out-Of-Fold*) foi o **Isolation Forest: 4/5 eventos a 1,98 FA/semana**. Um alarme aleatório com essa mesma taxa acertaria ≈ 24%.
  - **No teste, esse mesmo ponto de operação detectou 0/2.**
  - Para pegar 5/5 no OOF, o threshold precisa cair até ≈ 6 FA/semana (3× o orçamento). Nessa taxa, um alarme aleatório já acerta ≈ 58% dos eventos. No teste, esse ponto pegou 2/2 (IF e `lgbm_agg`) com 6,4 FA/semana, o que **não se distingue do acaso**.
- **Veredito:** **o modelo não passou na validação** segundo os critérios definidos antes de modelar (recall alto **e** ≤ 2 FA/semana **e** confirmação no teste). **Não deve ser usado no dia a dia como mecanismo único de alarme.** Detalhes na seção 12.
- **Por que não funcionou:** não é um defeito de código. O EDA mostrou que **cada falha tem um precursor diferente** (nenhuma das 109 features testadas se comporta da mesma forma nos 5 eventos), e três dos cinco eventos de desenvolvimento quase não mostram sinal antes da falha. Com 5 exemplos, nenhum modelo aprende um padrão que não existe de forma consistente.
- **Valor do projeto:** um pipeline validado e testado, reaproveitável em outras bases (seção 14), e um diagnóstico claro do que falta: mais eventos de falha e documentação dos sensores.

---

## 2. Os dados

| Item | Valor |
|---|---|
| Arquivos | 52 sensores `data/TAG_iALL_PS_XX.csv` (colunas `timestamp,valor`) + `data/target_iALL_PS.csv` (rótulo `NORMAL`/`ANORMAL`) |
| Período | 2018-04-01 → 2018-08-31 |
| Frequência | 1 amostra/min (220.320 linhas por sensor) |
| Rótulo | `NORMAL` 205.836 min / `ANORMAL` 14.484 min |
| Episódios de falha (`ANORMAL` contíguo) | 7: 12/04 21:55 (945 min) · 18/04 00:30 (3.111) · 19/05 03:18 (1.313) · 25/05 00:30 (606) · 28/06 22:00 (8.391, até ≈ 04/07) · 08/07 00:11 (42) · 25/07 14:00 (76) |
| Sensores descartados | `PS_15` (100% vazio) e `PS_50` (para de enviar dados em 08/07; 92% NaN (valor ausente) no teste) |

**Limitação importante:** o rótulo `ANORMAL` mistura a quebra e o tempo de recuperação. Por isso o **início** de cada episódio foi tratado como o momento da falha. Também não há documentação do que cada sensor mede (pressão, vazão, vibração etc.), então todos os limites foram estimados a partir dos dados.

---

## 3. Enquadramento do problema

### O que foi feito
O problema foi formulado como **classificação com horizonte**: a cada 10 minutos, o modelo responde "vai haver falha nas próximas 24h?".

### Por que essa formulação (e não as outras)
| Alternativa | Por que foi descartada |
|---|---|
| Detectar a falha **em curso** | É trivial (os sensores já mostram a quebra) e não dá tempo de a manutenção agir. |
| Prever o RUL (*Remaining Useful Life*, vida útil restante) | Exige degradação monotônica (o equipamento "piora aos poucos") e muitos ciclos completos até a falha. Aqui há 7 eventos, e a EDA mostrou que o desvio não cresce em rampa. |
| **Alarme com horizonte de 24h** ✔ | Responde à pergunta de negócio "a manutenção consegue agir antes da quebra?". |

### Parâmetros do enquadramento (em `src/pdm/config.py`)
| Parâmetro | Valor | Significado |
|---|---|---|
| `HORIZON` | 24h | Janela antes da falha em que um alarme é útil. |
| `MIN_LEAD` | 1h | Antecedência mínima. Um alarme com menos de 1h é "detecção tardia" e **não conta** como acerto. |
| `RECOVERY` | 12h | Período pós-falha excluído do treino e da contagem de FA. |
| `FA_BUDGET` | 2/semana | Falsos alarmes tolerados por modelo. |

**Detalhe intencional:** a última hora antes da falha fica com rótulo positivo no treino (é o trecho mais parecido com o precursor e tirá-la reduziria os já poucos positivos), mas a métrica só conta detecções até `início − 1h`.

### Como reaplicar
Antes de qualquer código, decida com a operação: o que é "falha", qual horizonte é útil, qual antecedência mínima permite agir e quantos FA por semana a equipe aceita. Esses quatro números mudam tudo o que vem depois.

---

## 4. Plano de ação (visão geral do pipeline)

```
CSV brutos (1 min)
   │  data.py   → junta os 52 sensores, grade regular de 1 min, Hampel causal,
   │              marca sensor travado, resample 10 min (mediana/mín/máx)      [não usa rótulo]
   ▼
frame.parquet (22.032 linhas × sensores)
   │  labels.py → episódios de falha, classes (normal / pré / tardia / falha / recuperação)
   │  features.py → baseline móvel de 7 dias, robust z, janelas 1h/6h/24h      [só passado]
   ▼
361 features
   │  splits.py → desenvolvimento vs teste; LOEO com purge de 48h
   │  models.py / lstm.py → 5 modelos; fitados DENTRO de cada fold
   │  metrics.py → score → percentil (ECDF) → alarme (2 janelas) → recall por evento, FA/semana
   ▼
OOF (eventos 1–5) → escolha de modelo e threshold → models/decision.json
   ▼
Teste (eventos 6–7): uma única avaliação
```

**Por que essa ordem importa:** `data.py` não conhece rótulos nem splits, então só faz transformações que valem igual em qualquer fold. Tudo que é "aprendido dos dados" (limites, scaler, modelo) depende de quais linhas são treino e por isso é refeito **dentro de cada fold**. Se fosse calculado uma vez sobre todos os dados, a validação veria informação do trecho que deveria estar escondido.

| Etapa | Notebook | Código |
|---|---|---|
| EDA (13 análises) | `01_eda` | — |
| Rótulo e features | `02_labeling_features` | `labels.py`, `features.py` |
| Modelos de base (regra z, IF, LightGBM) | `03_baselines` | `models.py`, `pipeline.py` |
| LSTM | `04_lstm` | `lstm.py` |
| Avaliação, decisão e teste | `05_evaluation` | `metrics.py` |
| Testes automatizados | `pytest tests/` | `tests/test_*.py` |

---

## 5. Leitura das séries (EDA) — as 13 análises

Notebook `01_eda`. Cada análise segue o roteiro **Pergunta → Técnica → Como ler → Resultado → Decisão**.

**Regra anti-vazamento do EDA:** as análises que olham o comportamento antes da falha (10–12) usam **só os eventos 1–5**. No período de teste, o EDA só verifica a qualidade do dado (gaps, missing, faixa de valores), sem olhar o que acontece antes dos eventos 6 e 7. Se olhássemos, escolheríamos sensores e janelas "sabendo a resposta" do teste.

### 5.1 Integridade do índice temporal
- **Pergunta:** a série é mesmo 1 amostra/min, sem buracos nem duplicatas?
- **Técnica:** diferença entre timestamps consecutivos (`diff()`), contagem de intervalos ≠ 1 min e de duplicatas.
- **Por que primeiro:** toda janela móvel assume passo constante. Se faltarem 2h, uma "janela de 1h" contada em linhas passa a cobrir 3h.
- **Resultado:** os 53 arquivos têm o mesmo índice, 1 min, sem buracos.
- **Decisão:** reindexar para grade regular de 1 min (`asfreq("1min")`) por segurança.

### 5.2 Missing ao longo do tempo
- **Pergunta:** quando falta dado? Falta em vários sensores ao mesmo tempo?
- **Técnica:** heatmap sensor × dia com a fração de NaN.
- **Como ler:** faixa vertical = o sistema de aquisição parou (todos juntos); faixa horizontal = sensor ruim; NaN concentrado perto das falhas = o próprio missing pode ser precursor.
- **Resultado:** `PS_15` está 100% vazio; `PS_50` morre em 08/07. Os demais têm no máximo 11% de NaN (`PS_51`).
- **Decisão:** descartar `PS_15` e `PS_50` (`DROP_SENSORS`). Criar a feature `nanfrac` (fração de NaN), porque missing pode carregar informação.

### 5.3 Visão geral de cada sensor
- **Pergunta:** qual o "jeito" de cada série (nível, tendência, degraus, ruído, picos)?
- **Técnica:** *small multiples* (um painel por sensor) com os episódios `ANORMAL` sombreados.
- **Resultado:** as falhas aparecem em poucos sensores. Há um regime rebaixado nos sensores `PS_19`–`PS_25` que não corresponde a nenhum rótulo.
- **Decisão:** investigar regimes (análise 5).

### 5.4 Distribuição e quantização
- **Pergunta:** o sensor é contínuo ou anda em degraus? Existem limites físicos visíveis?
- **Técnica:** histograma por sensor, número de valores únicos, menor passo entre valores distintos.
- **Por que:** um sensor quantizado fica parado em um valor por longos trechos de forma legítima, e isso não deve ser confundido com sensor travado.
- **Resultado:** nenhum valor repetido consecutivo; ruído grande; valores negativos; sem limites físicos fixos.
- **Decisão:** limites "físicos" estimados estatisticamente (seção 6.3); filtro de flatline mantido, mas sem efeito neste dado.

### 5.5 Regimes de operação
- **Pergunta:** a bomba tem estados distintos (parada, partida, carga)?
- **Técnica:** KMeans (agrupamento por k-médias) com k = 2 nos dados normalizados, avaliado pela silhueta (medida de quão separados estão os grupos, de −1 a 1).
- **Resultado:** silhueta 0,47. O segundo regime (sensores `PS_19`–`PS_25` rebaixados) aparece em ≈ 28/04–16/05 e de novo a partir de 26/06.
- **Decisão:** não virou feature, porque só há 2 intervalos desse regime e o modelo não teria como aprender o que ele significa. Fica como próximo passo tratá-lo explicitamente.

### 5.6 Tendência e estacionariedade
- **Pergunta:** a média e a variância de cada sensor mudam ao longo dos meses?
- **Conceito:** uma série é **estacionária** quando suas estatísticas não dependem do tempo. Se há *drift* (deriva), um limite fixo calculado em abril fica errado em agosto.
- **Técnica:** média e desvio móveis de 7 dias; comparação mês a mês, em unidades de σ (desvio-padrão).
- **Resultado:** 31 de 50 sensores têm deriva mensal maior que 0,3σ.
- **Decisão:** comparar cada sensor com um **baseline móvel de 7 dias** (seção 7.1), e não com uma média fixa.

### 5.7 Sazonalidade (dia/semana)
- **Pergunta:** existe ciclo diário (turnos, temperatura ambiente)?
- **Técnica:** perfil médio por hora do dia; decomposição STL (*Seasonal-Trend decomposition using Loess*) em sensores representativos.
- **Resultado:** amplitude diária mediana de 0,16σ, pequena perto do ruído (só `PS_37` passa de 1σ).
- **Decisão:** não incluir feature de hora do dia.

### 5.8 Memória da série (autocorrelação)
- **Pergunta:** por quanto tempo o valor de agora ainda "lembra" o passado?
- **Técnica:** ACF/PACF (*Autocorrelation Function / Partial Autocorrelation Function*) em 1 min e 10 min.
- **Resultado:** dois tipos de sensor: os de **ruído branco** (sem memória, como a maioria de `PS_00`–`PS_09`) e os **persistentes** (memória longa).
- **Decisão:** resample para 10 min (perde pouco nos persistentes e reduz o ruído nos outros) e janelas de 1h, 6h e 24h, que cobrem memórias curtas e longas.

### 5.9 Relação entre sensores
- **Pergunta:** algum sensor é cópia de outro?
- **Técnica:** correlação de Spearman (ρ, robusta a outliers) com agrupamento hierárquico, só no período normal.
- **Resultado:** a maior correlação é |ρ| = 0,67.
- **Decisão:** nenhum sensor descartado por redundância (o critério seria |ρ| > 0,95).

### 5.10 Análise alinhada nos eventos (*superposed epoch*), eventos 1–5
- **Pergunta:** o que cada sensor faz nas horas antes da falha?
- **Técnica:** para cada evento, recortar de −48h a +12h com t = 0 no início da falha, normalizar pelo robust z contra os 7 dias anteriores e sobrepor os 5 eventos.
- **Como ler:** um sensor útil se afasta de 0 **antes** de t = 0 e de forma parecida entre os eventos. Se só muda depois de t = 0, ele descreve a falha, mas não a prevê.
- **Resultado:** os eventos 3 e 5 têm precursor forte (21 e 30 sensores reagem); os eventos 1, 2 e 4 quase não têm (2 a 4 sensores). Só `PS_13`, `PS_28` e `PS_31` reagem em ≥ 3 dos 5 eventos. Nos eventos fortes, o desvio aparece 40–48h antes e **diminui** até a falha (não é uma rampa).
- **Decisão:** manter o horizonte de 24h; usar features em várias janelas. É também o primeiro sinal de que o problema seria difícil.

### 5.11 Outliers: artefato vs sinal
- **Pergunta:** picos e valores extremos são ruído ou aviso?
- **Técnica:** taxa de |robust z| > 6 e taxa de picos detectados pelo filtro de Hampel, por classe (normal, pré-falha, falha).
- **Resultado:** as taxas são parecidas entre as classes (≈ 1%). O que separa é o **desvio sustentado**, e só nos eventos fortes.
- **Decisão:** picos curtos são ruído e podem ser suavizados; desvio sustentado é sinal e **não pode ser removido**. Regra: nunca apagar linhas por critério de outlier.

### 5.12 Flatline e recuperação
- **Pergunta:** há trechos constantes (sensor travado)? Quanto tempo depois da falha os sensores voltam ao normal?
- **Técnica:** distribuição do tamanho das sequências de valores iguais; robust z nas horas após o fim de cada `ANORMAL`.
- **Resultado:** nenhum flatline neste dado; recuperação em até 5,7h.
- **Decisão:** excluir 12h após cada falha (cobre com folga).

### 5.13 Tabela-resumo por sensor
`reports/sensor_summary.csv`: uma linha por sensor com % de NaN (dev e teste), se é ruído branco, amplitude sazonal, maior correlação, em quantos eventos reage como precursor, antecedência mediana e a decisão (mantém/descarta). É a ponte entre o EDA e o `config.py`.

### Conclusão do EDA que mais pesou depois
**O precursor não é o mesmo entre eventos.** O notebook 02 testou cada feature com uma AUC (*Area Under the Curve*) por evento (pré-falha vs normal vizinho): **nenhuma das 109 features tem a mesma direção nos 5 eventos**. Exemplo: `n_out_24h` (nº médio de sensores fora do normal nas últimas 24h) tem AUC 1,00 no evento 5 e 0,76 no 3, mas 0,18 no evento 4 (o sistema estava *mais calmo* antes dessa falha) e 0,40 no 2. Um modelo supervisionado treinado em 4 eventos não tem como aprender uma regra que valha para o quinto.

---

## 6. Tratamento dos dados (limpeza) — `data.py` e `clean.py`

### 6.1 Picos curtos: filtro de Hampel **causal**
- **O que é:** para cada instante t, calcula a mediana e o MAD (*Median Absolute Deviation*, desvio absoluto mediano) das últimas 11 amostras (incluindo t). Se o valor está a mais de 6 × 1,4826 × MAD da mediana, é pico e é trocado pela mediana. (1,4826 converte o MAD na escala do desvio-padrão para dados normais.)
- **Por que "causal":** o Hampel tradicional usa uma janela centrada (passado e futuro). Em produção o futuro não existe, então usar a janela centrada no treino daria ao modelo uma informação que ele não terá no dia a dia.
- **Por que 6σ e não 3σ:** o EDA mostrou ruído grande; com 3σ, o filtro apagaria parte do sinal.
- **Resultado:** 0,25% das amostras corrigidas. A contagem de picos por janela vira a feature `spikes`, para não jogar fora a informação.
- **Teste automatizado:** alterar `x[t+1:]` não muda a saída em t, e nenhuma linha é removida.

### 6.2 Sensor travado (flatline): 3 filtros em ordem
Um trecho constante só vira NaN se passar pelos três:
1. **Regime:** se a bomba está parada, valores constantes são legítimos.
2. **Multivariado:** se ≥ 50% dos sensores estão constantes ao mesmo tempo, é um estado do sistema (parada, aquisição congelada), não um sensor morto.
3. **Por sensor:** o trecho precisa ser mais longo que o normal daquele sensor (p99 do tamanho das sequências no período de desenvolvimento, mínimo de 30 min). Isso protege sensores quantizados.

- **Resultado:** não disparou neste dado (nenhum valor repetido). Fica no pipeline porque é essencial em outras bases.
- **Teste automatizado:** bomba parada e sensor quantizado **não** viram NaN; sensor travado isolado vira.

### 6.3 Valores fora dos limites "físicos"
- **O que é:** sem documentação dos sensores, os limites são estatísticos: p0,1 e p99,9 do **treino normal do fold**, alargados em 20% da faixa.
- **Por que dentro do fold:** se os limites viessem de todos os dados, incluiriam valores do bloco de validação.
- **Uso:** os valores fora dos limites **não são apagados**; a contagem vira a feature `n_lim`.

### 6.4 Resample para 10 minutos
- **O que é:** cada janela de 10 min vira uma linha com **mediana**, **mínimo** e **máximo** de cada sensor (22.032 linhas no total).
- **Por que mediana:** é robusta a picos. **Por que mín e máx:** um pico curto antes da falha sumiria na média.
- **Por que 10 min:** reduz o tamanho em 10× e é resolução de sobra para um horizonte de 24h (EDA 5.8).

### 6.5 Valores ausentes
- Não se usa `bfill` (preencher com o valor seguinte), porque isso traz o futuro para o passado.
- NaN é mantido nas features (o LightGBM lida com isso nativamente). Para IF e LSTM, NaN vira 0 **depois** da padronização (0 = "no centro do normal").
- A fração de NaN vira a feature `nanfrac`.

### Resumo: artefato vs sinal
| Tipo | Tratamento |
|---|---|
| Pico de 1–5 amostras | Hampel causal (janela 11, 6σ) → mediana; contagem vira feature |
| Sensor travado | 3 filtros → NaN + feature `stuck` |
| Fora dos limites estatísticos | contagem `n_lim`, fitada no treino normal de cada fold |
| Mudança de regime | não é outlier; mantém |
| Desvio sustentado | **é o sinal**: vira feature (robust z) |

---

## 7. Rótulo e features — `labels.py` e `features.py`

### 7.1 Rótulo: cinco classes
Cada linha de 10 min recebe uma classe:

| Classe | Trecho | Uso no treino | Uso na métrica |
|---|---|---|---|
| 0 normal | o resto | negativo (y = 0) | alarme aqui = FA |
| 1 pré-falha | `[início − 24h, início − 1h)` | positivo (y = 1) | alarme aqui = **detecção** |
| 2 última hora | `[início − 1h, início)` | positivo (y = 1) | alarme aqui = detecção tardia (não conta) |
| 3 falha | episódio `ANORMAL` | **excluída** | ignorada |
| 4 recuperação | 12h após a falha | **excluída** | ignorada |

Contagem (linhas de 10 min):

| Classe | Desenvolvimento | Teste |
|---|---|---|
| normal | 11.195 | 7.871 |
| pré-falha (detectável) | 690 | 276 |
| última hora | 30 | 12 |
| falha | 1.441 | 13 |
| recuperação | 324 | 180 |

A taxa-base de positivos no desenvolvimento é **6%**: a cada 100 linhas usáveis, 6 são pré-falha.

**Por que excluir falha e recuperação:** prever uma falha que já está acontecendo é trivial e infla as métricas sem ajudar a manutenção.

### 7.2 Baseline móvel mascarado e robust z
- **Robust z:** `z = (valor − mediana) / (IQR / 1,349)`. É a versão robusta do z-score: usa mediana e IQR (*Interquartile Range*, intervalo interquartil) no lugar de média e desvio-padrão, que seriam distorcidos pelos próprios outliers. (Dividir o IQR por 1,349 o coloca na escala do desvio-padrão.)
- **Baseline:** mediana e IQR dos **7 dias anteriores**, deslocados uma linha (`shift(1)`) para usar só o passado.
- **Mascarado:** ignora linhas de falha e recuperação. É legítimo: em produção, a manutenção sabe quando a bomba estava quebrada.
- **Mínimo de 48h válidas:** se não houver, z = NaN. Isso importa logo depois do evento 5 (≈ 5,8 dias de falha): sem esse mínimo, o baseline sairia de poucas horas de dado.
- **Resultado:** z indisponível em 3,2% do desenvolvimento e 3,9% do teste.
- **Teste automatizado:** o baseline ignora falha/recuperação e dá NaN com < 48h válidas.

### 7.3 As 361 features (todas só com passado)
| Grupo | Features | Quantidade | Ideia |
|---|---|---|---|
| Por sensor | `z` (agora) | 50 | desvio atual |
| | `z1h`, `z6h`, `z24h` (média móvel do z) | 150 | desvio sustentado em 3 escalas |
| | `zstd6h` (desvio-padrão do z em 6h) | 50 | instabilidade |
| | `ztrend` = `z1h − z24h` | 50 | mudança recente vs último dia |
| | `rng6h` (máx − mín do bin ÷ escala, média de 6h) | 50 | oscilação dentro dos 10 min |
| De sistema | `n_out` (nº de sensores com \|z\| > 3) e médias de 1h/6h/24h | 4 | sinal multivariado |
| | `spikes` e somas de 1h/6h/24h | 4 | picos do Hampel |
| | `nanfrac`, `nanfrac_6h`, `stuck` | 3 | qualidade do dado |
| Por fold | `n_lim`, `n_lim_6h` | 2 | valores fora dos limites |

**Agregados (`aggregate`)**: para o modelo `lgbm_agg`, as features por sensor são resumidas **entre sensores** (média, máximo, p90 e média dos 5 maiores |z|). A ideia: "quantos e quanto" desviaram, sem depender de **qual** sensor, porque o EDA mostrou que os sensores que reagem mudam de evento para evento.

**Teste automatizado:** nenhuma feature muda se o futuro for alterado.

---

## 8. Validação dentro das séries temporais — `splits.py`

Esta é a parte mais crítica com tão poucos eventos. A pergunta é: **quanto este resultado vale para dados que o modelo nunca viu?**

### 8.1 Por que não usar *split* aleatório
Em séries temporais, linhas vizinhas (10 min de distância) são quase idênticas. Num split aleatório, uma janela cairia no treino e a vizinha na validação, e o modelo "acertaria" só por ter decorado a vizinha. O resultado pareceria ótimo e não valeria nada em produção. Por isso toda a validação usa **blocos contíguos de tempo**.

### 8.2 Períodos fixados antes de modelar
| Período | Datas | Eventos | Uso |
|---|---|---|---|
| **Desenvolvimento** | 01/04 → 04/07 | 1–5 | EDA de precursores, LOEO, threshold, hiperparâmetros |
| **Teste** | 05/07 → 31/08 | 6–7 + ≈ 1 mês normal (7,8 semanas contáveis) | **uma única avaliação**, no final |

Nada (threshold, hiperparâmetro, feature, sensor) foi escolhido olhando o teste. O notebook 05 grava a decisão em `models/decision.json` **antes** da célula que avalia o teste, e o resultado foi reportado como saiu.

### 8.3 LOEO (*Leave-One-Event-Out*) com purge de 48h
- **Como funciona:** o desenvolvimento é cortado em 5 blocos contíguos, cada um com um evento (o corte fica no meio entre eventos vizinhos). Em cada rodada (*fold*), um bloco fica de fora e o modelo treina no resto.
- **Purge de 48h:** as 48h de cada lado do bloco retido também saem do treino. Sem isso, as linhas de treino coladas na borda do bloco seriam quase iguais às de validação (e as features de 24h de janela "veriam" dentro do bloco).
- **Tamanhos (treino, bloco) em linhas de 10 min:** (9.663, 2.131), (9.046, 2.716), (8.969, 2.575), (8.574, 2.900), (9.145, 3.358).
- **Por que LOEO e não *k-fold* comum:** a unidade que importa é o **evento**. A pergunta é "o modelo pega uma falha que não viu?", e cada fold responde isso uma vez.
- **Por que o bloco inclui período normal:** assim o mesmo OOF mede recall **e** FA/semana.
- **Teste automatizado:** nenhum fold contém linha do teste; o purge de 48h é aplicado.

### 8.4 O que é fitado dentro de cada fold
Tudo que "aprende" com os dados: limites estatísticos (`n_lim`), `RobustScaler` (padronização por mediana e IQR) do IF e do LSTM, o próprio modelo e a ECDF de referência do percentil. O baseline móvel e as janelas são causais (só passado), então não dependem do fold.

### 8.5 Split auxiliar para hiperparâmetros
Para escolher o número de árvores (LightGBM) e de épocas (LSTM) com *early stopping* (parar o treino quando a validação para de melhorar), usou-se um split temporal: treino nos eventos 1–4, validação no evento 5, medindo PR-AUC.

- **Resultado:** LightGBM = 20 árvores (o mínimo permitido); LSTM = 26 épocas.
- **Ressalva:** isso usa o evento 5 duas vezes (escolha de iterações e fold do OOF). O efeito é pequeno, porque o LightGBM ficou no mínimo, ou seja, o early stopping não "aproveitou" o evento 5.

### 8.6 Modelo final
Treinado em todo o desenvolvimento (eventos 1–5) com os hiperparâmetros fixados, convertido para percentil contra o próprio treino normal, e aplicado uma vez no teste com o threshold do OOF.

### Como reaplicar
Esta seção é a mais reaproveitável. Em qualquer base de séries temporais com eventos raros: separe o teste por data **antes** de olhar os dados; valide por blocos contíguos (um por evento, se forem poucos); aplique purge pelo menos do tamanho da maior janela das features; fite tudo dentro do fold. `splits.py` faz isso com 25 linhas.

---

## 9. Métricas e escolha do threshold — `metrics.py`

### 9.1 Métricas descartadas e por quê
| Métrica | Problema |
|---|---|
| Acurácia | 93% das linhas são normais; um modelo que sempre diz "normal" tem 93%. |
| ROC-AUC (*Receiver Operating Characteristic – Area Under the Curve*) | Inflada pela classe majoritária; um modelo pode ter ROC-AUC alta e só gerar falsos alarmes. |
| Recall por linha como métrica principal | Basta **um** alarme por evento para a manutenção agir; pegar 50% das linhas de um evento é tão bom quanto pegar 100%. |

PR-AUC e F2 ficaram como **diagnóstico**, não como critério de escolha.

### 9.2 A política de alarme
1. O score bruto de cada modelo vira **percentil** (seção 9.4).
2. Alarme = percentil ≥ threshold por **2 janelas seguidas** (20 min, `PERSIST = 2`). Mais que isso atrasa e perderia os eventos curtos 6 e 7.

### 9.3 Como cada alarme é contado
| Alarme cai em… | Conta como |
|---|---|
| `[início − 24h, início − 1h]` | **detecção** do evento |
| `(início − 1h, início)` | ignorado; reportado à parte como **detecção tardia** |
| falha ou recuperação | ignorado |
| período normal | **FA** (Falso Alarme) |

- **Cooldown (intervalo de silêncio) de 24h:** alarmes a menos de 24h do FA anterior não contam como novo FA (na prática, a equipe trataria como o mesmo alarme). O cooldown vale só para a contagem de FA; a detecção usa o sinal sem cooldown, então um FA não esconde um evento logo depois.
- **FA/semana** = nº de FA ÷ semanas de período normal contável.
- **Recall por evento** é sempre reportado como **k/n** (k/5 no OOF, k/2 no teste), nunca só em %. Com tão poucos eventos, "80%" esconde que são 4 de 5.
- **Lead time:** horas entre o primeiro alarme válido e o início da falha.

### 9.4 Score em percentil (ECDF)
- **Problema:** a escala do score bruto muda a cada treino (o mesmo valor bruto pode ser "normal" para um fold e "anômalo" para outro). Um threshold bruto escolhido nos 5 folds não vale para o modelo final.
- **Solução:** cada modelo converte o score em **percentil da distribuição dos seus próprios scores no seu treino normal** (ECDF, *Empirical Cumulative Distribution Function*). Percentil 99 = "mais anômalo que 99% do normal que este modelo viu". Assim o threshold é comparável entre folds e com o modelo final.

### 9.5 Dois thresholds por modelo
| Ponto de operação | Como é escolhido | O que representa |
|---|---|---|
| **Recall** | Para cada evento do OOF, o maior percentil sustentado por 2 janelas na zona de detecção; pega o **pior evento − 0,5 ponto** (`THRESHOLD_MARGIN`) | o threshold mínimo para pegar os 5 eventos |
| **Orçamento** | Varre thresholds de 50 a 100 e pega o **maior recall com ≤ 2 FA/semana** (empate → menos FA) | o melhor possível respeitando o custo operacional |

### 9.6 Piso de comparação: "recall ao acaso"
Um alarme sem informação nenhuma, disparando com a mesma taxa de FA, ainda acertaria alguns eventos por sorte. Supondo alarmes aleatórios (processo de Poisson) e uma janela útil de 23h por evento (24h − 1h):

`recall ao acaso = 1 − exp(−FA/semana × 23h / 168h)`

| FA/semana | Recall ao acaso |
|---|---|
| 0,72 | ≈ 9% |
| 1,98 | ≈ 24% |
| 3,7 | ≈ 40% |
| 6,3 | ≈ 58% |

**Sem esse piso, 5/5 parece excelente; com ele, a 6 FA/semana um alarme aleatório já pegaria mais da metade.** Todo resultado deste relatório deve ser lido contra essa coluna.

### Como reaplicar
`metrics.py` não depende do dado: recebe score, classes e inícios dos eventos. Em outra base, troque só `HORIZON`, `MIN_LEAD`, `PERSIST`, `COOLDOWN` e `FA_BUDGET` no `config.py`. Os testes em `tests/test_metrics.py` cobrem os casos de borda (alarme tardio, alarme na falha, cooldown que não esconde evento, threshold em percentil).

---

## 10. Os modelos, em ordem de complexidade — `models.py` e `lstm.py`

A ordem é proposital: cada modelo mais complexo só se justifica se superar o anterior. Todos passam pelo mesmo LOEO, pela mesma conversão em percentil e pela mesma política de alarme.

### 10.1 Modelo 1 — Regra z-score (sem treino)
- **O que é:** score = média dos 5 maiores |z1h| entre os sensores. "Quanto os sensores mais desviados estão longe do normal na última hora?"
- **Por que:** é o que um SCADA (*Supervisory Control and Data Acquisition*, sistema de supervisão da planta) faria com limites. Serve de **piso**: qualquer modelo de *machine learning* precisa superá-lo.
- **Configuração:** nenhuma; não usa rótulo nem treino.

### 10.2 Modelo 2 — Isolation Forest (sem rótulo)
- **O que é:** constrói 200 árvores que cortam os dados ao acaso. Pontos anômalos ficam isolados com poucos cortes; o score é "quão fácil é isolar este ponto".
- **Por que:** aprende só o que é **normal**, sem depender dos 5 eventos. Se cada falha é diferente, um detector de "fora do normal" tem mais chance que um classificador que tenta decorar falhas.
- **Configuração:** entradas `z1h`, `z6h`, `z24h` de cada sensor; `RobustScaler` e clip em ±10 fitados no treino normal do fold; 200 árvores, 512 amostras por árvore.

### 10.3 Modelo 3 — LightGBM (supervisionado)
- **O que é:** *gradient boosting* de árvores: cada árvore corrige os erros das anteriores. É o padrão de mercado para dados tabulares.
- **Por que:** se existir um padrão de pré-falha nas features, é o modelo com mais chance de encontrá-lo, e mostra quais sensores importam.
- **Configuração:** todas as 361 features + `n_lim`; árvores pequenas (8 folhas, mínimo 100 amostras por folha), 30% das colunas e 70% das linhas por árvore (para reduzir decoreba), `scale_pos_weight = 5` (cada positivo pesa 5×, favorecendo recall), 20 árvores (split auxiliar). Sem padronização: árvores não precisam dela.

### 10.3b Modelo 3b — LightGBM nas features agregadas (`lgbm_agg`)
- **O que é:** o mesmo LightGBM, mas nas features resumidas entre sensores (seção 7.3).
- **Por que (adicionado depois do 3):** o LightGBM completo não generalizou. A hipótese era que ele decorava **quais** sensores reagiram em cada evento; tirando a identidade do sensor, poderia generalizar melhor.

### 10.4 Modelo 4 — LSTM (deep learning, PyTorch)
- **O que é:** rede neural recorrente que lê uma sequência de 24h (144 passos de 10 min × 50 sensores) e devolve a probabilidade de falha nas próximas 24h. Aprende a dinâmica direto da série, sem features feitas à mão.
- **Por que:** era requisito do projeto comparar com deep learning, e é a forma de testar se existe um padrão temporal que as features não capturam.
- **Configuração:** 1 camada LSTM de 32 unidades + 1 camada linear; entrada = mediana de 10 min com `RobustScaler` do treino normal do fold, clip ±10, NaN → 0; perda BCE (*Binary Cross-Entropy*) com `pos_weight = 5`; otimizador Adam (*Adaptive Moment Estimation*), taxa 0,001, *weight decay* (regularização) 0,0001; cada época usa 1/3 das janelas; 26 épocas.
- **Expectativa registrada antes de rodar:** com 4 eventos por fold (≈ 576 linhas positivas, muito sobrepostas), o LSTM deveria ficar abaixo de um bom modelo simples. Se acontecesse, seria um achado (pouco dado para deep learning), não uma falha.

### 10.5 Ensemble OR
Alarme se **qualquer** de dois modelos disparar, cada um no seu threshold. Aumenta o recall e custa FA. O orçamento de 2 FA/semana vale para cada modelo isolado; o OR é reportado à parte.

### Fica de fora
Autoencoder LSTM, Transformers e TCN (*Temporal Convolutional Network*). Com 7 eventos, o ganho é improvável e o risco de sobreajuste é alto.

---

## 11. Resultados

### 11.1 OOF — eventos 1–5 (LOEO)

**PR-AUC por evento** (ao acaso ≈ taxa-base do bloco):

| Modelo | ev1 | ev2 | ev3 | ev4 | ev5 |
|---|---|---|---|---|---|
| taxa-base (acaso) | 0,073 | 0,062 | 0,061 | 0,052 | 0,058 |
| 1. Regra z-score | 0,094 | 0,049 | 0,127 | 0,035 | 0,195 |
| 2. Isolation Forest | 0,153 | 0,047 | 0,141 | 0,032 | **0,946** |
| 3. LightGBM | 0,045 | 0,045 | 0,048 | 0,045 | 0,040 |
| 3b. LightGBM agregado | 0,050 | 0,067 | 0,045 | 0,065 | 0,045 |
| 4. LSTM | 0,089 | 0,073 | 0,033 | 0,128 | 0,079 |

**Recall por evento e FA/semana nos dois pontos de operação:**

| Modelo | Orçamento: recall (FA/sem) | acaso | Recall: recall (FA/sem) | acaso | Lead mediano no ponto de recall |
|---|---|---|---|---|---|
| 1. Regra z-score | 2/5 (0,72) | 9% | 5/5 (6,03) | 56% | 24h |
| 2. Isolation Forest | **4/5 (1,98)** | 24% | 5/5 (6,30) | 58% | 24h |
| 3. LightGBM | 0/5 (0,09) | 1% | 5/5 (6,84) | 61% | 24h |
| 3b. LightGBM agregado | 2/5 (1,53) | 19% | 5/5 (7,02) | 62% | 24h |
| 4. LSTM | 3/5 (1,98) | 24% | 5/5 (5,0) | 50% | — |

Ensembles OR no OOF: IF OR z: 4/5 a 2,25 FA/sem no orçamento; **IF OR LSTM: 5/5 a 3,69 FA/sem** (acaso ≈ 40%).

**O que cada modelo acrescentou:**
- **Regra z-score:** sem treino, já separa os eventos fortes (3 e 5).
- **Isolation Forest:** melhora sobre a regra e é o único que reconhece bem o evento 5 (PR-AUC 0,95). Perde o evento 4 no orçamento.
- **LightGBM:** **não acrescentou nada.** PR-AUC ≈ 0,045 em todos os folds, *abaixo* do acaso: decorou os 4 eventos de treino e errou o quinto. O early stopping escolheu o mínimo de árvores, outro sinal de que mais treino só piorava. O agregado chega ao nível do acaso.
- **LSTM:** aprende um pouco e é **complementar**: no orçamento pega os eventos 1, 2 e 4 (os sutis, onde regra e IF ficam no acaso) e perde os fortes (3 e 5). A expectativa registrada se confirmou em parte: ficou abaixo do IF (não vale o custo com 4 eventos de treino), mas acima do LightGBM.
- **FA uniformes:** no ponto de recall, o IF gera 3 a 7 FA em **todas** as semanas do desenvolvimento. O regime rebaixado de maio não explica os FA.

### 11.2 Decisão (gravada antes do teste)
Regra definida antes: maior recall dentro do orçamento no OOF; empate → menor FA/semana.

| Modelo | k no orçamento | FA/sem |
|---|---|---|
| zrule | 2 | 0,72 |
| **iforest** | **4** | **1,98** |
| lgbm | 0 | 0,09 |
| lgbm_agg | 2 | 1,53 |
| lstm | 3 | 1,98 |

**Recomendado pelo OOF: Isolation Forest**, threshold de orçamento = percentil 83,5 (de recall = 44,1). Gravado em `models/decision.json`.

### 11.3 Teste — eventos 6 e 7 (uma única avaliação, 7,81 semanas normais)

| Modelo | Ponto | Recall | Lead (h) ev6 / ev7 | FA/semana | acaso |
|---|---|---|---|---|---|
| zrule | recall | 1/2 | — / 24,0 (ev6 tardio) | 5,6 | ≈ 54% |
| zrule | orçamento | 0/2 | — | — | — |
| **iforest ★** | recall | 2/2 | 3,8 / 24,0 | 6,4 | ≈ 58% |
| **iforest ★** | **orçamento** | **0/2** | — | — | — |
| lgbm | recall | 1/2 | — / 23,3 | 6,3 | ≈ 58% |
| lgbm | orçamento | 0/2 | — | — | — |
| lgbm_agg | recall | 2/2 | 5,7 / 24,0 | 6,8 | ≈ 61% |
| lgbm_agg | orçamento | 0/2 | — | — | — |
| lstm | recall | 0/2 | — | 0,0 | 0% |

Ensembles no teste: IF OR z e IF OR LSTM: 2/2 a 6,4 FA/sem no ponto de recall; **0/2 a 0,9 FA/sem no orçamento**.

**Leitura:**
- **No ponto de orçamento (o único aceitável para a operação), todos os modelos detectaram 0/2.**
- No ponto de recall, IF e `lgbm_agg` pegaram 2/2, mas com ≈ 6,5 FA/semana. A essa taxa, um alarme aleatório pega cada evento com ≈ 58% de chance, e os dois com ≈ 34%. Não dá para distinguir de sorte.
- A PR-AUC pontual do IF no teste (≈ 0,02) ficou **abaixo** da taxa-base (0,035).
- O LSTM no teste não disparou nem uma vez: a distribuição dos seus scores mudou entre desenvolvimento e teste, e o percentil 87,7 ficou alto demais. É o efeito de calibrar o percentil com scores do próprio treino (ver seção 13).

---

## 12. O modelo passou na validação? Pode ser usado no dia a dia?

### Critérios definidos antes de modelar
1. Recall por evento alto (~100%) no OOF;
2. com ≤ 2 FA/semana;
3. claramente acima do recall ao acaso;
4. confirmado no teste (eventos 6 e 7), sem ajuste posterior.

### Verificação critério a critério (modelo recomendado: Isolation Forest)
| Critério | Resultado | Passou? |
|---|---|---|
| Recall ~100% com ≤ 2 FA/semana no OOF | 4/5 a 1,98 FA/sem (5/5 só a 6,3 FA/sem) | ❌ |
| Acima do acaso no OOF | 4/5 vs 24% ao acaso. Se fosse sorte, 4 ou mais de 5 teria ≈ 1% de chance. **Mas** o threshold foi escolhido nesses mesmos 5 eventos e 5 modelos foram comparados, então esse número é otimista. | ⚠️ parcial |
| Confirmação no teste (ponto de orçamento) | 0/2 | ❌ |
| Confirmação no teste (ponto de recall) | 2/2 a 6,4 FA/sem, indistinguível do acaso (≈ 58% por evento) | ❌ |

### Veredito
**Não.** O pipeline está correto e validado (sem vazamento, com testes automatizados, teste intocado), mas **nenhum modelo atinge a meta e nenhum se confirmou no teste**. Colocar o IF em produção hoje significaria aceitar ≈ 2 FA por semana com detecção não comprovada, ou ≈ 6 FA por semana com detecção que um sorteio também teria.

**Uso possível, com ressalvas:** o score do IF (ou a regra z-score) pode servir como **painel auxiliar** de "quão fora do normal está a bomba", olhado por um operador, sem gerar alarme automático. É o que o EDA confirma: nos eventos com precursor forte (3 e 5), o desvio é visível dois dias antes.

### O que mudaria o veredito
- **Mais eventos de falha** (dezenas, não 5): é o fator principal.
- **Documentação dos sensores**, para escolher os que importam fisicamente e usar limites de engenharia.
- Saber se as falhas são do mesmo tipo (se não forem, talvez sejam vários problemas, cada um com seu precursor).

---

## 13. O que deu errado / o que surpreendeu

- **O supervisionado ficou abaixo do acaso** (LightGBM com PR-AUC ≈ 0,045 vs taxa-base ≈ 0,06). Sinal clássico de memorização: com 4 eventos de treino, o modelo aprende os detalhes desses 4 e não o que é comum a uma falha.
- **Eventos 1, 2 e 4 praticamente não têm precursor visível.** O sistema fica em |z| ≈ 1–2 até a falha. No evento 4, o sistema estava até mais calmo que o normal.
- **Nos eventos 3 e 5, o desvio aparece 40–48h antes e diminui até a falha.** Não é a rampa de degradação dos livros; um modelo de RUL não funcionaria.
- **Eventos do teste são curtos** (42 e 76 min). O IF os pegou no ponto de recall (3,8h e 24h de antecedência), mas sem se separar do acaso.
- **Percentil calculado com scores do próprio treino:** o modelo tende a dar scores mais baixos para dados que viu no treino. Isso desloca o percentil de dados novos: mais FA para o LightGBM no OOF (só chega a ≤ 2 FA/sem no percentil ≈ 100) e o efeito inverso no LSTM do teste (nenhum alarme).
- **Regime de `PS_19`–`PS_25` sem rótulo:** apareceu duas vezes, não coincide com falhas e não explica os FA, mas segue sem explicação.

---

## 14. Playbook: como reaplicar em outra base de dados

### 14.1 Antes de modelar (com a operação)
1. **Definição de falha:** o rótulo marca a quebra, a parada ou também a recuperação?
2. **Horizonte útil:** com quanta antecedência a manutenção consegue agir? (`HORIZON`)
3. **Antecedência mínima:** abaixo de quanto o alarme não serve? (`MIN_LEAD`)
4. **Falsos alarmes tolerados por semana.** (`FA_BUDGET`)
5. **Documentação dos sensores:** o que cada um mede, unidades, limites de engenharia.
6. **Quantos eventos existem?** Com menos de ~5, espere um resultado como o deste projeto. Com menos de ~20, desconfie de modelos supervisionados.
7. **Separar o teste por data agora**, antes de abrir os dados.

### 14.2 Passo a passo técnico
| Passo | O que fazer | Arquivo | Reaproveitar ou refazer? |
|---|---|---|---|
| 1 | Carregar os sensores em uma tabela larga, grade regular | `data.py: load_wide` | ajustar o padrão dos arquivos |
| 2 | Rodar as 13 análises do EDA (seção 5) | `01_eda.ipynb` | **refazer** (os resultados mudam) |
| 3 | Preencher `config.py` com as decisões do EDA | `config.py` | **refazer** |
| 4 | Limpeza causal (Hampel, flatline) e resample | `clean.py`, `data.py` | reaproveitar; recalibrar parâmetros |
| 5 | Rótulo com horizonte | `labels.py` | reaproveitar |
| 6 | Baseline móvel e features | `features.py` | reaproveitar o esqueleto; ajustar janelas |
| 7 | Períodos e LOEO com purge | `splits.py` | reaproveitar |
| 8 | Modelos em ordem: regra → IF → LightGBM → LSTM | `models.py`, `lstm.py` | reaproveitar |
| 9 | OOF, percentil, dois thresholds, recall ao acaso | `metrics.py`, `pipeline.py` | reaproveitar |
| 10 | Gravar a decisão, **depois** avaliar o teste uma vez | `05_evaluation.ipynb` | reaproveitar a ordem |
| 11 | `pytest tests/` | `tests/` | reaproveitar e manter verde |

### 14.3 O que recalibrar no `config.py`
| Parâmetro | Aqui | Como escolher em outra base |
|---|---|---|
| `DROP_SENSORS` | `15`, `50` | EDA 5.2 (missing) |
| `RESAMPLE` | 10 min | EDA 5.8 (memória) e horizonte |
| `WIN` | 1h / 6h / 24h | EDA 5.8 e 5.10 (antecedência dos precursores) |
| `BASELINE_BINS` | 7 dias | EDA 5.6 (velocidade da deriva) |
| `BASELINE_MIN_VALID` | 48h | duração das falhas longas |
| `RECOVERY` | 12h | EDA 5.12 |
| `HAMPEL_WIN`, `HAMPEL_K` | 11, 6σ | EDA 5.11 (tamanho do ruído) |
| `STUCK_MIN` | 30 min | EDA 5.4 (quantização) |
| `PURGE` | 48h | ≥ maior janela das features |
| `PERSIST` | 2 | duração dos eventos mais curtos |
| `HORIZON`, `MIN_LEAD`, `FA_BUDGET` | 24h, 1h, 2/sem | operação (14.1) |

### 14.4 Sinais de alerta (todos presentes neste projeto)
- menos de 5 eventos de treino;
- rótulo que mistura falha e recuperação;
- sensor que só existe em parte do período (`PS_50`);
- precursor diferente entre eventos (verificar com a AUC por evento, notebook 02);
- regime de operação não rotulado.

### 14.5 Checklist de validação (para não se enganar)
- [ ] O teste foi separado por data antes do EDA de precursores?
- [ ] Validação por blocos de tempo, nunca aleatória?
- [ ] Purge ≥ maior janela das features?
- [ ] Limites, scaler e modelo fitados dentro do fold?
- [ ] Nenhuma feature usa o futuro (teste automatizado)?
- [ ] Recall reportado como k/n eventos, ao lado do recall ao acaso?
- [ ] Threshold e modelo gravados antes de rodar o teste?
- [ ] Teste avaliado uma vez e reportado como saiu?

### 14.6 Reproduzir este projeto
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name pdm
pytest tests/
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # e depois 02, 03, 04, 05, em ordem
```

---

## 15. Próximos passos que fariam diferença
1. **Coletar mais eventos** (histórico mais longo ou outras bombas iguais). É o único passo que pode mudar o veredito.
2. **Documentação dos sensores**, para selecionar os fisicamente relevantes e usar limites de engenharia em vez de estatísticos.
3. **Detecção de anomalia por sensor** com limites de engenharia, explicável para o operador.
4. **Tratar o regime de `PS_19`–`PS_25`** explicitamente (entender o que é com a operação).
5. **Classificar as falhas por tipo**: se forem problemas diferentes, um modelo por tipo pode funcionar onde um modelo único não funciona.
6. Autoencoder LSTM, Transformers e TCN só depois de ter dezenas de eventos.
