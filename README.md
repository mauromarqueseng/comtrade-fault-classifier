# ⚡ Classificador Automático de Faltas em Subestações (138 kV) via COMTRADE

Pipeline ponta a ponta de **Engenharia de Proteção + Machine Learning Clássico** para leitura de oscilografias no padrão **IEEE C37.111 (COMTRADE)**, extração de grandezas elétricas fisicamente interpretáveis e classificação automática de distúrbios em sistemas de 138 kV (60 Hz).

> **Nota de confidencialidade:** Por sigilo corporativo, o treinamento e a validação utilizam exclusivamente um gerador sintético parametrizado com a física de subestações de 138 kV (componente CC, ruído de medição, desequilíbrio de carga e arco elétrico). O leitor e a interface interativa foram validados também com oscilografias reais no padrão COMTRADE.

---

## 1. Problema e Escopo

Em operações de subestações de alta tensão, a análise pós-falta de oscilografias costuma ser manual e demorada. Este projeto automatiza a triagem inicial em **5 classes**:

* **Operação Normal** (`normal`)
* **Falta Monofásica Fase-Terra** (`monofasica`)
* **Falta Bifásica Fase-Fase** (`bifasica`)
* **Falta Trifásica** (`trifasica`)
* **Falta de Alta Impedância / HIF** (`alta_impedancia`)

---

## 2. Arquitetura do Pipeline

1. **Ingestão COMTRADE Robusta (`src/preprocessing.py`):**
   * Leitura de pares `.cfg` / `.dat` com **sanitizador automático de cabeçalho** (trata vírgulas decimais, colunas extras e codificações legadas de diferentes fabricantes de IEDs).
   * **Mapeamento de canais** (`VA–VC`, `IA–IC`) e normalização automática de unidades (`V → kV`, `kA → A`).
   * **Gatilho automático por Corrente Sobreposta ($\Delta I = i[n] - i[n-N]$):** isola o início do distúrbio sem usar rótulos ou timestamps externos, recortando janelas fixas de 2 ciclos (pré-falta e pós-falta).
2. **Feature Engineering Elétrico (`src/features.py`):**
   * Extração de **23 features invariantes à fase afetada**, garantindo que o modelo aprenda a física da falta independentemente de ocorrer em A, B ou C:

| Domínio | Grandezas Extraídas | Papel na Classificação |
| :--- | :--- | :--- |
| **Tempo (RMS e CC)** | Razões ordenadas pós/pré de corrente e tensão (`max/med/min`) e deslocamento CC | Quantifica quantas fases sofreram sobrecorrente e afundamento |
| **Componentes Simétricas** | Transformada de Fortescue em 60 Hz ($I_2/I_1$, $I_0/I_1$, $I_0$, $V_2/V_1$, $V_0/V_1$, $I_1$, $V_1$) | Separa monofásica ($I_0$ e $I_2$ altos), bifásica ($I_2$ alto, $I_0 \approx 0$) e trifásica ($I_1$ alto, $I_2 \approx I_0 \approx 0$) |
| **Frequência (FFT)** | THD de corrente, variação pós/pré de THD e harmônicos 2º, 3º, 5º e 7º | Destaca a assinatura não linear do arco elétrico em faltas de alta impedância |
| **Tempo-Frequência (Wavelets)** | Razões de energia de alta frequência (`db4`, níveis `cD1` e `cD2`) | Captura transitórios e surtos de alta frequência invisíveis no RMS fundamental |

3. **Modelagem sem *Data Leakage* (`src/train.py`):**
   * Split estratificado **80% treino (400 eventos) / 20% teste intocado (100 eventos)**.
   * Validação cruzada estratificada **5-Fold** usando `Pipeline` (escalonamento ajustado isoladamente por fold) e métrica **F1-Macro**.
4. **Auditoria e Explicabilidade (`src/evaluate.py`):**
   * Avaliação no conjunto de teste inédito, Matriz de Confusão e decomposição de decisões via **SHAP values**.
5. **Interface Interativa (`app/streamlit_app.py`):**
   * Aplicação web em Streamlit para inspeção de exemplos ou upload de arquivos `.cfg` + `.dat` com mapeador de canais de relé, visualização das janelas pré/pós-falta e painel de confiança.

---

## 3. Resultados e Interpretabilidade Física

### Detector Automático de Gatilho ($\Delta I$) — 500 oscilografias
* **Operação Normal:** `0,0%` de alarmes falsos.
* **Faltas (Monofásica, Bifásica, Trifásica e Alta Impedância):** `100,0%` de detecção, com erro temporal médio entre `0,16 ms` e `0,54 ms`.

### Comparação de Modelos (Validação Cruzada 5-Fold | F1-Macro)

| Modelo | F1-Macro (CV 5-Fold) | Desvio Padrão |
| :--- | :---: | :---: |
| **Random Forest** *(Campeão)* | **1.0000** | ± 0.0000 |
| Regressão Logística (Baseline) | 1.0000 | ± 0.0000 |
| XGBoost | 0.9975 | ± 0.0050 |

No conjunto de teste inédito (100 oscilografias), o **Random Forest** atingiu **F1-Macro = 1.0000**.

![Matriz de Confusão](reports/figures/matriz_confusao.png)

### Auditoria por SHAP Values

A análise SHAP confirma que o modelo toma decisões alinhadas à engenharia de proteção:
* **Alta Impedância:** guiada por 5º e 3º harmônicos (`h5_i_max_ratio`, `h3_i_max_ratio`).
* **Bifásica:** guiada por corrente da 2ª fase (`i_ratio_med`) e sequência negativa ($I_2/I_1$, $V_2/V_1$).
* **Monofásica:** guiada por sequência zero (`i0_pos_rms`, `v0_v1_ratio`).
* **Trifásica:** guiada por surto transitório, corrente na menor fase (`i_ratio_min`) e afundamento na maior tensão (`v_ratio_max`).

![Importância SHAP por Classe](reports/figures/shap_importancia_por_classe.png)

---

## 4. Estrutura do Projeto

```text
comtrade-fault-classifier/
├── app/
│   └── streamlit_app.py         # Interface interativa de diagnóstico COMTRADE
├── data/
│   ├── raw/                     # Oscilografias .cfg/.dat geradas localmente (ignoradas no Git)
│   └── processed/               # Features e splits .parquet (ignorados no Git)
├── models/                      # Modelo serializado .joblib (ignorado no Git)
├── notebooks/
│   ├── 01_inspecao_oscilografia.ipynb
│   └── 02_exploracao_features.ipynb
├── reports/
│   └── figures/                 # Gráficos de auditoria (Matriz de Confusão e SHAP)
├── src/
│   ├── data_gen.py              # Gerador físico de oscilografias COMTRADE 138 kV
│   ├── preprocessing.py         # Leitor COMTRADE, sanitizador .cfg, mapeador e gatilho ΔI
│   ├── features.py              # Extração das 23 features (RMS, Fortescue, FFT, Wavelet)
│   ├── train.py                 # Split estratificado, CV 5-Fold e serialização do modelo
│   └── evaluate.py              # Avaliação no teste inédito e SHAP values
├── test/
│   └── test_features.py         # Testes unitários (Fortescue, integridade e inferência ponta a ponta)
├── pyproject.toml               # Dependências e configuração do projeto (uv)
└── uv.lock                      # Lockfile determinístico
```

---

## 5. Como Reproduzir o Projeto Localmente

O projeto utiliza **[`uv`](https://docs.astral.sh/uv/)** para gerenciamento determinístico de ambiente (Python 3.11).

```bash
# 1. Clonar o repositório e instalar o ambiente exato
git clone [https://github.com/mauromarqueseng/comtrade-fault-classifier.git](https://github.com/mauromarqueseng/comtrade-fault-classifier.git)
cd comtrade-fault-classifier
uv sync

# 2. Gerar as 500 oscilografias COMTRADE (seed=42, reprodutível)
uv run python src/data_gen.py

# 3. Extrair as 23 features elétricas
uv run python -m src.features

# 4. Treinar e avaliar o modelo (gera métricas e gráficos SHAP)
uv run python -m src.train
uv run python -m src.evaluate

# 5. Executar os testes unitários
uv run python -m pytest -v

# 6. Iniciar a interface web interativa
uv run streamlit run app/streamlit_app.py
```

---

## 6. Limitações Conhecidas e Próximos Passos (v2)

O F1-Macro de `1.0000` reflete o alto poder discriminativo das features físicas sobre uma base sintética controlada. Para aproximar ainda mais o classificador de cenários extremos de campo, as evoluções mapeadas são:

* Incluir fenômenos confundidores na simulação e no treino: **saturação de TC**, **corrente de energização (*inrush*) de transformadores** e **manobra de bancos de capacitores**.
* Adicionar classificação de **falta bifásica-terra (2F-T)** e **seleção automática das fases envolvidas** (`AG`, `BG`, `CG`, `AB`, etc.).
* Suporte a oscilografias com **múltiplas taxas de amostragem** no mesmo `.cfg` e calibração de limiar para casos de pré-falta com carga próxima de zero (linha em vazio).