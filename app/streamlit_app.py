import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Garante que o Python encontre a pasta 'src' mesmo rodando de dentro de 'app/'
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.features import extrair_features_evento
from src.preprocessing import (
    CANAIS_PADRAO,
    Oscilografia,
    carregar_comtrade,
    detectar_e_janelar,
    padronizar_canais,
    sugerir_mapeamento_canais,
)

CAMINHO_MODELO = RAIZ / "models" / "classificador_faltas.joblib"
PASTA_RAW = RAIZ / "data" / "raw"

NOMES_BONITOS = {
    "normal": "Operação Normal",
    "monofasica": "Falta Monofásica (Fase-Terra)",
    "bifasica": "Falta Bifásica (Fase-Fase)",
    "trifasica": "Falta Trifásica",
    "alta_impedancia": "Falta de Alta Impedância (HIF)",
}

st.set_page_config(
    page_title="Classificador de Faltas COMTRADE — 138 kV",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def carregar_artefato():
    """Carrega o modelo treinado uma única vez na memória."""
    return joblib.load(CAMINHO_MODELO)


def plotar_oscilografia(osc: Oscilografia, janelas: dict):
    """Plota tensões e correntes destacando o gatilho e as janelas pré/pós-falta."""
    tempo_ms = osc.tempo * 1000.0
    dur_janela_ms = (len(janelas["pre"]["IA"]) / osc.fs) * 1000.0

    if janelas["falta_detectada"] and janelas["idx_det"] is not None:
        idx_pos = min(
            janelas["idx_det"] + (janelas["n_ciclo"] // 4),
            len(osc.tempo) - len(janelas["pos"]["IA"]),
        )
    else:
        idx_pos = min(
            6 * janelas["n_ciclo"], len(osc.tempo) - len(janelas["pos"]["IA"])
        )
    t_pos_inicio_ms = osc.tempo[idx_pos] * 1000.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)

    cores = {"A": "#d62728", "B": "#ff7f0e", "C": "#1f77b4"}
    for fase in ("A", "B", "C"):
        ax1.plot(
            tempo_ms,
            osc.sinais[f"V{fase}"],
            label=f"V{fase}",
            color=cores[fase],
            lw=1.3,
        )
        ax2.plot(
            tempo_ms,
            osc.sinais[f"I{fase}"],
            label=f"I{fase}",
            color=cores[fase],
            lw=1.3,
        )

    for ax in (ax1, ax2):
        ax.axvspan(0, dur_janela_ms, color="gray", alpha=0.14, label="Janela Pré-falta")
        ax.axvspan(
            t_pos_inicio_ms,
            t_pos_inicio_ms + dur_janela_ms,
            color="gold",
            alpha=0.20,
            label="Janela Pós-falta",
        )
        if janelas["t_det_ms"] is not None:
            ax.axvline(
                janelas["t_det_ms"],
                color="black",
                linestyle="--",
                lw=1.2,
                label=f"Gatilho ΔI ({janelas['t_det_ms']:.1f} ms)",
            )
        ax.grid(True, alpha=0.3)

    un_v = osc.unidades.get("VA") or "kV"
    un_i = osc.unidades.get("IA") or "A"
    ax1.set_title("Oscilografia — Formas de Onda e Janelas de Análise")
    ax1.set_ylabel(f"Tensão ({un_v})")
    ax1.legend(loc="upper right", ncol=3, fontsize=8)

    ax2.set_xlabel("Tempo (ms)")
    ax2.set_ylabel(f"Corrente ({un_i})")
    ax2.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    return fig


def main():
    st.title("⚡ Classificador Automático de Faltas em Subestações (138 kV)")
    st.caption(
        "Pipeline de Proteção + Machine Learning: leitura COMTRADE (IEEE C37.111), "
        "gatilho por corrente sobreposta (ΔI), Componentes Simétricas, FFT e Wavelets (db4)."
    )

    if not CAMINHO_MODELO.exists():
        st.error(
            "Modelo não encontrado. Execute `uv run python -m src.train` no terminal."
        )
        st.stop()

    artefato = carregar_artefato()
    modelo = artefato["modelo"]
    le = artefato["label_encoder"]
    feature_cols = artefato["feature_cols"]

    # --- Barra Lateral: Seleção da Oscilografia ---
    st.sidebar.header("Entrada de Oscilografia")
    modo = st.sidebar.radio(
        "Origem do arquivo COMTRADE:",
        ["Usar exemplo da base gerada", "Fazer upload (.cfg + .dat)"],
    )

    osc_bruta = None
    nome_origem = ""

    if modo == "Usar exemplo da base gerada":
        arquivos_cfg = sorted(PASTA_RAW.glob("*.cfg"))
        if not arquivos_cfg:
            st.warning(
                "Nenhum arquivo .cfg encontrado em `data/raw`. Rode `src/data_gen.py`."
            )
            st.stop()

        opcoes = [arq.stem for arq in arquivos_cfg]
        escolhido = st.sidebar.selectbox("Selecione o evento:", opcoes, index=0)
        osc_bruta = carregar_comtrade(PASTA_RAW / f"{escolhido}.cfg")
        nome_origem = escolhido
    else:
        up_cfg = st.sidebar.file_uploader(
            "Arquivo de configuração (.cfg)", type=["cfg"]
        )
        up_dat = st.sidebar.file_uploader("Arquivo de dados (.dat)", type=["dat"])
        if up_cfg is not None and up_dat is not None:
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    cfg_tmp = Path(tmp_dir) / "evento.cfg"
                    dat_tmp = Path(tmp_dir) / "evento.dat"
                    cfg_tmp.write_bytes(up_cfg.getvalue())
                    dat_tmp.write_bytes(up_dat.getvalue())
                    osc_bruta = carregar_comtrade(cfg_tmp)
                    nome_origem = up_cfg.name
            except Exception as erro:
                st.error(f"Não foi possível ler o arquivo COMTRADE: {erro}")
                st.stop()
        else:
            st.info(
                "Envie os dois arquivos do par COMTRADE (`.cfg` e `.dat`) na barra lateral."
            )
            st.stop()

    # --- Mapeamento de Canais (suporta qualquer padrão de relé/IED) ---
    sugestao = sugerir_mapeamento_canais(osc_bruta)
    canais_disponiveis = list(osc_bruta.sinais.keys())
    faltando_auto = any(sugestao[c] is None for c in CANAIS_PADRAO)

    mapa_escolhido: dict[str, str] = {}
    with st.sidebar.expander(
        "Mapeamento de Canais do Relé",
        expanded=(modo != "Usar exemplo da base gerada" or faltando_auto),
    ):
        st.caption(
            f"Detectados {len(canais_disponiveis)} canais analógicos "
            f"({osc_bruta.fs:.0f} Hz | {osc_bruta.freq:.0f} Hz)."
        )
        opcoes_select = ["(Selecione...)"] + canais_disponiveis
        for alvo in CANAIS_PADRAO:
            sug = sugestao[alvo]
            idx_inicial = opcoes_select.index(sug) if sug in opcoes_select else 0
            escolha = st.selectbox(
                f"Canal {alvo}:",
                options=opcoes_select,
                index=idx_inicial,
                key=f"map_{nome_origem}_{alvo}",
            )
            if escolha != "(Selecione...)":
                mapa_escolhido[alvo] = escolha

    if len(mapa_escolhido) < len(CANAIS_PADRAO):
        st.warning(
            "Alguns canais não têm o nome padrão (`VA, VB, VC, IA, IB, IC`). "
            "Associe os 6 canais em **Mapeamento de Canais do Relé** na barra lateral esquerda."
        )
        st.write("**Canais encontrados no seu arquivo `.cfg`:**", canais_disponiveis)
        st.stop()

    osc = padronizar_canais(osc_bruta, mapa_escolhido)

    # --- Execução do Pipeline de Diagnóstico ---
    try:
        janelas = detectar_e_janelar(osc)
        feats = extrair_features_evento(janelas)
    except Exception as erro:
        st.error(f"Erro ao processar os sinais da oscilografia: {erro}")
        st.stop()

    X_novo = pd.DataFrame([feats])[feature_cols]
    probas = modelo.predict_proba(X_novo)[0]
    idx_pred = int(np.argmax(probas))
    classe_pred = le.inverse_transform([idx_pred])[0]
    confianca_pct = float(probas[idx_pred] * 100.0)

    # --- Painel de Resultado Principal ---
    st.subheader(f"Diagnóstico — `{nome_origem}`")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Classificação Predita", NOMES_BONITOS.get(classe_pred, classe_pred))
    col2.metric("Confiança do Modelo", f"{confianca_pct:.1f}%")
    gatilho_txt = (
        f"{janelas['t_det_ms']:.2f} ms"
        if janelas["t_det_ms"] is not None
        else "Sem distúrbio"
    )
    col3.metric("Gatilho (ΔI)", gatilho_txt)
    col4.metric("Amostragem", f"{osc.fs:.0f} Hz")

    st.divider()

    # --- Gráfico das Formas de Onda + Probabilidades ---
    esq, dir_ = st.columns([2.2, 1])

    with esq:
        fig = plotar_oscilografia(osc, janelas)
        st.pyplot(fig)
        plt.close(fig)

    with dir_:
        st.markdown("**Probabilidade por Classe (%)**")
        df_prob = pd.DataFrame(
            {"Probabilidade (%)": np.round(probas * 100.0, 2)},
            index=[NOMES_BONITOS.get(c, c) for c in le.classes_],
        ).sort_values("Probabilidade (%)", ascending=False)
        st.bar_chart(df_prob)

        st.markdown("**Indicadores Elétricos Principais**")
        st.write(f"- **Razão I máx (pós/pré):** `{feats['i_ratio_max']:.2f}x`")
        st.write(f"- **Razão V mín (pós/pré):** `{feats['v_ratio_min']:.2f} pu`")
        st.write(f"- **Seq. Negativa (I₂/I₁):** `{feats['i2_i1_ratio']:.2f}`")
        st.write(f"- **Seq. Zero (I₀/I₁):** `{feats['i0_i1_ratio']:.2f}`")
        st.write(f"- **Aumento de THD (I):** `{feats['thd_i_delta_max']:.2f} p.p.`")
        st.write(
            f"- **Energia Wavelet cD1:** `{feats['wav_d1_energy_ratio_max']:.1f}x`"
        )

    with st.expander("Ver todas as 23 features elétricas extraídas"):
        df_feats = pd.DataFrame(
            {
                "Feature": list(feats.keys()),
                "Valor": [round(v, 4) for v in feats.values()],
            }
        )
        st.dataframe(df_feats, hide_index=True)


if __name__ == "__main__":
    main()
