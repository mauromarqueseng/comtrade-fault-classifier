from pathlib import Path
import numpy as np
import pandas as pd
import pywt

from src.preprocessing import carregar_comtrade, detectar_e_janelar

FASES_I = ("IA", "IB", "IC")
FASES_V = ("VA", "VB", "VC")
OPERADOR_A = np.exp(1j * 2 * np.pi / 3)  # Operador de Fortescue (1 ∠ 120°)
EPS = 1e-9


def _rms(sinal: np.ndarray) -> float:
    """Calcula o valor eficaz (RMS) de uma janela de sinal."""
    return float(np.sqrt(np.mean(sinal**2)))


def _fasor_fundamental(sinal: np.ndarray, ciclos: int) -> complex:
    """Extrai o fasor complexo RMS de 60 Hz via FFT na janela de ciclos inteiros."""
    n = len(sinal)
    espectro = np.fft.rfft(sinal)
    return complex(espectro[ciclos] * (np.sqrt(2.0) / n))


def _componentes_simetricas(
    fa: complex, fb: complex, fc: complex
) -> tuple[float, float, float]:
    """Aplica a transformada de Fortescue e retorna magnitudes RMS (seq. 0, 1, 2)."""
    a = OPERADOR_A
    a2 = a * a
    seq0 = abs((fa + fb + fc) / 3.0)
    seq1 = abs((fa + a * fb + a2 * fc) / 3.0)
    seq2 = abs((fa + a2 * fb + a * fc) / 3.0)
    return float(seq0), float(seq1), float(seq2)


def _metricas_fft_corrente(sinal: np.ndarray, ciclos: int) -> dict[str, float]:
    """Calcula THD (%) e razões dos harmônicos 2º, 3º, 5º e 7º em relação ao 60 Hz."""
    n = len(sinal)
    mags = np.abs(np.fft.rfft(sinal)) * (np.sqrt(2.0) / n)
    f1 = max(float(mags[ciclos]), EPS)

    # Harmônicos do 2º ao 11º (bins = h * ciclos)
    harmonicos_rms = [float(mags[h * ciclos]) for h in range(2, 12)]
    thd_pct = (np.sqrt(np.sum(np.square(harmonicos_rms))) / f1) * 100.0

    return {
        "thd": float(thd_pct),
        "h2": float(mags[2 * ciclos] / f1),
        "h3": float(mags[3 * ciclos] / f1),
        "h5": float(mags[5 * ciclos] / f1),
        "h7": float(mags[7 * ciclos] / f1),
    }


def _energias_wavelet(sinal: np.ndarray) -> tuple[float, float, float]:
    """Decompõe o sinal com Wavelet Daubechies 4 (db4) e retorna energias cD1, cD2 e normalizada."""
    _, cd2, cd1 = pywt.wavedec(sinal, "db4", level=2)
    e_d1 = float(np.sum(cd1**2))
    e_d2 = float(np.sum(cd2**2))
    e_total = max(float(np.sum(sinal**2)), EPS)
    return e_d1, e_d2, e_d1 / e_total


def extrair_features_evento(janelas: dict) -> dict[str, float]:
    """Extrai as 19 features elétricas a partir das janelas pré e pós-falta."""
    pre = janelas["pre"]
    pos = janelas["pos"]
    n_ciclo = janelas["n_ciclo"]
    ciclos = int(round(len(pos["IA"]) / n_ciclo))

    # --- 1. Domínio do Tempo (RMS ordenados e componente CC) ---
    i_ratios = sorted(
        [_rms(pos[f]) / max(_rms(pre[f]), EPS) for f in FASES_I],
        reverse=True,
    )
    v_ratios = sorted([_rms(pos[f]) / max(_rms(pre[f]), EPS) for f in FASES_V])
    i_dc_ratios = [
        abs(float(np.mean(pos[f]))) / max(_rms(pos[f]), EPS) for f in FASES_I
    ]

    # --- 2. Componentes Simétricas (60 Hz) ---
    i_fas_pre = [_fasor_fundamental(pre[f], ciclos) for f in FASES_I]
    i_fas_pos = [_fasor_fundamental(pos[f], ciclos) for f in FASES_I]
    v_fas_pre = [_fasor_fundamental(pre[f], ciclos) for f in FASES_V]
    v_fas_pos = [_fasor_fundamental(pos[f], ciclos) for f in FASES_V]

    _, i1_pre, _ = _componentes_simetricas(*i_fas_pre)
    i0_pos, i1_pos, i2_pos = _componentes_simetricas(*i_fas_pos)
    _, v1_pre, _ = _componentes_simetricas(*v_fas_pre)
    v0_pos, v1_pos, v2_pos = _componentes_simetricas(*v_fas_pos)

    # --- 3. Domínio da Frequência (FFT - Harmônicos e THD) ---
    fft_pre = [_metricas_fft_corrente(pre[f], ciclos) for f in FASES_I]
    fft_pos = [_metricas_fft_corrente(pos[f], ciclos) for f in FASES_I]

    thd_max_pos = max(m["thd"] for m in fft_pos)
    thd_delta_max = max(p["thd"] - pr["thd"] for p, pr in zip(fft_pos, fft_pre))

    # --- 4. Domínio Tempo-Frequência (Wavelet db4) ---
    wav_d1_ratios, wav_d2_ratios, wav_d1_norms = [], [], []
    for f in FASES_I:
        e1_pre, e2_pre, _ = _energias_wavelet(pre[f])
        e1_pos, e2_pos, e1_norm = _energias_wavelet(pos[f])
        wav_d1_ratios.append(e1_pos / max(e1_pre, EPS))
        wav_d2_ratios.append(e2_pos / max(e2_pre, EPS))
        wav_d1_norms.append(e1_norm)

    return {
        # Tempo / RMS
        "i_ratio_max": i_ratios[0],
        "i_ratio_med": i_ratios[1],
        "i_ratio_min": i_ratios[2],
        "v_ratio_min": v_ratios[0],
        "v_ratio_med": v_ratios[1],
        "v_ratio_max": v_ratios[2],
        "i_dc_ratio_max": max(i_dc_ratios),
        # Componentes Simétricas
        "i1_ratio_pos_pre": i1_pos / max(i1_pre, EPS),
        "i2_i1_ratio": i2_pos / max(i1_pos, EPS),
        "i0_i1_ratio": i0_pos / max(i1_pos, EPS),
        "i0_pos_rms": i0_pos,
        "v1_ratio_pos_pre": v1_pos / max(v1_pre, EPS),
        "v2_v1_ratio": v2_pos / max(v1_pos, EPS),
        "v0_v1_ratio": v0_pos / max(v1_pos, EPS),
        # Frequência (FFT)
        "thd_i_max_pos": thd_max_pos,
        "thd_i_delta_max": thd_delta_max,
        "h2_i_max_ratio": max(m["h2"] for m in fft_pos),
        "h3_i_max_ratio": max(m["h3"] for m in fft_pos),
        "h5_i_max_ratio": max(m["h5"] for m in fft_pos),
        "h7_i_max_ratio": max(m["h7"] for m in fft_pos),
        # Wavelets (db4)
        "wav_d1_energy_ratio_max": max(wav_d1_ratios),
        "wav_d2_energy_ratio_max": max(wav_d2_ratios),
        "wav_d1_norm_max": max(wav_d1_norms),
    }


def construir_dataset_features(
    caminho_meta: Path = Path("data/raw/metadata.csv"),
    caminho_saida: Path = Path("data/processed/features.parquet"),
) -> pd.DataFrame:
    """Processa todas as oscilografias do catálogo e salva a tabela de features."""
    df_meta = pd.read_csv(caminho_meta)
    linhas = []

    for _, row in df_meta.iterrows():
        osc = carregar_comtrade(row["arquivo_cfg"])
        janelas = detectar_e_janelar(osc)
        feats = extrair_features_evento(janelas)
        linhas.append(
            {
                "evento_id": row["evento_id"],
                "classe": row["classe"],
                **feats,
            }
        )

    df_features = pd.DataFrame(linhas)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(caminho_saida, index=False)
    return df_features


if __name__ == "__main__":
    print("Extraindo features elétricas das 500 oscilografias...")
    df = construir_dataset_features()
    print(
        f"Dataset salvo em: data/processed/features.parquet ({df.shape[0]} linhas x {df.shape[1]} colunas)"
    )

    # Mostra a média das 6 features-chave por classe para conferência física
    colunas_chave = [
        "i_ratio_max",
        "v_ratio_min",
        "i2_i1_ratio",
        "i0_i1_ratio",
        "thd_i_delta_max",
        "wav_d1_energy_ratio_max",
    ]
    print("\n--- Média das Features-Chave por Classe (Validação Física) ---")
    resumo = df.groupby("classe", sort=False)[colunas_chave].mean().round(2)
    print(resumo.to_string())
