from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from comtrade import Comtrade


@dataclass
class Oscilografia:
    """Estrutura organizada para guardar os dados lidos de um arquivo COMTRADE."""

    tempo: np.ndarray
    fs: float
    freq: float
    sinais: dict[str, np.ndarray]


def carregar_comtrade(caminho_cfg: str | Path) -> Oscilografia:
    """Lê um arquivo COMTRADE (.cfg + .dat) e organiza os 6 canais por nome."""
    rec = Comtrade()
    rec.load(str(caminho_cfg))

    tempo = np.asarray(rec.time, dtype=float)
    dt = float(np.median(np.diff(tempo)))
    fs = float(round(1.0 / dt))
    freq = float(rec.frequency)

    # Mapeia cada canal pelo nome (ex: 'VA', 'IA') para não depender da ordem fixa
    sinais = {
        nome.strip().upper(): np.asarray(rec.analog[idx], dtype=float)
        for idx, nome in enumerate(rec.analog_channel_ids)
    }

    return Oscilografia(tempo=tempo, fs=fs, freq=freq, sinais=sinais)


def detectar_e_janelar(osc: Oscilografia, ciclos_janela: int = 2) -> dict:
    """
    Detecta o início do distúrbio usando corrente sobreposta (Delta I = i[n] - i[n-N])
    e recorta janelas fixas de pré-falta e pós-falta.
    """
    n_ciclo = int(round(osc.fs / osc.freq))  # 64 amostras por ciclo (60 Hz)
    n_janela = ciclos_janela * n_ciclo  # 128 amostras (2 ciclos)
    n_total = len(osc.tempo)
    meio_ciclo = n_ciclo // 2  # 32 amostras

    # 1. Corrente sobreposta (cancela regime permanente e isola a mudança da falta)
    di_a = osc.sinais["IA"][n_ciclo:] - osc.sinais["IA"][:-n_ciclo]
    di_b = osc.sinais["IB"][n_ciclo:] - osc.sinais["IB"][:-n_ciclo]
    di_c = osc.sinais["IC"][n_ciclo:] - osc.sinais["IC"][:-n_ciclo]
    delta_mag2 = di_a**2 + di_b**2 + di_c**2

    # 2. RMS móvel em janela deslizante de meio ciclo (suaviza ruído pontual)
    kernel = np.ones(meio_ciclo) / meio_ciclo
    delta_rms = np.sqrt(np.maximum(np.convolve(delta_mag2, kernel, mode="valid"), 0.0))

    # 3. Calibra o nível de ruído usando o próprio período pré-falta (ciclo 1 ao 2)
    ruido_base = float(np.mean(delta_rms[:meio_ciclo]))
    limiar = max(1.9 * ruido_base, 15.0)

    # 4. Procura o primeiro instante após o ciclo 2 em que Delta I cruza o limiar
    cruzamentos = np.where(delta_rms[meio_ciclo:] > limiar)[0]

    if len(cruzamentos) > 0:
        falta_detectada = True
        j_det = int(cruzamentos[0] + meio_ciclo)
        # Converte o índice da janela deslizante de volta para o índice original
        idx_det = n_ciclo + j_det + meio_ciclo - 1
        t_det_ms = float(osc.tempo[idx_det] * 1000.0)
        # Avança 1/4 de ciclo após o gatilho para garantir a janela 100% dentro da falta
        idx_pos_inicio = min(idx_det + (n_ciclo // 4), n_total - n_janela)
    else:
        falta_detectada = False
        idx_det = None
        t_det_ms = None
        # Sem distúrbio: usa janela padrão a partir do ciclo 6
        idx_pos_inicio = min(6 * n_ciclo, n_total - n_janela)

    # 5. Recorta os 6 canais nas duas janelas (sempre com 128 amostras cada)
    pre = {canal: valores[:n_janela] for canal, valores in osc.sinais.items()}
    pos = {
        canal: valores[idx_pos_inicio : idx_pos_inicio + n_janela]
        for canal, valores in osc.sinais.items()
    }

    return {
        "pre": pre,
        "pos": pos,
        "falta_detectada": falta_detectada,
        "idx_det": idx_det,
        "t_det_ms": t_det_ms,
        "fs": osc.fs,
        "freq": osc.freq,
        "n_ciclo": n_ciclo,
    }


if __name__ == "__main__":
    # Validação automática nas 500 oscilografias geradas na Fase 2
    df_meta = pd.read_csv("data/raw/metadata.csv")
    resultados = []

    print("Testando o detector de janela (Delta I) nas 500 oscilografias...")
    for _, linha in df_meta.iterrows():
        osc = carregar_comtrade(linha["arquivo_cfg"])
        jan = detectar_e_janelar(osc)

        erro_ms = None
        if pd.notna(linha["t_falta_ms"]) and jan["t_det_ms"] is not None:
            erro_ms = abs(jan["t_det_ms"] - float(linha["t_falta_ms"]))

        resultados.append(
            {
                "classe": linha["classe"],
                "detectada": jan["falta_detectada"],
                "erro_ms": erro_ms,
            }
        )

    df_res = pd.DataFrame(resultados)
    print("\n--- Desempenho do Detector de Gatilho (sem olhar o gabarito) ---")
    for classe, grupo in df_res.groupby("classe", sort=False):
        taxa = grupo["detectada"].mean() * 100
        erro_medio = grupo["erro_ms"].mean()
        erro_str = f"{erro_medio:.2f} ms" if pd.notna(erro_medio) else "N/A"
        print(
            f" {classe:16s} | gatilho acionado: {taxa:5.1f}% | erro médio tempo: {erro_str}"
        )
