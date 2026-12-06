from dataclasses import dataclass, field
from pathlib import Path
import re
import tempfile
import numpy as np
import pandas as pd
from comtrade import Comtrade

CANAIS_PADRAO = ("VA", "VB", "VC", "IA", "IB", "IC")


@dataclass
class Oscilografia:
    """Estrutura organizada para guardar os dados lidos de um arquivo COMTRADE."""

    tempo: np.ndarray
    fs: float
    freq: float
    sinais: dict[str, np.ndarray]
    unidades: dict[str, str] = field(default_factory=dict)
    fases: dict[str, str] = field(default_factory=dict)


def _limpar_linha_dois_campos(linha: str) -> str:
    """Normaliza linhas do .cfg que exigem exatamente 2 valores separados por vírgula."""
    limpa = linha.strip().rstrip(",").strip()
    partes = [p.strip() for p in limpa.split(",")]
    if len(partes) == 2:
        return f"{partes[0]},{partes[1]}"
    # Vírgula decimal no horário (ex: 01/01/2025,12:00:00,123456)
    if len(partes) == 3 and ":" in partes[1]:
        return f"{partes[0]},{partes[1]}.{partes[2]}"
    # Vírgula decimal na taxa de amostragem (ex: 3840,00,768)
    if len(partes) == 3 and all(p.isdigit() for p in partes):
        return f"{partes[0]}.{partes[1]},{partes[2]}"
    # Fallback: mantém apenas os 2 primeiros campos
    if len(partes) > 2:
        return f"{partes[0]},{partes[1]}"
    return limpa


def _sanitizar_cfg_texto(texto: str) -> str:
    """Corrige inconsistências comuns de fabricantes em arquivos .cfg antes do parse."""
    linhas = [ln.strip() for ln in texto.lstrip("\ufeff").splitlines() if ln.strip()]
    if len(linhas) < 8:
        return "\n".join(linhas) + "\n"

    # Linha 0: station_name, rec_dev_id[, rev_year] (remove vírgulas extras no nome)
    p0 = [p.strip() for p in linhas[0].rstrip(",").split(",")]
    if len(p0) > 3:
        linhas[0] = f"{' '.join(p0[:-2])},{p0[-2]},{p0[-1]}"
    else:
        linhas[0] = ",".join(p0)

    # Linha 1: TT, ##A, ##D
    linhas[1] = linhas[1].rstrip(",")
    try:
        total_canais = int(linhas[1].split(",")[0].strip())
    except ValueError:
        return "\n".join(linhas) + "\n"

    idx = 2 + total_canais
    if idx + 1 >= len(linhas):
        return "\n".join(linhas) + "\n"

    # Frequência da rede (ex: 60,0 -> 60.0) e quantidade de taxas (nrates)
    linhas[idx] = linhas[idx].rstrip(",").replace(",", ".")
    linhas[idx + 1] = linhas[idx + 1].rstrip(",")
    try:
        nrates = int(float(linhas[idx + 1].split(",")[0].strip()))
    except ValueError:
        nrates = 1
    qtd_taxas = max(nrates, 1)

    # Linhas de taxa de amostragem (samp, endsamp)
    for k in range(qtd_taxas):
        pos_taxa = idx + 2 + k
        if pos_taxa < len(linhas):
            linhas[pos_taxa] = _limpar_linha_dois_campos(linhas[pos_taxa])

    # Linhas de data/hora de início e gatilho
    idx_ts = idx + 2 + qtd_taxas
    for offset in (0, 1):
        if idx_ts + offset < len(linhas):
            linhas[idx_ts + offset] = _limpar_linha_dois_campos(linhas[idx_ts + offset])

    # Tipo de arquivo (ASCII / BINARY / etc.) e multiplicador de tempo
    if idx_ts + 2 < len(linhas):
        linhas[idx_ts + 2] = linhas[idx_ts + 2].rstrip(",").strip()
    if idx_ts + 3 < len(linhas):
        linhas[idx_ts + 3] = linhas[idx_ts + 3].rstrip(",").replace(",", ".")

    # Linhas extras do padrão COMTRADE 2013 (time_code/local_code e tmq_code/leapsec)
    for offset in (4, 5):
        if idx_ts + offset < len(linhas):
            linhas[idx_ts + offset] = _limpar_linha_dois_campos(linhas[idx_ts + offset])

    return "\n".join(linhas) + "\n"


def carregar_comtrade(caminho_cfg: str | Path) -> Oscilografia:
    """Lê um arquivo COMTRADE (.cfg + .dat) com fallback automático para .cfg fora do padrão."""
    cfg_path = Path(caminho_cfg)
    dat_path = cfg_path.with_suffix(".dat")
    if not dat_path.exists():
        dat_alt = cfg_path.with_suffix(".DAT")
        if dat_alt.exists():
            dat_path = dat_alt
    dat_arg = str(dat_path) if dat_path.exists() else None

    rec = Comtrade()
    try:
        rec.load(str(cfg_path), dat_arg)
    except Exception:
        # Tenta novamente após sanitizar o cabeçalho .cfg em memória
        try:
            texto_bruto = cfg_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            texto_bruto = cfg_path.read_text(encoding="latin-1")

        texto_limpo = _sanitizar_cfg_texto(texto_bruto)
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_limpo = Path(tmp_dir) / cfg_path.name
            cfg_limpo.write_text(texto_limpo, encoding="utf-8")
            rec = Comtrade()
            rec.load(str(cfg_limpo), dat_arg)

    tempo = np.asarray(rec.time, dtype=float)
    dt = float(np.median(np.diff(tempo))) if len(tempo) > 1 else 0.0
    if dt > 0:
        fs = float(round(1.0 / dt))
    else:
        fs = float(rec.cfg.sample_rates[0][0]) if rec.cfg.sample_rates else 3840.0

    freq = float(rec.frequency) if rec.frequency else 60.0

    canais_cfg = getattr(rec.cfg, "analog_channels", [])
    sinais: dict[str, np.ndarray] = {}
    unidades: dict[str, str] = {}
    fases: dict[str, str] = {}

    for idx, nome_bruto in enumerate(rec.analog_channel_ids):
        nome = nome_bruto.strip().upper() or f"CH_{idx + 1}"
        if nome in sinais:
            nome = f"{nome}_{idx + 1}"

        sinais[nome] = np.asarray(rec.analog[idx], dtype=float)
        if idx < len(canais_cfg):
            unidades[nome] = str(getattr(canais_cfg[idx], "uu", "") or "").strip()
            fases[nome] = str(getattr(canais_cfg[idx], "ph", "") or "").strip().upper()
        else:
            unidades[nome] = ""
            fases[nome] = ""

    return Oscilografia(
        tempo=tempo,
        fs=fs,
        freq=freq,
        sinais=sinais,
        unidades=unidades,
        fases=fases,
    )


def sugerir_mapeamento_canais(osc: Oscilografia) -> dict[str, str | None]:
    """
    Tenta mapear automaticamente os canais reais do arquivo COMTRADE para
    VA, VB, VC, IA, IB, IC usando nomes típicos de IEDs e metadados do .cfg.
    """
    nomes = list(osc.sinais.keys())
    usados: set[str] = set()
    mapa: dict[str, str | None] = {alvo: None for alvo in CANAIS_PADRAO}

    padroes = {
        "VA": [
            r"^V[_-]?A\b",
            r"^U[_-]?A\b",
            r"^V[_-]?R\b",
            r"^V[_-]?L1\b",
            r"^U[_-]?L1\b",
            r"^V[_-]?AN\b",
        ],
        "VB": [
            r"^V[_-]?B\b",
            r"^U[_-]?B\b",
            r"^V[_-]?S\b",
            r"^V[_-]?L2\b",
            r"^U[_-]?L2\b",
            r"^V[_-]?BN\b",
        ],
        "VC": [
            r"^V[_-]?C\b",
            r"^U[_-]?C\b",
            r"^V[_-]?T\b",
            r"^V[_-]?L3\b",
            r"^U[_-]?L3\b",
            r"^V[_-]?CN\b",
        ],
        "IA": [r"^I[_-]?A\b", r"^I[_-]?R\b", r"^I[_-]?L1\b"],
        "IB": [r"^I[_-]?B\b", r"^I[_-]?S\b", r"^I[_-]?L2\b"],
        "IC": [r"^I[_-]?C\b", r"^I[_-]?T\b", r"^I[_-]?L3\b"],
    }
    fases_equiv = {
        "A": {"A", "R", "1", "L1"},
        "B": {"B", "S", "2", "L2"},
        "C": {"C", "T", "3", "L3"},
    }

    for alvo in CANAIS_PADRAO:
        if alvo in nomes:
            mapa[alvo] = alvo
            usados.add(alvo)

    for alvo in CANAIS_PADRAO:
        if mapa[alvo] is not None:
            continue
        for nome in nomes:
            if nome in usados:
                continue
            if any(re.search(p, nome) for p in padroes[alvo]):
                mapa[alvo] = nome
                usados.add(nome)
                break

    for alvo in CANAIS_PADRAO:
        if mapa[alvo] is not None:
            continue
        eh_tensao = alvo.startswith("V")
        fase_alvo = alvo[1]
        for nome in nomes:
            if nome in usados:
                continue
            un = osc.unidades.get(nome, "").lower()
            ph = osc.fases.get(nome, "")
            un_ok = (un in ("v", "kv")) if eh_tensao else (un in ("a", "ka"))
            if un_ok and ph in fases_equiv[fase_alvo]:
                mapa[alvo] = nome
                usados.add(nome)
                break

    return mapa


def padronizar_canais(osc: Oscilografia, mapa: dict[str, str]) -> Oscilografia:
    """
    Cria uma Oscilografia padronizada com chaves VA..IC e ajusta unidades
    automaticamente para kV e A quando o .cfg informar V ou kA.
    """
    novos_sinais: dict[str, np.ndarray] = {}
    novas_unidades: dict[str, str] = {}
    novas_fases: dict[str, str] = {}

    for alvo in CANAIS_PADRAO:
        origem = mapa.get(alvo)
        if not origem or origem not in osc.sinais:
            raise KeyError(f"Canal obrigatório '{alvo}' não foi mapeado.")

        valores = osc.sinais[origem].copy()
        un = osc.unidades.get(origem, "").strip().lower()

        if alvo.startswith("V") and un == "v":
            valores = valores / 1000.0
            un_final = "kV"
        elif alvo.startswith("I") and un == "ka":
            valores = valores * 1000.0
            un_final = "A"
        else:
            un_final = osc.unidades.get(origem, "")

        novos_sinais[alvo] = valores
        novas_unidades[alvo] = un_final
        novas_fases[alvo] = alvo[1]

    return Oscilografia(
        tempo=osc.tempo,
        fs=osc.fs,
        freq=osc.freq,
        sinais=novos_sinais,
        unidades=novas_unidades,
        fases=novas_fases,
    )


def detectar_e_janelar(osc: Oscilografia, ciclos_janela: int = 2) -> dict:
    """
    Detecta o início do distúrbio usando corrente sobreposta (Delta I = i[n] - i[n-N])
    e recorta janelas fixas de pré-falta e pós-falta.
    """
    n_ciclo = max(int(round(osc.fs / osc.freq)), 4)
    n_janela = ciclos_janela * n_ciclo
    n_total = len(osc.tempo)
    meio_ciclo = max(n_ciclo // 2, 1)

    if n_total < n_janela + n_ciclo:
        raise ValueError(
            f"Oscilografia muito curta ({n_total} amostras). "
            f"Necessário ao menos {n_janela + n_ciclo} amostras (~{ciclos_janela + 1} ciclos)."
        )

    di_a = osc.sinais["IA"][n_ciclo:] - osc.sinais["IA"][:-n_ciclo]
    di_b = osc.sinais["IB"][n_ciclo:] - osc.sinais["IB"][:-n_ciclo]
    di_c = osc.sinais["IC"][n_ciclo:] - osc.sinais["IC"][:-n_ciclo]
    delta_mag2 = di_a**2 + di_b**2 + di_c**2

    kernel = np.ones(meio_ciclo) / meio_ciclo
    delta_rms = np.sqrt(np.maximum(np.convolve(delta_mag2, kernel, mode="valid"), 0.0))

    i_pre_rms = float(
        np.sqrt(
            np.mean(
                osc.sinais["IA"][:n_ciclo] ** 2
                + osc.sinais["IB"][:n_ciclo] ** 2
                + osc.sinais["IC"][:n_ciclo] ** 2
            )
        )
    )
    ruido_base = float(np.mean(delta_rms[:meio_ciclo]))
    piso_limiar = min(15.0, 0.15 * max(i_pre_rms, 1e-3))
    limiar = max(1.9 * ruido_base, piso_limiar)

    cruzamentos = np.where(delta_rms[meio_ciclo:] > limiar)[0]

    if len(cruzamentos) > 0:
        falta_detectada = True
        j_det = int(cruzamentos[0] + meio_ciclo)
        idx_det = n_ciclo + j_det + meio_ciclo - 1
        t_det_ms = float(osc.tempo[idx_det] * 1000.0)
        idx_pos_inicio = min(idx_det + (n_ciclo // 4), n_total - n_janela)
    else:
        falta_detectada = False
        idx_det = None
        t_det_ms = None
        idx_pos_inicio = min(6 * n_ciclo, n_total - n_janela)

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
