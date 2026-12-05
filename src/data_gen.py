from pathlib import Path
import numpy as np
import pandas as pd
from comtrade import Comtrade

# --- Parâmetros elétricos base (Subestação 138 kV / 60 Hz) ---
FREQ = 60.0
AMOSTRAS_POR_CICLO = 64
FS = int(FREQ * AMOSTRAS_POR_CICLO)  # 3840 Hz
DURACAO_S = 0.20  # 12 ciclos (768 amostras)
V_FN_PICO_NOM = (138.0 / np.sqrt(3)) * np.sqrt(2)  # ~112,68 kV pico
ANGS = [0.0, -2 * np.pi / 3, +2 * np.pi / 3]  # Fases A, B, C
NOMES_FASES = ["A", "B", "C"]
CLASSES = ["normal", "monofasica", "bifasica", "trifasica", "alta_impedancia"]


def _gerar_regime_base(
    t: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray], float, float]:
    """Cria tensões e correntes de regime normal (pré-falta) com variações realistas."""
    omega = 2 * np.pi * FREQ

    # Tensão entre 0,95 e 1,05 pu e carga entre 150 A e 600 A RMS
    v_pu = rng.uniform(0.95, 1.05)
    i_carga_rms = rng.uniform(150.0, 600.0)
    i_carga_pico = i_carga_rms * np.sqrt(2)
    phi_carga = np.deg2rad(rng.uniform(8.0, 32.0))  # FP entre ~0,85 e ~0,99

    # Distorção harmônica de fundo típica da rede (1% a 2% na corrente)
    h3_fundo = rng.uniform(0.005, 0.020)
    h5_fundo = rng.uniform(0.005, 0.015)

    tensoes, correntes = [], []
    for ang in ANGS:
        deseq_v = rng.uniform(0.99, 1.01)  # Pequeno desequilíbrio natural (+/- 1%)
        deseq_i = rng.uniform(0.97, 1.03)  # Pequeno desequilíbrio de carga (+/- 3%)

        v = V_FN_PICO_NOM * v_pu * deseq_v * np.sin(omega * t + ang)
        i_base = i_carga_pico * deseq_i * np.sin(omega * t + ang - phi_carga)
        i_harm = i_carga_pico * (
            h3_fundo * np.sin(3 * (omega * t + ang - phi_carga))
            + h5_fundo * np.sin(5 * (omega * t + ang - phi_carga))
        )
        tensoes.append(v)
        correntes.append(i_base + i_harm)

    return tensoes, correntes, i_carga_rms, phi_carga


def simular_evento(
    classe: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Simula um evento completo (6 canais) e devolve os metadados físicos."""
    n_amostras = int(FS * DURACAO_S)
    t = np.arange(n_amostras) / FS
    omega = 2 * np.pi * FREQ

    v, i, i_carga_rms, phi_carga = _gerar_regime_base(t, rng)
    i_carga_pico = i_carga_rms * np.sqrt(2)

    # Instante de falta variável (entre 3,0 e 5,5 ciclos) para evitar viés temporal
    t_falta_s = float(rng.uniform(3.0 / FREQ, 5.5 / FREQ))
    pos = t >= t_falta_s
    t_pos = t[pos] - t_falta_s
    fases_afetadas = "Nenhuma"

    if classe == "normal":
        t_falta_s = np.nan

    elif classe == "monofasica":
        f = int(rng.integers(0, 3))  # Escolhe aleatoriamente fase A, B ou C
        fases_afetadas = NOMES_FASES[f]

        fator_afund = rng.uniform(0.15, 0.65)
        fator_elev = rng.uniform(1.02, 1.12)
        i_curto_pico = rng.uniform(1500.0, 8000.0) * np.sqrt(2)
        theta_linha = np.deg2rad(rng.uniform(65.0, 85.0))
        tau_dc = rng.uniform(0.020, 0.060)

        for k in range(3):
            if k == f:
                v[k][pos] = fator_afund * v[k][pos]
                i_pre_0 = i[k][pos][0]
                i_ac_0 = i_curto_pico * np.sin(
                    omega * t_falta_s + ANGS[k] - theta_linha
                )
                comp_dc = (i_pre_0 - i_ac_0) * np.exp(-t_pos / tau_dc)
                i[k][pos] = (
                    i_curto_pico * np.sin(omega * t[pos] + ANGS[k] - theta_linha)
                    + comp_dc
                )
            else:
                v[k][pos] = fator_elev * v[k][pos]

    elif classe == "bifasica":
        pares = [(0, 1), (1, 2), (2, 0)]
        p1, p2 = pares[int(rng.integers(0, 3))]
        fases_afetadas = f"{NOMES_FASES[p1]}{NOMES_FASES[p2]}"

        # Afundamento entre fases: V_p1 e V_p2 convergem para o ponto médio fasorial
        alfa = rng.uniform(0.15, 0.55)
        v_media = 0.5 * (v[p1][pos] + v[p2][pos])
        v_diff = 0.5 * (v[p1][pos] - v[p2][pos])
        v[p1][pos] = v_media + alfa * v_diff
        v[p2][pos] = v_media - alfa * v_diff

        # Corrente bifásica impulsionada por (V_p1 - V_p2): fases em oposição (I0 ~ 0)
        ang_v_ll = float(np.angle(np.exp(1j * ANGS[p1]) - np.exp(1j * ANGS[p2])))
        i_curto_pico = rng.uniform(2000.0, 7500.0) * np.sqrt(2)
        theta_linha = np.deg2rad(rng.uniform(68.0, 85.0))
        tau_dc = rng.uniform(0.020, 0.055)

        i_ac_ll = i_curto_pico * np.sin(omega * t[pos] + ang_v_ll - theta_linha)
        i_ac_ll_0 = i_curto_pico * np.sin(omega * t_falta_s + ang_v_ll - theta_linha)
        comp_dc = -i_ac_ll_0 * np.exp(-t_pos / tau_dc)

        i[p1][pos] = i[p1][pos] + (i_ac_ll + comp_dc)
        i[p2][pos] = i[p2][pos] - (i_ac_ll + comp_dc)

    elif classe == "trifasica":
        fases_afetadas = "ABC"
        fator_afund = rng.uniform(0.05, 0.50)
        i_curto_pico = rng.uniform(2500.0, 9000.0) * np.sqrt(2)
        theta_linha = np.deg2rad(rng.uniform(70.0, 86.0))
        tau_dc = rng.uniform(0.025, 0.065)

        for k in range(3):
            v[k][pos] = fator_afund * v[k][pos]
            i_pre_0 = i[k][pos][0]
            i_ac_0 = i_curto_pico * np.sin(omega * t_falta_s + ANGS[k] - theta_linha)
            comp_dc = (i_pre_0 - i_ac_0) * np.exp(-t_pos / tau_dc)
            i[k][pos] = (
                i_curto_pico * np.sin(omega * t[pos] + ANGS[k] - theta_linha) + comp_dc
            )

    elif classe == "alta_impedancia":
        f = int(rng.integers(0, 3))
        fases_afetadas = NOMES_FASES[f]

        # Quase nenhum afundamento de tensão (0,96 a 0,995 pu)
        v[f][pos] = rng.uniform(0.96, 0.995) * v[f][pos]

        # Corrente de falta pequena e majoritariamente resistiva + arco não-linear
        i_hif_pico = rng.uniform(40.0, 180.0) * np.sqrt(2)
        theta_hif = np.deg2rad(rng.uniform(5.0, 20.0))
        fase_arco = omega * t[pos] + ANGS[f] - theta_hif

        # Harmônicos ímpares (arco) + 2º harmônico (assimetria do solo)
        h2 = rng.uniform(0.08, 0.20) * np.sin(2 * fase_arco)
        h3 = rng.uniform(0.25, 0.45) * np.sin(3 * fase_arco)
        h5 = rng.uniform(0.12, 0.25) * np.sin(5 * fase_arco)
        h7 = rng.uniform(0.06, 0.15) * np.sin(7 * fase_arco)

        # Surtos intermitentes de alta frequência concentrados nos picos de tensão
        envoltoria_arco = np.abs(np.sin(fase_arco)) ** 2
        ruido_arco = rng.normal(0, 0.30 * i_hif_pico, len(t_pos)) * envoltoria_arco

        i_arco = i_hif_pico * (np.sin(fase_arco) + h2 + h3 + h5 + h7) + ruido_arco
        i[f][pos] = i[f][pos] + i_arco

    # Ruído branco de medição (TCs, TPs e conversor A/D) em todos os canais
    ruido_v = rng.uniform(0.3, 0.8)
    ruido_i = rng.uniform(3.0, 8.0)
    sinais = {
        "VA": v[0] + rng.normal(0, ruido_v, n_amostras),
        "VB": v[1] + rng.normal(0, ruido_v, n_amostras),
        "VC": v[2] + rng.normal(0, ruido_v, n_amostras),
        "IA": i[0] + rng.normal(0, ruido_i, n_amostras),
        "IB": i[1] + rng.normal(0, ruido_i, n_amostras),
        "IC": i[2] + rng.normal(0, ruido_i, n_amostras),
    }

    meta = {
        "classe": classe,
        "fases_afetadas": fases_afetadas,
        "t_falta_ms": round(t_falta_s * 1000, 2) if not np.isnan(t_falta_s) else None,
        "i_carga_rms": round(i_carga_rms, 1),
    }
    return t, sinais, meta


def salvar_comtrade_ascii(
    caminho_base: Path,
    t: np.ndarray,
    sinais: dict[str, np.ndarray],
    t_falta_ms: float | None = None,
) -> tuple[Path, Path]:
    """Grava os sinais nos arquivos .cfg e .dat no padrão IEEE C37.111-1999 (ASCII)."""
    caminho_base.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = caminho_base.with_suffix(".cfg")
    dat_path = caminho_base.with_suffix(".dat")

    n_amostras = len(t)
    a_v = 0.01
    a_i = 0.1
    trig_us = int(round((t_falta_ms or 0.0) * 1000))

    linhas_cfg = [
        "SE_138KV_SIM,IED_01,1999",
        "6,6A,0D",
        f"1,VA,A,LT_138KV,kV,{a_v},0,0,-99999,99999,138000,115,P",
        f"2,VB,B,LT_138KV,kV,{a_v},0,0,-99999,99999,138000,115,P",
        f"3,VC,C,LT_138KV,kV,{a_v},0,0,-99999,99999,138000,115,P",
        f"4,IA,A,LT_138KV,A,{a_i},0,0,-999999,999999,1200,5,P",
        f"5,IB,B,LT_138KV,A,{a_i},0,0,-999999,999999,1200,5,P",
        f"6,IC,C,LT_138KV,A,{a_i},0,0,-999999,999999,1200,5,P",
        f"{int(FREQ)}",
        "1",
        f"{FS},{n_amostras}",
        "01/01/2026,12:00:00.000000",
        f"01/01/2026,12:00:00.{trig_us:06d}",
        "ASCII",
        "1",
    ]
    cfg_path.write_text("\n".join(linhas_cfg) + "\n", encoding="utf-8")

    # Conversão vetorizada para inteiros (muito mais rápida para 500 arquivos)
    ts_us = np.round(t * 1_000_000).astype(int)
    va_i = np.round(sinais["VA"] / a_v).astype(int)
    vb_i = np.round(sinais["VB"] / a_v).astype(int)
    vc_i = np.round(sinais["VC"] / a_v).astype(int)
    ia_i = np.round(sinais["IA"] / a_i).astype(int)
    ib_i = np.round(sinais["IB"] / a_i).astype(int)
    ic_i = np.round(sinais["IC"] / a_i).astype(int)

    linhas_dat = [
        f"{idx + 1},{ts_us[idx]},{va_i[idx]},{vb_i[idx]},{vc_i[idx]},{ia_i[idx]},{ib_i[idx]},{ic_i[idx]}"
        for idx in range(n_amostras)
    ]
    dat_path.write_text("\n".join(linhas_dat) + "\n", encoding="utf-8")

    return cfg_path, dat_path


def gerar_dataset(
    pasta_saida: Path = Path("data/raw"),
    amostras_por_classe: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera o dataset completo em COMTRADE e salva o catálogo metadata.csv."""
    rng = np.random.default_rng(seed)

    # Remove o arquivo de teste do passo anterior, se ainda existir
    for antigo in pasta_saida.glob("teste_falta_ag.*"):
        antigo.unlink()

    registros = []
    for classe in CLASSES:
        for idx in range(amostras_por_classe):
            evento_id = f"{classe}_{idx:03d}"
            t, sinais, meta = simular_evento(classe, rng)
            cfg_path, _ = salvar_comtrade_ascii(
                pasta_saida / evento_id, t, sinais, meta["t_falta_ms"]
            )
            registros.append(
                {
                    "evento_id": evento_id,
                    "arquivo_cfg": str(cfg_path).replace("\\", "/"),
                    **meta,
                }
            )

    df_meta = pd.DataFrame(registros)
    df_meta.to_csv(pasta_saida / "metadata.csv", index=False)
    return df_meta


if __name__ == "__main__":
    print("Gerando 500 oscilografias COMTRADE (100 por classe)...")
    df = gerar_dataset(amostras_por_classe=100, seed=42)

    print("\n--- Resumo do Dataset Gerado ---")
    print(df["classe"].value_counts())
    print(f"\nCatálogo salvo em: data/raw/metadata.csv ({len(df)} eventos)")

    # Validação rápida: lê 1 arquivo de cada classe com a biblioteca 'comtrade'
    print("\n--- Validação de Leitura COMTRADE (1 amostra por classe) ---")
    for classe in CLASSES:
        linha = df[df["classe"] == classe].iloc[0]
        rec = Comtrade()
        rec.load(linha["arquivo_cfg"])
        i_max = max(
            np.max(np.abs(rec.analog[3])),
            np.max(np.abs(rec.analog[4])),
            np.max(np.abs(rec.analog[5])),
        )
        print(
            f" {classe:16s} | fases: {linha['fases_afetadas']:7s} | "
            f"amostras: {rec.total_samples} | pico I máx: {i_max:7.1f} A"
        )
