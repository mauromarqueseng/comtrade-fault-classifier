from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_gen import FREQ, FS, simular_evento
from src.features import _componentes_simetricas, extrair_features_evento
from src.preprocessing import Oscilografia, detectar_e_janelar


def test_componentes_simetricas_sistema_equilibrado():
    """Em um sistema equilibrado de 100 A, toda a corrente deve estar na sequência positiva (I1)."""
    ia = 100.0 + 0j
    ib = 100.0 * np.exp(-1j * 2 * np.pi / 3)
    ic = 100.0 * np.exp(+1j * 2 * np.pi / 3)

    i0, i1, i2 = _componentes_simetricas(ia, ib, ic)

    assert i0 == pytest.approx(0.0, abs=1e-6)
    assert i1 == pytest.approx(100.0, abs=1e-6)
    assert i2 == pytest.approx(0.0, abs=1e-6)


def test_componentes_simetricas_corrente_monofasica():
    """Com 300 A apenas na Fase A (Ib=Ic=0), Fortescue exige I0 = I1 = I2 = 100 A."""
    i0, i1, i2 = _componentes_simetricas(300.0 + 0j, 0.0 + 0j, 0.0 + 0j)

    assert i0 == pytest.approx(100.0, abs=1e-6)
    assert i1 == pytest.approx(100.0, abs=1e-6)
    assert i2 == pytest.approx(100.0, abs=1e-6)


def test_extracao_features_sem_valores_invalidos():
    """Verifica se a extração retorna 23 features finitas (sem NaN ou infinito)."""
    rng = np.random.default_rng(123)
    t, sinais, _ = simular_evento("alta_impedancia", rng)
    osc = Oscilografia(tempo=t, fs=float(FS), freq=float(FREQ), sinais=sinais)

    janelas = detectar_e_janelar(osc)
    feats = extrair_features_evento(janelas)

    assert len(feats) == 23
    assert all(np.isfinite(valor) for valor in feats.values())


@pytest.mark.parametrize(
    "classe_esperada",
    ["normal", "monofasica", "bifasica", "trifasica", "alta_impedancia"],
)
def test_predicao_ponta_a_ponta_modelo_salvo(classe_esperada: str):
    """Testa o fluxo completo (sinal inédito -> janela -> features -> modelo salvo)."""
    caminho_modelo = Path("models/classificador_faltas.joblib")
    assert caminho_modelo.exists(), (
        "Execute 'uv run python -m src.train' antes dos testes."
    )

    artefato = joblib.load(caminho_modelo)
    modelo = artefato["modelo"]
    le = artefato["label_encoder"]
    feature_cols = artefato["feature_cols"]

    # Gera um evento inédito com seed=999 (diferente do seed=42 do treino)
    rng = np.random.default_rng(999)
    t, sinais, _ = simular_evento(classe_esperada, rng)
    osc = Oscilografia(tempo=t, fs=float(FS), freq=float(FREQ), sinais=sinais)

    janelas = detectar_e_janelar(osc)
    feats = extrair_features_evento(janelas)
    X_novo = pd.DataFrame([feats])[feature_cols]

    pred_idx = modelo.predict(X_novo)[0]
    classe_predita = le.inverse_transform([pred_idx])[0]

    assert classe_predita == classe_esperada
