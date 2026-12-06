from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42


def criar_modelos() -> dict:
    """Define o baseline linear e os modelos baseados em árvores para comparação."""
    return {
        # Pipeline evita data leakage: o StandardScaler só aprende no fold de treino
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def treinar_pipeline(
    caminho_features: Path = Path("data/processed/features.parquet"),
    caminho_modelo: Path = Path("models/classificador_faltas.joblib"),
) -> dict:
    """Executa split estratificado, validação cruzada 5-fold e salva o melhor modelo."""
    df = pd.read_parquet(caminho_features)
    feature_cols = [c for c in df.columns if c not in ("evento_id", "classe")]

    # 1. Split estratificado 80/20 (mantém exatamente 20 eventos de cada classe no teste)
    df_treino, df_teste = train_test_split(
        df,
        test_size=0.20,
        stratify=df["classe"],
        random_state=RANDOM_STATE,
    )

    # Salva treino e teste separados para auditoria e avaliação na próxima etapa
    df_treino.to_parquet("data/processed/train_set.parquet", index=False)
    df_teste.to_parquet("data/processed/test_set.parquet", index=False)

    X_treino = df_treino[feature_cols]

    # XGBoost exige rótulos numéricos (0 a 4); o encoder guarda o mapa de volta aos nomes
    le = LabelEncoder()
    y_treino = le.fit_transform(df_treino["classe"])

    # 2. Validação Cruzada Estratificada (5 folds) exclusivamente nos 400 eventos de treino
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    modelos = criar_modelos()
    resultados_cv = {}

    print("--- Validação Cruzada (5-Fold Estratificada | Métrica: F1-Macro) ---")
    for nome, modelo in modelos.items():
        scores = cross_val_score(
            modelo,
            X_treino,
            y_treino,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        resultados_cv[nome] = {
            "f1_media": float(np.mean(scores)),
            "f1_desvio": float(np.std(scores)),
            "folds": [round(float(s), 4) for s in scores],
        }
        print(
            f" {nome:20s} | F1-Macro: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})"
        )

    # 3. Seleciona o campeão (em caso de empate técnico até a 4ª casa, prioriza XGBoost)
    prioridade = {"XGBoost": 3, "RandomForest": 2, "LogisticRegression": 1}
    nome_campeao = max(
        resultados_cv.keys(),
        key=lambda n: (round(resultados_cv[n]["f1_media"], 4), prioridade[n]),
    )

    # 4. Treina o modelo campeão nos 400 eventos completos de treino
    modelo_campeao = modelos[nome_campeao]
    modelo_campeao.fit(X_treino, y_treino)

    # 5. Serializa o artefato completo (modelo + nomes das features + tradutor de classes)
    caminho_modelo.parent.mkdir(parents=True, exist_ok=True)
    artefato = {
        "nome_modelo": nome_campeao,
        "modelo": modelo_campeao,
        "label_encoder": le,
        "feature_cols": feature_cols,
        "resultados_cv": resultados_cv,
    }
    joblib.dump(artefato, caminho_modelo)

    print(f"\nModelo campeão selecionado: {nome_campeao}")
    print(f"Artefato salvo em        : {caminho_modelo}")
    print(
        f"Split salvo              : {len(df_treino)} treino | {len(df_teste)} teste (intocado)"
    )
    return artefato


if __name__ == "__main__":
    treinar_pipeline()
