from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Modo sem janela interativa: garante salvamento rápido dos PNGs no Windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def avaliar_modelo(
    caminho_modelo: Path = Path("models/classificador_faltas.joblib"),
    caminho_teste: Path = Path("data/processed/test_set.parquet"),
    pasta_figuras: Path = Path("reports/figures"),
) -> None:
    """Avalia o modelo salvo no conjunto de teste inédito e gera gráficos de auditoria."""
    pasta_figuras.mkdir(parents=True, exist_ok=True)

    # 1. Carrega o modelo treinado e os 100 eventos de teste (nunca vistos no treino)
    artefato = joblib.load(caminho_modelo)
    modelo = artefato["modelo"]
    le = artefato["label_encoder"]
    feature_cols = artefato["feature_cols"]
    nome_modelo = artefato["nome_modelo"]
    classes = list(le.classes_)

    df_teste = pd.read_parquet(caminho_teste)
    X_teste = df_teste[feature_cols]
    y_teste = le.transform(df_teste["classe"])

    # 2. Predição e métricas no conjunto de teste
    y_pred = modelo.predict(X_teste)
    f1_macro = f1_score(y_teste, y_pred, average="macro")

    print(f"=== Avaliação Final no Teste Inédito ({len(df_teste)} oscilografias) ===")
    print(f"Modelo avaliado : {nome_modelo}")
    print(f"F1-Macro (Teste): {f1_macro:.4f}\n")
    print(classification_report(y_teste, y_pred, target_names=classes, digits=4))

    # 3. Gráfico 1: Matriz de Confusão
    cm = confusion_matrix(y_teste, y_pred)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {nome_modelo} (Conjunto de Teste)")
    ax.set_xlabel("Classe Predita pelo Modelo")
    ax.set_ylabel("Classe Real (Física)")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    caminho_cm = pasta_figuras / "matriz_confusao.png"
    fig.savefig(caminho_cm, dpi=150)
    plt.close(fig)

    # 4. Interpretabilidade com SHAP (TreeExplainer para RandomForest/XGBoost)
    print("Calculando SHAP values para explicar as decisões por classe...")
    explainer = shap.TreeExplainer(modelo)
    sv = explainer.shap_values(X_teste)

    # Padroniza formato entre versões diferentes do SHAP: (amostras, features, classes)
    if isinstance(sv, list):
        sv_arr = np.stack(sv, axis=-1)
    else:
        sv_arr = np.asarray(sv)

    # Impacto médio absoluto |SHAP| de cada feature para cada classe
    imp_por_classe = np.mean(np.abs(sv_arr), axis=0)
    df_shap = pd.DataFrame(imp_por_classe, index=feature_cols, columns=classes)

    print("\n--- Top 3 Features Mais Decisivas por Classe (SHAP médio absoluto) ---")
    for classe in classes:
        top3 = df_shap[classe].sort_values(ascending=False).head(3)
        resumo = ", ".join(f"{feat} ({val:.3f})" for feat, val in top3.items())
        print(f" {classe:16s} -> {resumo}")

    # 5. Gráfico 2: Importância Global SHAP empilhada por classe (Top 12 features)
    df_plot = df_shap.copy()
    df_plot["total"] = df_plot.sum(axis=1)
    top12 = df_plot.sort_values("total", ascending=True).tail(12).drop(columns="total")

    fig, ax = plt.subplots(figsize=(10, 6))
    top12.plot(kind="barh", stacked=True, colormap="tab10", ax=ax)
    ax.set_title(
        f"Interpretabilidade SHAP — Top 12 Features por Classe ({nome_modelo})"
    )
    ax.set_xlabel("Impacto Médio Absoluto na Decisão (|SHAP value|)")
    ax.set_ylabel("Feature Elétrica")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(title="Classe", loc="lower right")
    plt.tight_layout()
    caminho_shap = pasta_figuras / "shap_importancia_por_classe.png"
    fig.savefig(caminho_shap, dpi=150)
    plt.close(fig)

    print(f"\nGráficos salvos em:\n - {caminho_cm}\n - {caminho_shap}")


if __name__ == "__main__":
    avaliar_modelo()
