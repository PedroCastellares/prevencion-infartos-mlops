"""
pipeline/06_model_registry.py — Comparación programática de Runs y MLflow Model Registry.
Selecciona el mejor modelo tuneado, genera gráfico comparativo y lo promueve a Staging.
"""
import os
import sys
import pickle
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | REGISTRY | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

EXPERIMENT_TUNING = "prevencion-infartos-tuning"
MODEL_REGISTRY_NAME = "PrevencionInfartos-Clasificador"


def run():
    log.info("=== COMPARACIÓN DE RUNS Y MODEL REGISTRY ===")
    exp = mlflow.get_experiment_by_name(EXPERIMENT_TUNING)
    if exp is None:
        raise RuntimeError(f"Experimento '{EXPERIMENT_TUNING}' no encontrado. Ejecuta primero 05_tuning_mlflow.py")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.f1 DESC", "metrics.recall DESC"],
    )
    if runs.empty:
        raise RuntimeError("No hay runs registrados en el experimento de tuning.")

    cols = [
        "tags.mlflow.runName",
        "params.metodo_busqueda",
        "metrics.f1",
        "metrics.recall",
        "metrics.roc_auc",
        "metrics.accuracy",
        "metrics.cv_f1_mean",
    ]
    cols_disp = [c for c in cols if c in runs.columns]
    print("\n=== TABLA COMPARATIVA DE RUNS (Ordenado por F1 DESC) ===")
    print(runs[cols_disp].to_string(index=False))

    # Gráfico comparativo (Tema 6)
    metricas_plot = ["metrics.f1", "metrics.recall", "metrics.roc_auc"]
    titulos_plot = ["F1-Score", "Recall (Sensibilidad)", "ROC-AUC"]
    labels = [str(r.get("tags.mlflow.runName", r["run_id"][:8])) for _, r in runs.iterrows()]
    colors = ["#2E75B6", "#C55A11", "#1E6E38"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Comparación de Runs — Prevención de Infartos (Tuning)", fontsize=13, fontweight="bold")
    for ax, met, titulo, col in zip(axes, metricas_plot, titulos_plot, colors):
        vals = runs[met].tolist()
        bars = ax.bar(labels, vals, color=col, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.4f}",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(titulo, fontweight="bold")
        ax.set_ylim([0, min(1.05, max(vals) + 0.12)])
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    chart_path = C.ARTIFACTS_DIR / "comparacion_runs.png"
    plt.savefig(chart_path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("Gráfico comparativo guardado en: %s", chart_path)

    # Selección del mejor run y carga desde MLflow
    mejor_run = runs.iloc[0]
    mejor_id = mejor_run["run_id"]
    mejor_nombre = mejor_run.get("tags.mlflow.runName", "desconocido")
    model_uri = f"runs:/{mejor_id}/modelo_tuneado"

    log.info("Mejor Run seleccionado: %s (RunID=%s | F1=%.4f | Recall=%.4f)",
             mejor_nombre, mejor_id[:8], mejor_run["metrics.f1"], mejor_run["metrics.recall"])

    modelo_ganador = mlflow.sklearn.load_model(model_uri)

    # Registro en MLflow Model Registry y promoción a Staging
    result = mlflow.register_model(model_uri, MODEL_REGISTRY_NAME)
    version = result.version
    client = MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_REGISTRY_NAME,
        version=version,
        stage="Staging",
    )
    log.info("✓ Modelo registrado en MLflow Model Registry: %s v%s -> Stage: Staging", MODEL_REGISTRY_NAME, version)

    # Guardar también copia local del modelo ganador en models/
    dest_model = C.MODELS_DIR / f"modelo_registry_v{version}.pkl"
    with open(dest_model, "wb") as f:
        pickle.dump(modelo_ganador, f)
    log.info("Copia local guardada en: %s", dest_model)


if __name__ == "__main__":
    run()
