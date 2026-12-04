"""
pipeline/05_tuning_mlflow.py — Ajuste de Hiperparámetros (GridSearchCV y RandomizedSearchCV) + MLflow.
Implementa el estándar del Tema 6 manteniendo semilla y split idénticos para comparabilidad.
"""
import os
import sys
import logging
from pathlib import Path
from scipy.stats import randint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.under_sampling import RandomUnderSampler
import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | TUNING | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

EXPERIMENT_TUNING = "prevencion-infartos-tuning"


def cargar_datos_comparables():
    """Carga features.csv y aplica exactamente el mismo split y balanceo (regla de oro Tema 6)."""
    if not C.FEATURES_PATH.exists():
        raise FileNotFoundError(f"No se encontró {C.FEATURES_PATH}. Ejecuta primero: python run_pipeline.py")

    df = pd.read_csv(C.FEATURES_PATH)
    X = df[C.FEATURE_COLS]
    y = df[C.TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    rus = RandomUnderSampler(random_state=C.RANDOM_STATE)
    X_train_bal, y_train_bal = rus.fit_resample(X_train, y_train)
    return X_train_bal, y_train_bal, X_test, y_test


def evaluar_y_registrar(run_name: str, metodo: str, search_obj, X_test, y_test, extra_params: dict):
    """Evalúa el mejor estimador en test y lo registra como un Run en MLflow."""
    best_est = search_obj.best_estimator_
    y_pred = best_est.predict(X_test)
    y_proba = best_est.predict_proba(X_test)[:, 1]

    metricas = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "cv_f1_mean": round(float(search_obj.best_score_), 4),
    }

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(search_obj.best_params_)
        mlflow.log_param("metodo_busqueda", metodo)
        mlflow.log_param("tecnica_balanceo", "undersampling")
        mlflow.log_param("random_state", C.RANDOM_STATE)
        for k, v in extra_params.items():
            mlflow.log_param(k, v)

        mlflow.log_metrics(metricas)

        mlflow.sklearn.log_model(
            sk_model=best_est,
            name="modelo_tuneado",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        log.info(
            "[%s] RunID=%s | F1=%.4f | Recall=%.4f | ROC-AUC=%.4f | Params=%s",
            run_name,
            run.info.run_id[:8],
            metricas["f1"],
            metricas["recall"],
            metricas["roc_auc"],
            search_obj.best_params_,
        )
        return run.info.run_id, metricas


def run():
    log.info("=== INICIO HYPERPARAMETER TUNING (GRIDSEARCH + RANDOMSEARCH) ===")
    X_train_bal, y_train_bal, X_test, y_test = cargar_datos_comparables()

    mlflow.set_experiment(EXPERIMENT_TUNING)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)

    # 1. GridSearchCV (búsqueda exhaustiva)
    param_grid = {
        "n_estimators": [30, 50, 100],
        "max_depth": [3, 4, 6, 8],
        "min_samples_split": [2, 5, 10],
        "criterion": ["gini", "entropy"],
    }
    log.info("Ejecutando GridSearchCV (72 combinaciones x 5 folds)...")
    gs = GridSearchCV(
        estimator=RandomForestClassifier(random_state=C.RANDOM_STATE, n_jobs=-1),
        param_grid=param_grid,
        cv=skf,
        scoring="f1",
        n_jobs=-1,
    )
    gs.fit(X_train_bal, y_train_bal)
    evaluar_y_registrar(
        "GridSearch-RandomForest",
        "GridSearchCV",
        gs,
        X_test,
        y_test,
        {"n_combinaciones": len(gs.cv_results_["params"]), "n_folds": 5},
    )

    # 2. RandomizedSearchCV (búsqueda aleatoria eficiente en espacio amplio)
    param_dist = {
        "n_estimators": randint(20, 150),
        "max_depth": randint(2, 12),
        "min_samples_split": randint(2, 30),
        "min_samples_leaf": randint(1, 15),
        "criterion": ["gini", "entropy"],
    }
    log.info("Ejecutando RandomizedSearchCV (25 iteraciones x 5 folds)...")
    rs = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=C.RANDOM_STATE, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=25,
        cv=skf,
        scoring="f1",
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    rs.fit(X_train_bal, y_train_bal)
    evaluar_y_registrar(
        "RandomSearch-RandomForest",
        "RandomizedSearchCV",
        rs,
        X_test,
        y_test,
        {"n_iter": 25, "n_folds": 5},
    )

    log.info("=== TUNING COMPLETADO ===")


if __name__ == "__main__":
    run()
