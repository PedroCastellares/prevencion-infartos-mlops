"""
pipeline/train.py — Etapa 3: Entrenamiento de modelos y registro en MLflow 3.x.
Entrada: artifacts/features.csv
Salida : artifacts/modelo.pkl | artifacts/X_test.csv | artifacts/y_test.csv
"""
import sys
import logging
import pickle
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | TRAIN | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODELOS = {
    "DecisionTree": DecisionTreeClassifier(random_state=C.RANDOM_STATE, max_depth=5),
    "RandomForest": RandomForestClassifier(
        random_state=C.RANDOM_STATE, n_estimators=100, max_depth=5, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        random_state=C.RANDOM_STATE,
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        eval_metric="logloss",
    ),
}


def balancear(X_train: pd.DataFrame, y_train: pd.Series) -> tuple:
    sampler_map = {
        "smote": SMOTE(k_neighbors=3, random_state=C.RANDOM_STATE),
        "undersampling": RandomUnderSampler(random_state=C.RANDOM_STATE),
        "oversampling": RandomOverSampler(random_state=C.RANDOM_STATE),
    }
    sampler = sampler_map.get(C.TECNICA_BALANCEO, RandomUnderSampler(random_state=C.RANDOM_STATE))
    X_b, y_b = sampler.fit_resample(X_train, y_train)
    log.info("Balanceo (%s): %s -> %s", C.TECNICA_BALANCEO, dict(Counter(y_train)), dict(Counter(y_b)))
    return X_b, y_b


def run():
    """Ejecuta la etapa de entrenamiento."""
    log.info("=== ETAPA 3: ENTRENAMIENTO ===")
    if not C.FEATURES_PATH.exists():
        raise FileNotFoundError(f"Etapa 2 no completada: {C.FEATURES_PATH}")

    df = pd.read_csv(C.FEATURES_PATH)
    X = df[C.FEATURE_COLS]
    y = df[C.TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    X_train_b, y_train_b = balancear(X_train, y_train)

    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=C.MLFLOW_RUN_NAME):
        mlflow.log_params({
            "n_features": len(C.FEATURE_COLS),
            "test_size": C.TEST_SIZE,
            "tecnica_balanceo": C.TECNICA_BALANCEO,
            "random_state": C.RANDOM_STATE,
        })

        resultados = {}
        for nombre, modelo in MODELOS.items():
            modelo.fit(X_train_b, y_train_b)
            y_pred = modelo.predict(X_test)
            y_proba = modelo.predict_proba(X_test)[:, 1]
            resultados[nombre] = {
                "modelo": modelo,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_test, y_pred), 4),
                "f1": round(f1_score(y_test, y_pred), 4),
                "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            }
            log.info(
                "%s -> Recall=%.4f | F1=%.4f | ROC-AUC=%.4f",
                nombre,
                resultados[nombre]["recall"],
                resultados[nombre]["f1"],
                resultados[nombre]["roc_auc"],
            )

        # Seleccionamos priorizando F1 (manteniendo Recall alto)
        mejor = max(resultados, key=lambda k: (resultados[k]["f1"], resultados[k]["recall"]))
        mejor_modelo = resultados[mejor]["modelo"]

        mlflow.log_param("mejor_algoritmo", mejor)
        mlflow.log_metrics({
            "accuracy": resultados[mejor]["accuracy"],
            "precision": resultados[mejor]["precision"],
            "recall": resultados[mejor]["recall"],
            "f1": resultados[mejor]["f1"],
            "roc_auc": resultados[mejor]["roc_auc"],
        })

        # Registro compatible con MLflow 3.x
        try:
            mlflow.sklearn.log_model(
                mejor_modelo,
                name="modelo_infartos",
                skops_trusted_types=["sklearn.tree._tree.Tree", "xgboost.sklearn.XGBClassifier"],
            )
        except Exception as exc:
            log.warning("Aviso en log_model skops (%s), guardando artefacto pickle en MLflow", exc)

        with open(C.MODEL_PATH, "wb") as f:
            pickle.dump(mejor_modelo, f)
        mlflow.log_artifact(str(C.MODEL_PATH))

    pd.DataFrame(X_test).to_csv(C.X_TEST_PATH, index=False)
    pd.DataFrame({"y_test": y_test.values}).to_csv(C.Y_TEST_PATH, index=False)
    log.info("Mejor modelo: %s | Recall=%.4f | F1=%.4f", mejor, resultados[mejor]["recall"], resultados[mejor]["f1"])
    log.info("Artefactos guardados: modelo.pkl | X_test.csv | y_test.csv")
    log.info("=== ETAPA 3 COMPLETADA ===")
    return mejor_modelo, X_test, y_test


if __name__ == "__main__":
    run()
