"""api/predictor.py — Carga del modelo y preprocesamiento determinista en producción."""
import json
import pickle
import logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_REGISTRY_PATH = BASE_DIR / "models" / "modelo_registry_v1.pkl"
MODEL_FALLBACK_PATH = BASE_DIR / "artifacts" / "modelo.pkl"
PREPRO_PATH = BASE_DIR / "artifacts" / "preprocesamiento.json"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"

UMBRAL_ALTO_RIESGO = 0.60
UMBRAL_MODERADO = 0.40


class Predictor:
    """Singleton que encapsula la carga del modelo y la inferencia clínica."""

    def __init__(self):
        self.modelo = None
        self.prepro = {}
        self.metricas = {}
        self.features_orden = []

    def cargar(self) -> None:
        model_file = MODEL_REGISTRY_PATH if MODEL_REGISTRY_PATH.exists() else MODEL_FALLBACK_PATH
        if not model_file.exists():
            raise FileNotFoundError(f"Modelo no encontrado en {model_file}. Ejecuta primero el pipeline.")

        with open(model_file, "rb") as f:
            self.modelo = pickle.load(f)

        if not PREPRO_PATH.exists():
            raise FileNotFoundError(f"No se encontró {PREPRO_PATH}. Ejecuta: python generar_preprocesamiento.py")

        with open(PREPRO_PATH) as f:
            self.prepro = json.load(f)

        self.features_orden = self.prepro["features_orden"]

        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                self.metricas = json.load(f)

        log.info("Modelo cargado en API: %s desde %s", type(self.modelo).__name__, model_file.name)

    def _transformar_features(self, datos: dict) -> pd.DataFrame:
        d = dict(datos)

        # 1. Winsorización idéntica al pipeline de entrenamiento
        for col, (lo, hi) in self.prepro["winsorizacion"].items():
            d[col] = min(max(float(d[col]), lo), hi)

        # 2. Codificación de Edad
        edad = float(d["Edad"])
        if edad < 5:
            edad_enc = 1
        elif edad <= 11:
            edad_enc = 2
        elif edad <= 13:
            edad_enc = 3
        elif edad <= 26:
            edad_enc = 4
        elif edad <= 59:
            edad_enc = 5
        else:
            edad_enc = 6

        # 3. Codificación de Glucosa
        glu = float(d["Promedio_nivel_glucosa"])
        glu_enc = 1 if glu < 100 else (2 if glu <= 125 else 3)

        # 4. Codificación de IMC
        imc = float(d["IMC"])
        imc_enc = 1 if imc < 18.5 else (2 if imc < 25.0 else (3 if imc < 30.0 else 4))

        # 5. Codificación de categóricas
        estado_str = str(d["Estados_civil"]).strip()
        trabajo_str = str(d["Tipo_trabajo"]).strip()
        estado_enc = int(self.prepro["mapa_estado_civil"].get(estado_str, 2))
        trabajo_enc = int(self.prepro["mapa_tipo_trabajo"].get(trabajo_str, 4))

        row = {
            "Flag_hipertension": int(d["Flag_hipertension"]),
            "Flag_problem_cardiaco": int(d["Flag_problem_cardiaco"]),
            "Edad_Encoded": edad_enc,
            "Gluocosa_Encoded": glu_enc,
            "IMC_Encoded": imc_enc,
            "Estado_Encoded": estado_enc,
            "TipoTrabajo_Encoded": trabajo_enc,
        }
        return pd.DataFrame([{k: row[k] for k in self.features_orden}])

    def predecir(self, datos: dict) -> dict:
        if self.modelo is None:
            raise RuntimeError("Modelo no cargado. Llama a predictor.cargar() primero.")

        X = self._transformar_features(datos)
        proba = round(float(self.modelo.predict_proba(X)[0][1]), 4)

        if proba >= UMBRAL_ALTO_RIESGO:
            decision = "INTERVENCION_INMEDIATA"
            nivel_riesgo = "MUY ALTO" if proba >= 0.80 else "ALTO"
        elif proba >= UMBRAL_MODERADO:
            decision = "SEGUIMIENTO_PREVENTIVO"
            nivel_riesgo = "MODERADO"
        else:
            decision = "CONTROL_RUTINARIO"
            nivel_riesgo = "BAJO"

        return {
            "score_riesgo": proba,
            "decision": decision,
            "nivel_riesgo": nivel_riesgo,
            "probabilidad_infarto": proba,
            "umbral_usado": UMBRAL_ALTO_RIESGO,
            "modelo": type(self.modelo).__name__,
        }


predictor = Predictor()
