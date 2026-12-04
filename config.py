"""
config.py — Configuración centralizada del pipeline MLOps Prevención de Infartos.
ÚNICO lugar donde se definen rutas, columnas, parámetros y umbrales.
"""
from pathlib import Path
import os

# Directorios
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ROOT_DIR / "models"
PIPELINE_DIR = ROOT_DIR / "pipeline"
SRC_DIR = ROOT_DIR / "src"

# Archivos
RAW_DATA_PATH = DATA_DIR / "Dataset_Infartos.csv"
CLEAN_DATA_PATH = ARTIFACTS_DIR / "data_clean.csv"
FEATURES_PATH = ARTIFACTS_DIR / "features.csv"
MODEL_PATH = ARTIFACTS_DIR / "modelo.pkl"
PREPRO_PATH = ARTIFACTS_DIR / "preprocesamiento.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
REPORT_PATH = ARTIFACTS_DIR / "reporte_evaluacion.png"
X_TEST_PATH = ARTIFACTS_DIR / "X_test.csv"
Y_TEST_PATH = ARTIFACTS_DIR / "y_test.csv"
LOG_PATH = ROOT_DIR / "pipeline_run.log"

# Columnas del dataset
TARGET = "Ataque_cardiaco"
ID_COL = "ID"

COLUMNAS_REQUERIDAS = [
    "ID",
    "Genero",
    "Edad",
    "Flag_hipertension",
    "Flag_problem_cardiaco",
    "Estados_civil",
    "Tipo_trabajo",
    "Zona_residencia",
    "Promedio_nivel_glucosa",
    "IMC",
    "Flag_fumador",
    "Ataque_cardiaco",
]

# Preprocesamiento y Winsorización
COLUMNAS_NUMERICAS = ["Edad", "Promedio_nivel_glucosa", "IMC"]
COLUMNAS_WINSORIZAR = ["Promedio_nivel_glucosa", "IMC"]
P_WINSOR_LOW = 0.01
P_WINSOR_HIGH = 0.99

# Mapas de codificación clínica / negocio (extraídos del notebook base)
MAPA_ESTADO_CIVIL = {"Si": 1, "No": 2, "": 2}
MAPA_TIPO_TRABAJO = {
    "Emprendedor": 1,
    "Empresa_privada": 2,
    "En_gobierno": 3,
    "Nunca_trabajo": 4,
    "cuidar_ninos": 4,
    "": 4,
}

# Features finales seleccionadas para el modelo
FEATURE_COLS = [
    "Flag_hipertension",
    "Flag_problem_cardiaco",
    "Edad_Encoded",
    "Gluocosa_Encoded",
    "IMC_Encoded",
    "Estado_Encoded",
    "TipoTrabajo_Encoded",
]

# Entrenamiento y Balanceo
TEST_SIZE = 0.20
RANDOM_STATE = 123
TECNICA_BALANCEO = "undersampling"  # 'undersampling' | 'oversampling' | 'smote'

# Evaluación y Quality Gate (en salud priorizamos Recall para detectar pacientes en riesgo)
RECALL_MINIMO = 0.65
COSTO_FN = 15_000  # USD estimado por infarto no prevenido (UCI / hospitalización / prima)
COSTO_FP = 500     # USD estimado por campaña preventiva / chequeo médico adicional

# MLflow
MLFLOW_EXPERIMENT = "prevencion-infartos-pipeline"
MLFLOW_RUN_NAME = os.getenv("PIPELINE_VERSION", "v1-baseline")

# Crear directorios necesarios
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
