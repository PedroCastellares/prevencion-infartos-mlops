"""
pipeline/features.py — Etapa 2: Ingeniería de características y validación.
Entrada: artifacts/data_clean.csv
Salida : artifacts/features.csv
"""
import sys
import logging
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.features import construir_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | FEATURES | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def validar_salida(df: pd.DataFrame) -> None:
    """Valida que el dataset de features esté listo para el modelado."""
    errores = []
    if df.isnull().sum().sum() > 0:
        errores.append(f"NULOS POST-FEATURES: {int(df.isnull().sum().sum())}")
    if C.TARGET not in df.columns:
        errores.append(f"TARGET '{C.TARGET}' ausente en features")
    faltantes = set(C.FEATURE_COLS) - set(df.columns)
    if faltantes:
        errores.append(f"FEATURES FALTANTES: {faltantes}")
    if errores:
        raise ValueError("VALIDACIÓN ETAPA 2 FALLIDA:\n" + "\n".join(errores))
    log.info("✓ Validación OK: %d filas | %d columnas", *df.shape)


def run() -> pd.DataFrame:
    """Ejecuta la etapa de feature engineering."""
    log.info("=== ETAPA 2: FEATURES ===")
    if not C.CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(f"Etapa 1 no completada: {C.CLEAN_DATA_PATH}")

    df = pd.read_csv(C.CLEAN_DATA_PATH)
    log.info("Cargado: %d filas x %d columnas", *df.shape)

    df = construir_features(df)
    cols_finales = [c for c in [C.ID_COL, C.TARGET] + C.FEATURE_COLS if c in df.columns]
    df_out = df[cols_finales].copy()

    validar_salida(df_out)
    df_out.to_csv(C.FEATURES_PATH, index=False)
    log.info("Artefacto guardado: %s", C.FEATURES_PATH)
    log.info("=== ETAPA 2 COMPLETADA ===")
    return df_out


if __name__ == "__main__":
    run()
