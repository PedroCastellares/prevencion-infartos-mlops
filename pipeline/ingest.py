"""
pipeline/ingest.py — Etapa 1: Ingestión, limpieza y validación de datos.
Entrada: data/Dataset_Infartos.csv
Salida : artifacts/data_clean.csv
"""
import sys
import logging
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.data_loader import cargar_datos
from src.preprocessing import limpiar_valores_invalidos, winsorizar_columnas, imputar_nulos

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | INGEST | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def validar_salida(df: pd.DataFrame) -> None:
    """Valida que el DataFrame limpio cumpla condiciones mínimas antes de continuar."""
    errores = []
    nulos = int(df.isnull().sum().sum())
    if nulos > 0:
        errores.append(f"NULOS: {nulos} valores nulos en data_clean")

    faltantes = set(C.COLUMNAS_REQUERIDAS) - set(df.columns)
    if faltantes:
        errores.append(f"COLUMNAS FALTANTES: {faltantes}")

    vals_target = set(df[C.TARGET].unique())
    if not vals_target.issubset({0, 1}):
        errores.append(f"TARGET no binario: {vals_target}")

    if len(df) < 500:
        errores.append(f"FILAS INSUFICIENTES: {len(df)} (mínimo 500)")

    if errores:
        raise ValueError("VALIDACIÓN ETAPA 1 FALLIDA:\n" + "\n".join(errores))

    log.info("✓ Validación OK: %d filas | 0 nulos | target binario", len(df))


def run() -> pd.DataFrame:
    """Ejecuta la etapa completa de ingestión."""
    log.info("=== ETAPA 1: INGESTIÓN ===")
    df = cargar_datos(C.RAW_DATA_PATH)
    df = limpiar_valores_invalidos(df)
    df = winsorizar_columnas(df)
    df = imputar_nulos(df)
    validar_salida(df)

    df.to_csv(C.CLEAN_DATA_PATH, index=False)
    log.info("Artefacto guardado: %s", C.CLEAN_DATA_PATH)
    log.info("=== ETAPA 1 COMPLETADA ===")
    return df


if __name__ == "__main__":
    run()
