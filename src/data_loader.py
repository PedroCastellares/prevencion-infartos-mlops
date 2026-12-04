"""data_loader.py — Carga y validación del dataset de Prevención de Infartos."""
import logging
from pathlib import Path
import pandas as pd
import config as C

logger = logging.getLogger(__name__)


def cargar_datos(ruta: str | Path = C.RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el CSV de asegurados y valida que existan las columnas requeridas."""
    path = Path(ruta)
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {path}")

    logger.info("Cargando datos desde %s", path)
    df = pd.read_csv(path, sep=";")

    faltantes = set(C.COLUMNAS_REQUERIDAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Columnas faltantes en el dataset: {faltantes}")

    logger.info("Dataset cargado: %d filas x %d columnas", *df.shape)
    logger.info("Distribución %s: %s", C.TARGET, df[C.TARGET].value_counts().to_dict())
    return df
