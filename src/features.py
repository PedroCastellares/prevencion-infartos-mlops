"""features.py — Ingeniería de características clínicas para Prevención de Infartos."""
import logging
import numpy as np
import pandas as pd
import config as C

logger = logging.getLogger(__name__)


def codificar_edad(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa Edad en 6 etapas de ciclo de vida (regla clínica del notebook)."""
    df = df.copy()
    condiciones = [
        df["Edad"] < 5,
        (df["Edad"] >= 5) & (df["Edad"] <= 11),
        (df["Edad"] >= 12) & (df["Edad"] <= 13),
        (df["Edad"] >= 14) & (df["Edad"] <= 26),
        (df["Edad"] >= 27) & (df["Edad"] <= 59),
        df["Edad"] >= 60,
    ]
    valores = [1, 2, 3, 4, 5, 6]
    df["Edad_Encoded"] = np.select(condiciones, valores, default=5).astype(int)
    return df


def codificar_glucosa(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica Promedio_nivel_glucosa en Normal (1), Prediabetes (2) y Diabetes (3)."""
    df = df.copy()
    condiciones = [
        df["Promedio_nivel_glucosa"] < 100,
        (df["Promedio_nivel_glucosa"] >= 100) & (df["Promedio_nivel_glucosa"] <= 125),
        df["Promedio_nivel_glucosa"] >= 126,
    ]
    valores = [1, 2, 3]
    df["Gluocosa_Encoded"] = np.select(condiciones, valores, default=1).astype(int)
    return df


def codificar_imc(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica IMC según rangos OMS: Bajo Peso (1), Saludable (2), Sobrepeso (3), Obesidad (4)."""
    df = df.copy()
    condiciones = [
        df["IMC"] < 18.5,
        (df["IMC"] >= 18.5) & (df["IMC"] < 25.0),
        (df["IMC"] >= 25.0) & (df["IMC"] < 30.0),
        df["IMC"] >= 30.0,
    ]
    valores = [1, 2, 3, 4]
    df["IMC_Encoded"] = np.select(condiciones, valores, default=2).astype(int)
    return df


def codificar_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica Estados_civil y Tipo_trabajo según el diccionario del caso."""
    df = df.copy()
    estado_limpio = df["Estados_civil"].fillna("").astype(str).str.strip()
    trabajo_limpio = df["Tipo_trabajo"].fillna("").astype(str).str.strip()

    df["Estado_Encoded"] = estado_limpio.map(C.MAPA_ESTADO_CIVIL).fillna(2).astype(int)
    df["TipoTrabajo_Encoded"] = trabajo_limpio.map(C.MAPA_TIPO_TRABAJO).fillna(4).astype(int)
    return df


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas las transformaciones de feature engineering."""
    df = codificar_edad(df)
    df = codificar_glucosa(df)
    df = codificar_imc(df)
    df = codificar_categoricas(df)
    logger.info("Feature engineering completado. Columnas generadas: %s", C.FEATURE_COLS)
    return df
