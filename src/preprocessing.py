"""preprocessing.py — Limpieza, winsorización, imputación determinista y balanceo."""
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import config as C

logger = logging.getLogger(__name__)


def limpiar_valores_invalidos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte strings 'NA'/'N/A'/vacíos a NaN en variables numéricas y limpia espacios."""
    df = df.copy()
    for col in C.COLUMNAS_NUMERICAS:
        if col in df.columns:
            antes = df[col].astype(str).str.strip().str.upper().isin(["NA", "N/A", "NAN", ""]).sum()
            df[col] = df[col].replace(["NA", "na", "Na", "N/A", ""], np.nan)
            df[col] = pd.to_numeric(df[col], errors="coerce")
            logger.info("%s: %d valores inválidos convertidos a NaN", col, antes)

    for col in ["Estados_civil", "Tipo_trabajo", "Genero", "Zona_residencia", "Flag_fumador"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    return df


def winsorizar_columnas(
    df: pd.DataFrame,
    columnas: list[str] | None = None,
    p_low: float = C.P_WINSOR_LOW,
    p_high: float = C.P_WINSOR_HIGH,
) -> pd.DataFrame:
    """Aplica winsorization a percentiles definidos para acotar valores extremos."""
    df = df.copy()
    for col in columnas or C.COLUMNAS_WINSORIZAR:
        if col in df.columns and df[col].notna().any():
            lower, upper = df[col].quantile(p_low), df[col].quantile(p_high)
            n = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower=lower, upper=upper)
            logger.info("%s: %d outliers tratados [%.2f, %.2f]", col, n, lower, upper)
    return df


def imputar_nulos(df: pd.DataFrame, estrategias: dict[str, str] | None = None) -> pd.DataFrame:
    """Imputa nulos de forma determinista (mediana por defecto) para consistencia en producción."""
    df = df.copy()
    defaults = {
        "IMC": "median",
        "Promedio_nivel_glucosa": "median",
        "Edad": "median",
        "Flag_hipertension": "mode",
        "Flag_problem_cardiaco": "mode",
    }
    for col, strategy in (estrategias or defaults).items():
        if col in df.columns and df[col].isnull().sum() > 0:
            n = int(df[col].isnull().sum())
            if strategy == "median":
                val = float(df[col].median())
            elif strategy == "mean":
                val = float(df[col].mean())
            else:
                val = df[col].mode()[0]
            df[col] = df[col].fillna(val)
            logger.info("%s: %d nulos imputados con %s (%.4f)", col, n, strategy, val)
    return df


def dividir_y_balancear(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = C.TEST_SIZE,
    tecnica: str = C.TECNICA_BALANCEO,
    random_state: int = C.RANDOM_STATE,
) -> tuple:
    """División estratificada train/test + balanceo de clases."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info("Split estratificado: train=%d | test=%d", len(y_train), len(y_test))

    sampler_map = {
        "smote": SMOTE(k_neighbors=3, random_state=random_state),
        "undersampling": RandomUnderSampler(random_state=random_state),
        "oversampling": RandomOverSampler(random_state=random_state),
    }
    sampler = sampler_map.get(tecnica, RandomUnderSampler(random_state=random_state))
    X_bal, y_bal = sampler.fit_resample(X_train, y_train)
    logger.info("Balanceo (%s): antes=%d -> después=%d", tecnica, len(y_train), len(y_bal))
    return X_bal, X_test, y_bal, y_test
