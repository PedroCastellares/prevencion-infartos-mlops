import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing import limpiar_valores_invalidos, winsorizar_columnas, imputar_nulos


def test_limpiar_valores_invalidos_convierte_strings():
    df = pd.DataFrame({
        "IMC": ["24.5", "NA", "31.2", "N/A"],
        "Promedio_nivel_glucosa": ["95.0", "", "140.2", "110.0"],
        "Edad": [45, 60, 30, 50],
    })
    r = limpiar_valores_invalidos(df)
    assert r["IMC"].isnull().sum() == 2
    assert r["Promedio_nivel_glucosa"].isnull().sum() == 1


def test_limpiar_valores_invalidos_conserva_numericos():
    df = pd.DataFrame({
        "IMC": ["22.0", "28.5", "33.1"],
        "Promedio_nivel_glucosa": ["88.0", "105.0", "180.0"],
        "Edad": [25, 45, 70],
    })
    r = limpiar_valores_invalidos(df)
    assert r["IMC"].isnull().sum() == 0
    assert r.loc[0, "IMC"] == 22.0


def test_winsorizar_elimina_outliers():
    df = pd.DataFrame({"IMC": [20.0, 22.0, 24.0, 25.0, 26.0, 27.0, 28.0, 99.0]})
    r = winsorizar_columnas(df, columnas=["IMC"], p_low=0.05, p_high=0.90)
    assert r["IMC"].max() < 99.0


def test_winsorizar_conserva_distribucion_normal():
    df = pd.DataFrame({"IMC": [21.0, 22.5, 24.0, 25.5, 27.0, 28.5, 30.0]})
    r = winsorizar_columnas(df, columnas=["IMC"])
    assert abs(r["IMC"].mean() - df["IMC"].mean()) < 0.5


def test_imputar_nulos_mediana():
    df = pd.DataFrame({"IMC": [20.0, 25.0, np.nan, 30.0, np.nan]})
    r = imputar_nulos(df, {"IMC": "median"})
    assert r["IMC"].isnull().sum() == 0
    assert r.loc[2, "IMC"] == 25.0
