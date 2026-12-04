import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import codificar_edad, codificar_glucosa, codificar_imc, codificar_categoricas


def test_codificar_edad_rangos_clinicos():
    df = pd.DataFrame({"Edad": [3, 8, 12, 20, 45, 68]})
    r = codificar_edad(df)
    assert r["Edad_Encoded"].tolist() == [1, 2, 3, 4, 5, 6]


def test_codificar_glucosa_niveles():
    df = pd.DataFrame({"Promedio_nivel_glucosa": [85.0, 112.0, 165.0]})
    r = codificar_glucosa(df)
    assert r["Gluocosa_Encoded"].tolist() == [1, 2, 3]


def test_codificar_imc_oms():
    df = pd.DataFrame({"IMC": [17.0, 22.0, 27.5, 34.0]})
    r = codificar_imc(df)
    assert r["IMC_Encoded"].tolist() == [1, 2, 3, 4]


def test_codificar_categoricas_mapeo():
    df = pd.DataFrame({
        "Estados_civil": ["Si", "No", ""],
        "Tipo_trabajo": ["Emprendedor", "Empresa_privada", "En_gobierno"],
    })
    r = codificar_categoricas(df)
    assert r["Estado_Encoded"].tolist() == [1, 2, 2]
    assert r["TipoTrabajo_Encoded"].tolist() == [1, 2, 3]
