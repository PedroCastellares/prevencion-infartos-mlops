"""
generar_preprocesamiento.py — Guarda los parámetros exactos de preprocesamiento (Tema 5).
Garantiza que la API transforme cada asegurado exactamente igual que el pipeline.
"""
import json
import pandas as pd
import numpy as np
import config as C


def main() -> None:
    df_raw = pd.read_csv(C.RAW_DATA_PATH, sep=";")
    for col in C.COLUMNAS_NUMERICAS:
        df_raw[col] = pd.to_numeric(
            df_raw[col].replace(["NA", "na", "Na", "N/A", ""], np.nan), errors="coerce"
        )

    winsor = {
        col: [
            float(df_raw[col].quantile(C.P_WINSOR_LOW)),
            float(df_raw[col].quantile(C.P_WINSOR_HIGH)),
        ]
        for col in C.COLUMNAS_WINSORIZAR
    }

    params = {
        "winsorizacion": winsor,
        "mapa_estado_civil": C.MAPA_ESTADO_CIVIL,
        "mapa_tipo_trabajo": C.MAPA_TIPO_TRABAJO,
        "features_orden": C.FEATURE_COLS,
    }

    with open(C.PREPRO_PATH, "w") as f:
        json.dump(params, f, indent=2)
    print(f"Parámetros de preprocesamiento guardados en: {C.PREPRO_PATH}")


if __name__ == "__main__":
    main()
