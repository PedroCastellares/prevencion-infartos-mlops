# prevencion-infartos-mlops

Pipeline End-to-End de MLOps para la **Prevención de Infartos en Asegurados**, desarrollado en GitHub Codespaces.

## Estructura del Proyecto
- `data/`: Dataset crudo versionado con **DVC** (`Dataset_Infartos.csv.dvc`).
- `notebooks/`: Notebook exploratorio de referencia (`Caso Prevención Infartos.ipynb`).
- `src/`: Módulos base reutilizables (carga, preprocesamiento, features, entrenamiento) y scripts de comparación/simulación.
- `pipeline/`: Etapas reproducibles del pipeline (`ingest.py`, `features.py`, `train.py`, `evaluate.py`), tuning + Model Registry (`05_tuning_mlflow.py`, `06_model_registry.py`) y orquestador (`run_pipeline.py`).
- `api/`: Servicio REST con **FastAPI** y validación **Pydantic** (`schemas.py`, `predictor.py`, `app.py`).
- `tests/`: Pruebas unitarias y de integración con **pytest**.
- `artifacts/` y `models/`: Artefactos generados por el pipeline (`modelo.pkl`, `preprocesamiento.json`, `metrics.json`, reportes).

## Ejecución Rápida
1. Instalar dependencias: `pip install -r requirements.txt`
2. Ejecutar pipeline completo: `python run_pipeline.py`
3. Ejecutar pruebas unitarias: `pytest tests/ -v`
4. Levantar API + MLflow con Docker: `docker compose up --build`
