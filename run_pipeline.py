"""
run_pipeline.py — Orquestador secuencial del pipeline completo (Temas 1-4).
Uso: python run_pipeline.py
"""
import sys
import logging
import time
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline.ingest as etapa1
import pipeline.features as etapa2
import pipeline.train as etapa3
import pipeline.evaluate as etapa4
import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | PIPELINE | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(C.LOG_PATH),
    ],
    force=True,
)
log = logging.getLogger("orquestador")


def ejecutar_etapa(nombre: str, funcion) -> dict:
    inicio = time.time()
    log.info(">>> Iniciando: %s", nombre)
    try:
        funcion()
        dur = round(time.time() - inicio, 2)
        log.info("<<< Completada: %s (%.2fs)", nombre, dur)
        return {"etapa": nombre, "estado": "OK", "duracion_s": dur}
    except Exception as e:
        dur = round(time.time() - inicio, 2)
        log.error("XXX FALLO: %s (%.2fs) -> Motivo: %s", nombre, dur, str(e))
        return {"etapa": nombre, "estado": "FALLO", "duracion_s": dur, "error": str(e)}


def main():
    inicio_total = time.time()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.info("=" * 60)
    log.info(" PIPELINE PREVENCIÓN DE INFARTOS — %s", ts)
    log.info(" Versión: %s", C.MLFLOW_RUN_NAME)
    log.info("=" * 60)

    etapas = [
        ("Etapa 1: Ingestión", etapa1.run),
        ("Etapa 2: Features", etapa2.run),
        ("Etapa 3: Entrenamiento", etapa3.run),
        ("Etapa 4: Evaluación", etapa4.run),
    ]

    resumen = []
    for nombre, funcion in etapas:
        res = ejecutar_etapa(nombre, funcion)
        resumen.append(res)
        if res["estado"] == "FALLO":
            log.error("Pipeline detenido en: %s", nombre)
            sys.exit(1)

    dur_total = round(time.time() - inicio_total, 2)
    log.info("=" * 60)
    log.info(" PIPELINE COMPLETADO EN %.2f segundos", dur_total)
    log.info("=" * 60)
    for r in resumen:
        log.info(" [OK] %-28s (%.2f s)", r["etapa"], r["duracion_s"])

    if C.METRICS_PATH.exists():
        with open(C.METRICS_PATH) as f:
            m = json.load(f)
        log.info(" MÉTRICAS FINALES:")
        log.info("   Modelo  : %s", m.get("modelo", "?"))
        log.info("   Recall  : %.4f (umbral: %.2f)", m["recall"], C.RECALL_MINIMO)
        log.info("   F1-Score: %.4f | ROC-AUC: %.4f", m["f1"], m["roc_auc"])
        log.info("   FN      : %d infartos no detectados", m["FN"])
        log.info("   Costo   : $%s USD", f"{m['costo_estimado']:,}")


if __name__ == "__main__":
    main()
