"""api/app.py — API REST FastAPI para el sistema de Prevención de Infartos."""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import PacienteInput, PrediccionOutput, HealthResponse
from api.predictor import predictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | API | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Iniciando API y cargando modelo de Prevención de Infartos...")
    predictor.cargar()
    log.info("API lista para recibir solicitudes.")
    yield
    log.info("Cerrando API.")


app = FastAPI(
    title="API Prevención de Infartos en Asegurados",
    description="Servicio MLOps de predicción de riesgo cardiovascular para gestión preventiva de asegurados.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Info"])
def root():
    return {
        "api": "Prevención de Infartos en Asegurados",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "prediccion": "POST /predecir",
    }


@app.get("/health", response_model=HealthResponse, tags=["Salud"])
def health():
    if predictor.modelo is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    return HealthResponse(
        status="ok",
        modelo=type(predictor.modelo).__name__,
        version="1.0.0",
        recall_entrenamiento=float(predictor.metricas.get("recall", 0.0)),
    )


@app.post("/predecir", response_model=PrediccionOutput, tags=["Predicción"])
def predecir(paciente: PacienteInput):
    try:
        resultado = predictor.predecir(paciente.model_dump())
        log.info("Predicción -> score=%.4f | decision=%s", resultado["score_riesgo"], resultado["decision"])
        return PrediccionOutput(**resultado)
    except Exception as e:
        log.error("Error en predicción: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))
