"""api/schemas.py — Modelos Pydantic para validación de entrada y salida de la API."""
from typing import Literal
from pydantic import BaseModel, Field


class PacienteInput(BaseModel):
    """Datos clínicos y demográficos del asegurado para evaluar riesgo de infarto."""

    Edad: float = Field(..., ge=0, le=120, description="Edad del asegurado en años")
    Flag_hipertension: int = Field(..., ge=0, le=1, description="1 = Con hipertensión, 0 = Sin hipertensión")
    Flag_problem_cardiaco: int = Field(..., ge=0, le=1, description="1 = Con problemas cardíacos, 0 = Sin problemas")
    Estados_civil: str = Field(..., description="Si = Casado, No = No casado")
    Tipo_trabajo: str = Field(..., description="Emprendedor | Empresa_privada | En_gobierno | Nunca_trabajo | cuidar_ninos")
    Promedio_nivel_glucosa: float = Field(..., gt=0, le=600, description="Nivel promedio de glucosa en sangre (mg/dL)")
    IMC: float = Field(..., gt=5.0, le=100.0, description="Índice de Masa Corporal (kg/m2)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Edad": 68,
                "Flag_hipertension": 1,
                "Flag_problem_cardiaco": 1,
                "Estados_civil": "Si",
                "Tipo_trabajo": "Empresa_privada",
                "Promedio_nivel_glucosa": 185.5,
                "IMC": 32.4,
            }
        }
    }


class PrediccionOutput(BaseModel):
    """Respuesta estructurada de la API de Prevención de Infartos."""

    score_riesgo: float
    decision: Literal["INTERVENCION_INMEDIATA", "SEGUIMIENTO_PREVENTIVO", "CONTROL_RUTINARIO"]
    nivel_riesgo: Literal["BAJO", "MODERADO", "ALTO", "MUY ALTO"]
    probabilidad_infarto: float
    umbral_usado: float
    modelo: str


class HealthResponse(BaseModel):
    """Respuesta del endpoint de salud /health."""

    status: str
    modelo: str
    version: str
    recall_entrenamiento: float
