import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.app import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


PACIENTE_ALTO_RIESGO = {
    "Edad": 72,
    "Flag_hipertension": 1,
    "Flag_problem_cardiaco": 1,
    "Estados_civil": "Si",
    "Tipo_trabajo": "Empresa_privada",
    "Promedio_nivel_glucosa": 210.0,
    "IMC": 34.5,
}

PACIENTE_BAJO_RIESGO = {
    "Edad": 25,
    "Flag_hipertension": 0,
    "Flag_problem_cardiaco": 0,
    "Estados_civil": "No",
    "Tipo_trabajo": "Emprendedor",
    "Promedio_nivel_glucosa": 85.0,
    "IMC": 22.0,
}


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "modelo" in data


def test_root_info(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["docs"] == "/docs"


def test_predecir_alto_riesgo(client):
    r = client.post("/predecir", json=PACIENTE_ALTO_RIESGO)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "INTERVENCION_INMEDIATA"
    assert body["nivel_riesgo"] in {"ALTO", "MUY ALTO"}


def test_predecir_bajo_riesgo(client):
    r = client.post("/predecir", json=PACIENTE_BAJO_RIESGO)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "CONTROL_RUTINARIO"
    assert body["nivel_riesgo"] == "BAJO"


def test_alto_riesgo_mayor_que_bajo_riesgo(client):
    alto = client.post("/predecir", json=PACIENTE_ALTO_RIESGO).json()
    bajo = client.post("/predecir", json=PACIENTE_BAJO_RIESGO).json()
    assert alto["score_riesgo"] > bajo["score_riesgo"] + 0.30


def test_validacion_pydantic_edad_invalida(client):
    bad = PACIENTE_BAJO_RIESGO.copy()
    bad["Edad"] = -10
    r = client.post("/predecir", json=bad)
    assert r.status_code == 422


def test_validacion_pydantic_glucosa_invalida(client):
    bad = PACIENTE_BAJO_RIESGO.copy()
    bad["Promedio_nivel_glucosa"] = -50
    r = client.post("/predecir", json=bad)
    assert r.status_code == 422


def test_swagger_ui_disponible(client):
    r = client.get("/docs")
    assert r.status_code == 200
