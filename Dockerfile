FROM python:3.11-slim

LABEL maintainer="Pedro Castellares - MLOps Prevencion Infartos"
LABEL description="API REST de prediccion de riesgo de infarto en asegurados"
LABEL version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    pandas>=1.5 \
    numpy>=1.23 \
    scikit-learn==1.9.1 \
    xgboost>=2.0 \
    fastapi>=0.100 \
    "uvicorn[standard]>=0.22" \
    pydantic>=2.0 \
    httpx>=0.24

COPY api/ ./api/
COPY config.py .
COPY artifacts/modelo.pkl ./artifacts/
COPY artifacts/metrics.json ./artifacts/
COPY artifacts/preprocesamiento.json ./artifacts/
COPY models/ ./models/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
