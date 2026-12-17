# Image d'inférence CPU : API FastAPI + encodeur SimCLR + linear probe.
#
# Build (depuis la racine du projet, après avoir lancé src/train_probe.py) :
#   docker build -t simclr-api .
# Run :
#   docker run --rm -p 8000:8000 simclr-api
#   -> http://localhost:8000/docs
# Utiliser un autre checkpoint sans rebuild :
#   docker run --rm -p 8000:8000 -v ./ckpt:/models -e SIMCLR_CKPT=/models/autre.pt simclr-api

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que requirements-api.txt ne change pas.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Code d'inférence uniquement (pas les scripts d'entraînement).
COPY src/api.py src/predict.py src/models.py src/transforms.py ./src/
COPY ckpt/simclr_linear_probe.pt ./ckpt/

# Utilisateur non-root.
RUN useradd --create-home --uid 1000 app
USER app

ENV SIMCLR_CKPT=/app/ckpt/simclr_linear_probe.pt
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
