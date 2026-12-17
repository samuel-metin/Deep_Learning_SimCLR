"""API HTTP d'inférence (FastAPI) autour de predict.Predictor.

Lancement (depuis la racine du projet) :
    uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000

Configuration par variables d'environnement :
    SIMCLR_CKPT         checkpoint d'inférence (défaut : ckpt/simclr_linear_probe.pt)
    MIN_CONFIDENCE      sous ce seuil, la prédiction est marquée "uncertain" (défaut : 0.3)
    MAX_UPLOAD_MB       taille max d'un fichier envoyé (défaut : 10)
    MAX_BATCH           nombre max d'images par requête batch (défaut : 32)

Documentation interactive : http://localhost:8000/docs
"""
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from predict import Predictor

ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = Path(os.environ.get("SIMCLR_CKPT", ROOT / "ckpt" / "simclr_linear_probe.pt"))
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", 0.3))
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", 10)) * 1024 * 1024)
MAX_BATCH = int(os.environ.get("MAX_BATCH", 32))

# Protection contre les « decompression bombs » (images minuscules en octets, énormes en pixels).
Image.MAX_IMAGE_PIXELS = 50_000_000


class ClassScore(BaseModel):
    label: str
    probability: float


class Prediction(BaseModel):
    filename: str | None
    label: str           # meilleure classe
    confidence: float    # sa probabilité
    uncertain: bool      # confidence < MIN_CONFIDENCE : probablement hors des 10 classes CIFAR-10
    topk: list[ClassScore]


state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Modèle chargé une seule fois au démarrage, partagé par toutes les requêtes.
    state["predictor"] = Predictor(CKPT_PATH)
    yield
    state.clear()


app = FastAPI(
    title="SimCLR CIFAR-10 classifier",
    description="Encodeur ResNet-18 pré-entraîné par SimCLR + linear probe entraîné sur 100 labels. "
                "Reconnaît les 10 classes CIFAR-10 uniquement.",
    version="1.0.0",
    lifespan=lifespan,
)


async def read_image(file: UploadFile) -> Image.Image:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{file.filename} : fichier trop gros (max {MAX_UPLOAD_BYTES // 2**20} Mo)")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()  # décode maintenant pour attraper les fichiers corrompus ici
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(400, f"{file.filename} : image illisible ({e.__class__.__name__})")
    return img


def to_prediction(filename, preds) -> Prediction:
    label, confidence = preds[0]
    return Prediction(
        filename=filename,
        label=label,
        confidence=confidence,
        uncertain=confidence < MIN_CONFIDENCE,
        topk=[ClassScore(label=c, probability=p) for c, p in preds],
    )


@app.get("/health")
def health():
    return {"status": "ok", "device": state["predictor"].device}


@app.get("/info")
def info():
    p = state["predictor"]
    return {
        "checkpoint": CKPT_PATH.name,
        "classes": p.classes,
        "min_confidence": MIN_CONFIDENCE,
        "max_upload_mb": MAX_UPLOAD_BYTES / 2**20,
        "max_batch": MAX_BATCH,
    }


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...), topk: int = Query(3, ge=1, le=10)):
    img = await read_image(file)
    # Inférence dans un thread pour ne pas bloquer la boucle asyncio.
    preds = await run_in_threadpool(state["predictor"].predict, img, topk)
    return to_prediction(file.filename, preds)


@app.post("/predict/batch", response_model=list[Prediction])
async def predict_batch(files: list[UploadFile] = File(...), topk: int = Query(3, ge=1, le=10)):
    if len(files) > MAX_BATCH:
        raise HTTPException(413, f"trop d'images ({len(files)}), max {MAX_BATCH}")
    images = [await read_image(f) for f in files]
    preds = await run_in_threadpool(state["predictor"].predict_batch, images, topk)
    return [to_prediction(f.filename, p) for f, p in zip(files, preds)]
