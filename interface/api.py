from __future__ import annotations

from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

app = FastAPI(title="Email Spam Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    prediction: int
    probabilities: dict[str, float]


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models" / "clasfcorreos"

_tokenizer: AutoTokenizer | None = None
_model: AutoModelForSequenceClassification | None = None
_device: torch.device | None = None


def _load_model() -> None:
    global _tokenizer, _model, _device

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en: {MODEL_DIR}. "
            "Asegúrate de ejecutar el notebook y guardar el modelo en models/clasfcorreos."
        )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    _model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    _model.to(_device)
    _model.eval()


@app.on_event("startup")
def startup_event() -> None:
    _load_model()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _tokenizer is None or _model is None or _device is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")

    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío")

    with torch.no_grad():
        encoded = _tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )
        encoded = {k: v.to(_device) for k, v in encoded.items()}

        outputs = _model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().tolist()

    pred = int(max(range(len(probs)), key=lambda i: probs[i]))
    label = "spam" if pred == 1 else "ham"

    return PredictResponse(
        label=label,
        prediction=pred,
        probabilities={"ham": float(probs[0]), "spam": float(probs[1])},
    )
