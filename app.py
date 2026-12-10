"""FastAPI application serving the PyTorch (.pth) Order Cancellation model and Vue.js UI."""

import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.predictor import ChurnPredictor
from src.schemas import OrderPredictRequest, OrderPredictResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "model" / "model_churn.pth"))
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Food Delivery Order Cancellation Prediction API",
    description="REST API berbasis FastAPI dan PyTorch (.pth) untuk memprediksi potensi pembatalan pesanan.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: ChurnPredictor | None = None


def get_predictor() -> ChurnPredictor:
    global predictor
    if predictor is None:
        predictor = ChurnPredictor(MODEL_PATH)
    return predictor


@app.on_event("startup")
def load_model_on_startup() -> None:
    if MODEL_PATH.exists():
        get_predictor()


@app.get("/api/health")
def health_check() -> dict:
    """Health check endpoint returning model status and evaluation metrics."""
    try:
        pred = get_predictor()
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_file": MODEL_PATH.name,
            "framework": "PyTorch (.pth)",
            "metrics": pred.metrics,
        }
    except FileNotFoundError as exc:
        return {
            "status": "degraded",
            "model_loaded": False,
            "error": str(exc),
        }


@app.post("/api/predict", response_model=OrderPredictResponse)
def predict_order(request: OrderPredictRequest) -> OrderPredictResponse:
    """Predict order cancellation probability and risk level."""
    try:
        pred = get_predictor()
        result = pred.predict(request.model_dump())
        return OrderPredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))
