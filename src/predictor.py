"""Model loader and inference service for the PyTorch (.pth) churn model."""

from pathlib import Path
from typing import Any, Dict
import torch

from src.model import ChurnMLP, transform_single_record


class ChurnPredictor:
    """Loads a self-contained PyTorch .pth checkpoint and runs order cancellation inference."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found at: {self.model_path}")

        self.checkpoint: Dict[str, Any] = torch.load(
            self.model_path, map_location=torch.device("cpu"), weights_only=False
        )
        self.model = ChurnMLP(
            input_dim=self.checkpoint["input_dim"],
            hidden_dims=self.checkpoint.get("hidden_dims", [64, 32]),
        )
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()

    @property
    def metrics(self) -> Dict[str, Any]:
        return self.checkpoint.get("metrics", {})

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run preprocessing and PyTorch inference for a single order payload."""
        features = transform_single_record(payload, self.checkpoint)
        tensor_x = torch.from_numpy(features).unsqueeze(0)

        with torch.no_grad():
            logit = self.model(tensor_x)
            prob = float(torch.sigmoid(logit).item())

        predicted_status = 1 if prob >= 0.5 else 0
        status_label = "Berisiko Dibatalkan" if predicted_status == 1 else "Cenderung Selesai"

        if prob >= 0.65:
            risk_level = "Tinggi"
            recommendation = (
                "Hubungi pelanggan untuk konfirmasi pesanan sebelum dapur memasak, "
                "prioritaskan alokasi driver, dan sesuaikan estimasi ETA."
            )
        elif prob >= 0.40:
            risk_level = "Sedang"
            recommendation = (
                "Pantau antrean dapur dan ketersediaan driver; kirim pembaruan "
                "estimasi waktu tiba (ETA) secara proaktif kepada pelanggan."
            )
        else:
            risk_level = "Rendah"
            recommendation = "Pesanan aman diproses sesuai alur operasional standar."

        return {
            "predicted_status": predicted_status,
            "status_label": status_label,
            "cancellation_probability": round(prob, 4),
            "probability_percent": round(prob * 100, 2),
            "risk_level": risk_level,
            "recommendation": recommendation,
        }
