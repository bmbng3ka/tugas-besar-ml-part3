"""PyTorch model architecture and preprocessing utilities for Order Cancellation Prediction."""

from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn


NUM_COLS: List[str] = [
    "Distance_km",
    "Order_Hour",
    "Estimated_Prep_Time",
    "Estimated_Delivery_Time",
    "Prev_Cancellations",
    "Order_Value_IDR",
]

CAT_COLS: List[str] = ["Weather", "Traffic_Level", "Payment_Method"]

VALID_WEATHER = ["Clear", "Cloudy", "Rainy", "Stormy"]
VALID_TRAFFIC = ["High", "Low", "Medium"]
VALID_PAYMENT = ["COD", "Card", "E-Wallet"]


class ChurnMLP(nn.Module):
    """Multi-Layer Perceptron for binary order cancellation prediction."""

    def __init__(self, input_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__()
        dims = hidden_dims or [64, 32]
        self.net = nn.Sequential(
            nn.Linear(input_dim, dims[0]),
            nn.BatchNorm1d(dims[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(dims[0], dims[1]),
            nn.BatchNorm1d(dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dims[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def transform_single_record(payload: Dict[str, Any], metadata: Dict[str, Any]) -> np.ndarray:
    """Transform a single raw order dictionary into the scaled & one-hot encoded feature vector."""
    num_vals = np.array([float(payload[col]) for col in metadata["num_cols"]], dtype=np.float32)
    mean = np.array(metadata["scaler_mean"], dtype=np.float32)
    scale = np.array(metadata["scaler_scale"], dtype=np.float32)
    scaled_num = (num_vals - mean) / scale

    cat_encoded: List[float] = []
    for col, categories in zip(metadata["cat_cols"], metadata["ohe_categories"]):
        val = str(payload[col])
        if val not in categories:
            raise ValueError(f"Invalid value '{val}' for '{col}'. Expected one of {categories}.")
        # drop='first' skips index 0
        for cat in categories[1:]:
            cat_encoded.append(1.0 if val == cat else 0.0)

    return np.concatenate([scaled_num, np.array(cat_encoded, dtype=np.float32)], axis=0)
