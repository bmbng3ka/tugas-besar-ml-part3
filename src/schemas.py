"""Pydantic request and response schemas for the Order Cancellation Prediction API."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator


class OrderPredictRequest(BaseModel):
    """Input payload matching the 9 features from Food Delivery Order & Cancellation Dataset."""

    Distance_km: float = Field(..., gt=0, le=100, description="Jarak pengantaran dalam km")
    Order_Hour: int = Field(..., ge=0, le=23, description="Jam pemesanan (0-23)")
    Estimated_Prep_Time: int = Field(..., gt=0, le=180, description="Estimasi waktu persiapan (menit)")
    Estimated_Delivery_Time: int = Field(..., gt=0, le=300, description="Total estimasi waktu pengantaran (menit)")
    Weather: Literal["Clear", "Cloudy", "Rainy", "Stormy"] = Field(..., description="Kondisi cuaca")
    Traffic_Level: Literal["Low", "Medium", "High"] = Field(..., description="Tingkat kepadatan lalu lintas")
    Payment_Method: Literal["E-Wallet", "COD", "Card"] = Field(..., description="Metode pembayaran")
    Prev_Cancellations: int = Field(..., ge=0, le=50, description="Jumlah pembatalan sebelumnya oleh pelanggan")
    Order_Value_IDR: int = Field(..., gt=0, le=50000000, description="Nilai pesanan dalam Rupiah (IDR)")

    @model_validator(mode="after")
    def validate_delivery_time(self) -> "OrderPredictRequest":
        if self.Estimated_Delivery_Time < self.Estimated_Prep_Time:
            raise ValueError("Estimated_Delivery_Time must be >= Estimated_Prep_Time.")
        return self


class OrderPredictResponse(BaseModel):
    """Prediction response with probability, risk tier, and actionable recommendation."""

    predicted_status: int = Field(..., description="0 = Cenderung Selesai, 1 = Berisiko Dibatalkan")
    status_label: str
    cancellation_probability: float = Field(..., description="Probabilitas pembatalan (0-1)")
    probability_percent: float = Field(..., description="Persentase probabilitas pembatalan (0-100)")
    risk_level: Literal["Rendah", "Sedang", "Tinggi"]
    recommendation: str
