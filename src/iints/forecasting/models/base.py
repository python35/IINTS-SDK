"""Base interface for `iints.forecasting` short-term glucose predictors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np

from iints.forecasting.schemas import PredictionRecord

__all__ = ["WindowForecaster"]


class WindowForecaster(ABC):
    """Standardized interface mapping shape ``(N, L)`` CGM windows to ``(N,)`` predictions."""

    model_id: str = "iints-abstract-forecaster"
    architecture: Literal["persistence", "ridge", "gru", "tcn"] = "persistence"

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "WindowForecaster":
        """Fit preprocessing and model weights strictly on `train` (tuning on `val` only)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict future glucose in mg/dL for ``X`` of shape ``(N, L)``."""

    @abstractmethod
    def to_checkpoint_dict(self) -> Dict[str, Any]:
        """Serialize deterministic model state for the Model Registry."""

    @classmethod
    @abstractmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "WindowForecaster":
        """Reconstruct a fitted forecaster from a saved checkpoint dict."""

    def predict_records(
        self,
        X: np.ndarray,
        timestamps: Sequence[str],
        *,
        horizon_minutes: int = 30,
        input_qualities: Optional[Sequence[Literal["complete", "locf_imputed", "degraded"]]] = None,
    ) -> List[PredictionRecord]:
        preds = self.predict(X)
        if len(preds) != len(timestamps):
            raise ValueError("Length mismatch between X rows and timestamps.")
        records: List[PredictionRecord] = []
        for idx, (ts, val) in enumerate(zip(timestamps, preds)):
            qual: Literal["complete", "locf_imputed", "degraded"] = (
                input_qualities[idx] if input_qualities is not None else "complete"
            )
            records.append(
                PredictionRecord(
                    model_id=self.model_id,
                    timestamp=str(ts),
                    prediction_horizon_minutes=int(horizon_minutes),
                    predicted_glucose_mgdl=round(float(val), 2),
                    input_quality=qual,
                    source="research_model",
                    clinical_use=False,
                )
            )
        return records

    def save_checkpoint(self, path: Path) -> Path:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_checkpoint_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path
