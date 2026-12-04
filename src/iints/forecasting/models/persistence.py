"""Model 0 — Persistence Baseline (`iints-persistence-glucose-v1`).

Predicts that glucose at `t + horizon` equals the latest valid CGM observation `G_t`.
Requires zero learned parameters and serves as the mandatory minimal benchmark floor.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

import numpy as np

from iints.forecasting.models.base import WindowForecaster

__all__ = ["PersistencePredictor"]


class PersistencePredictor(WindowForecaster):
    model_id = "iints-persistence-glucose-v1"
    architecture: Literal["persistence"] = "persistence"

    def __init__(self, model_id: str = "iints-persistence-glucose-v1") -> None:
        self.model_id = model_id
        self._input_length: Optional[int] = None
        self._conformal_state = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "PersistencePredictor":
        arr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        if arr.ndim not in (2, 3) or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError("X_train must be non-empty 2-D or 3-D with at least 1 historical step.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("PersistencePredictor.fit received non-finite training CGM values.")
        self._input_length = int(arr.shape[1])
        if X_val is not None and y_val is not None and len(X_val) > 0:
            xv = np.asarray(X_val, dtype=float)
            yv = np.asarray(y_val, dtype=float).ravel()
            if np.all(np.isfinite(xv)) and np.all(np.isfinite(yv)) and len(xv) == len(yv):
                self.calibrate_conformal(xv, yv, alpha=0.10)
        elif len(arr) == len(y_tr) and np.all(np.isfinite(y_tr)):
            self.calibrate_conformal(arr, y_tr, alpha=0.10)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim not in (2, 3) or arr.shape[1] < 1:
            raise ValueError("X must be 2-D [n_samples, input_length] or 3-D [n_samples, input_length, C].")
        if self._input_length is not None and arr.shape[1] != self._input_length:
            raise ValueError(
                f"PersistencePredictor expected input_length={self._input_length}, got {arr.shape[1]} "
                "(refusing mismatched or target-contaminated input width)."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("PersistencePredictor received non-finite CGM window values.")
        return (arr[:, -1, 0] if arr.ndim == 3 else arr[:, -1]).copy()

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "input_length": self._input_length,
            "conformal_state": self._serialize_conformal(),
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "PersistencePredictor":
        inst = cls(model_id=str(payload.get("model_id", cls.model_id)))
        inst._input_length = payload.get("input_length")
        inst._restore_conformal(payload)
        return inst
