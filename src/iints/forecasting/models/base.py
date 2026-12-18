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
    architecture: Literal["persistence", "ridge", "gru", "tcn", "atcn", "qctcn", "mini_tcn"] = "persistence"
    _conformal_state: Optional[Dict[str, float]] = None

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

    @staticmethod
    def _window_volatility_scale(X: np.ndarray, rate_ref: float, gamma: float) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        g = arr[:, :, 0] if arr.ndim == 3 else arr
        if g.shape[1] < 2:
            return np.ones(len(g), dtype=np.float64)
        k = min(3, g.shape[1] - 1)
        recent_jump = np.abs(g[:, -1] - g[:, -1 - k]) / float(k)
        return 1.0 + float(gamma) * (recent_jump / max(1e-6, float(rate_ref)))

    def calibrate_conformal(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        *,
        alpha: float = 0.10,
        gamma_rate: float = 0.25,
    ) -> Dict[str, float]:
        """Fit distribution-free locally adaptive split conformal intervals.

        Uses exact finite-sample order statistic :math:`\\lceil (n + 1)(1 - \\alpha) \\rceil / n`
        (Vovk et al., 2005; Lei et al., *JASA* 2018) on rate-scaled nonconformity
        scores :math:`s_i = |y_i - \\hat{f}(x_i)| / (1 + \\gamma |\\nabla G_i| / s_{\\text{rate}})`,
        guaranteeing finite-sample marginal coverage :math:`\\ge 1 - \\alpha` under
        exchangeability without Gaussian residual assumptions.
        """
        if not (0.0 < alpha < 1.0):
            raise ValueError("Conformal miscoverage alpha must lie strictly in (0, 1).")
        x_arr = np.asarray(X_cal, dtype=np.float64)
        y_arr = np.asarray(y_cal, dtype=np.float64).ravel()
        n = int(y_arr.size)
        if n == 0 or len(x_arr) != n:
            raise ValueError("calibrate_conformal requires non-empty matching X_cal and y_cal.")

        g = x_arr[:, :, 0] if x_arr.ndim == 3 else x_arr
        if g.shape[1] >= 2:
            step_diffs = np.abs(np.diff(g, axis=1))
            rate_ref = max(1.0, float(np.median(step_diffs)))
        else:
            rate_ref = 5.0

        sigma_x = self._window_volatility_scale(x_arr, rate_ref, gamma_rate)
        preds = self.predict(x_arr)
        scores = np.abs(y_arr - preds) / sigma_x

        level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / float(n))
        q_hat = float(np.quantile(scores, level, method="higher"))
        state = {
            "alpha": float(alpha),
            "q_hat": q_hat,
            "rate_ref": rate_ref,
            "gamma_rate": float(gamma_rate),
            "n_calibration": float(n),
        }
        self._conformal_state = state
        return dict(state)

    def predict_intervals(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ``(point, lower, upper)`` in mg/dL using calibrated conformal state."""
        preds = self.predict(X)
        state = getattr(self, "_conformal_state", None)
        if not state:
            return preds, None, None
        if alpha is not None and abs(float(alpha) - float(state.get("alpha", 0.10))) > 1e-6:
            raise ValueError(
                f"Conformal state was calibrated at alpha={state.get('alpha')}, "
                f"cannot query uncalibrated alpha={alpha}; call calibrate_conformal(alpha={alpha}) first."
            )
        sigma_x = self._window_volatility_scale(
            X,
            rate_ref=float(state.get("rate_ref", 5.0)),
            gamma=float(state.get("gamma_rate", 0.25)),
        )
        half_width = np.maximum(0.0, float(state["q_hat"]) * sigma_x)
        lower = np.minimum(preds, np.maximum(0.0, preds - half_width))
        upper = np.maximum(preds, preds + half_width)
        return preds, lower, upper

    def _serialize_conformal(self) -> Optional[Dict[str, float]]:
        state = getattr(self, "_conformal_state", None)
        return dict(state) if state is not None else None

    def _restore_conformal(self, payload: Dict[str, Any]) -> None:
        raw = payload.get("conformal_state")
        if isinstance(raw, dict) and "q_hat" in raw:
            self._conformal_state = {str(k): float(v) for k, v in raw.items()}
        else:
            self._conformal_state = None

    def predict_records(
        self,
        X: np.ndarray,
        timestamps: Sequence[str],
        *,
        horizon_minutes: int = 30,
        input_qualities: Optional[Sequence[Literal["complete", "locf_imputed", "degraded"]]] = None,
    ) -> List[PredictionRecord]:
        preds, lower, upper = self.predict_intervals(X)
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
                    lower_90_mgdl=round(float(lower[idx]), 2) if lower is not None else None,
                    upper_90_mgdl=round(float(upper[idx]), 2) if upper is not None else None,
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
