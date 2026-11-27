"""Model 1 — Linear Trend / Ridge Regression Baseline (`iints-ridge-glucose-v1`).

Predicts `G_{t+30}` from standardized 12-sample historical CGM windows:
- Fits `TrainOnlyStandardScaler` strictly on `X_train` (never `val` or `test`).
- Solves closed-form L2-regularized least squares with an unpenalized intercept.
- Selects `alpha` from `alpha_grid` strictly by minimizing MAE on chronological `X_val`
  (never touching the official `test` partition!).
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Sequence

import numpy as np

from iints.forecasting.data.preprocessing import TrainOnlyStandardScaler
from iints.forecasting.models.base import WindowForecaster

__all__ = ["RidgeCGMPredictor"]


class RidgeCGMPredictor(WindowForecaster):
    model_id = "iints-ridge-glucose-v1"
    architecture: Literal["ridge"] = "ridge"

    def __init__(
        self,
        alpha_grid: Sequence[float] = (1e-4, 0.01, 0.1, 1.0, 10.0, 50.0, 200.0, 1000.0),
        model_id: str = "iints-ridge-glucose-v1",
    ) -> None:
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        if not self.alpha_grid or any(a < 0.0 for a in self.alpha_grid):
            raise ValueError("alpha_grid must contain non-negative regularization penalties.")
        self.model_id = model_id
        self.scaler = TrainOnlyStandardScaler()
        self.selected_alpha: float = float(self.alpha_grid[0])
        self.intercept: float = 0.0
        self.coef: Optional[np.ndarray] = None

    @staticmethod
    def _solve_ridge(z_train: np.ndarray, y_train: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
        n, d = z_train.shape
        design = np.column_stack([np.ones(n, dtype=float), z_train])
        pen = float(alpha) * np.eye(d + 1, dtype=float)
        pen[0, 0] = 0.0  # never penalize intercept
        gram = design.T @ design + pen
        rhs = design.T @ y_train
        weights = np.linalg.solve(gram, rhs)
        return float(weights[0]), weights[1:].astype(float)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "RidgeCGMPredictor":
        x_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        if x_tr.ndim != 2 or len(x_tr) != len(y_tr) or len(x_tr) == 0 or x_tr.shape[1] < 1:
            raise ValueError("X_train must be non-empty [N, L] matching y_train [N].")
        if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(y_tr))):
            raise ValueError("RidgeCGMPredictor.fit requires strictly finite X_train and y_train.")

        # Strict train-only normalization
        self.scaler.fit(x_tr)
        z_tr = self.scaler.transform(x_tr)

        if X_val is not None or y_val is not None:
            if X_val is None or y_val is None:
                raise ValueError("Both X_val and y_val must be provided together when using validation tuning.")
            x_v = np.asarray(X_val, dtype=float)
            y_v = np.asarray(y_val, dtype=float).ravel()
            if len(x_v) != len(y_v):
                raise ValueError("X_val and y_val must have matching sample counts.")
            if len(x_v) > 0:
                if x_v.ndim != 2 or x_v.shape[1] != x_tr.shape[1]:
                    raise ValueError(f"X_val must have shape [N_val, {x_tr.shape[1]}], got {x_v.shape}.")
                if not (np.all(np.isfinite(x_v)) and np.all(np.isfinite(y_v))):
                    raise ValueError("RidgeCGMPredictor.fit requires strictly finite X_val and y_val.")
            has_val = len(x_v) > 0
        else:
            has_val = False

        if has_val:
            z_val = self.scaler.transform(x_v)
            best_mae = float("inf")
            best_alpha = float(self.alpha_grid[0])
            best_b0 = 0.0
            best_w = np.zeros(x_tr.shape[1], dtype=float)
            for alpha in self.alpha_grid:
                b0, w = self._solve_ridge(z_tr, y_tr, alpha)
                val_mae = float(np.mean(np.abs((b0 + z_val @ w) - y_v)))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_alpha = float(alpha)
                    best_b0 = b0
                    best_w = w
            self.selected_alpha = best_alpha
            self.intercept = best_b0
            self.coef = best_w
        else:
            # Deterministic default middle penalty when no validation split is supplied
            default_alpha = self.alpha_grid[min(len(self.alpha_grid) - 1, len(self.alpha_grid) // 2)]
            self.selected_alpha = float(default_alpha)
            self.intercept, self.coef = self._solve_ridge(z_tr, y_tr, self.selected_alpha)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef is None or not self.scaler.is_fitted:
            raise RuntimeError("RidgeCGMPredictor must be fitted before predict().")
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.coef):
            raise ValueError(
                f"RidgeCGMPredictor expected 2-D input of width {len(self.coef)}, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("RidgeCGMPredictor.predict received non-finite CGM window values.")
        z = self.scaler.transform(arr)
        return self.intercept + z @ self.coef

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.coef is None:
            raise RuntimeError("RidgeCGMPredictor is not fitted.")
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "selected_alpha": self.selected_alpha,
            "alpha_grid": list(self.alpha_grid),
            "scaler": self.scaler.to_dict(),
            "intercept": self.intercept,
            "coef": self.coef.tolist(),
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "RidgeCGMPredictor":
        inst = cls(
            alpha_grid=payload.get("alpha_grid", (1.0,)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        inst.selected_alpha = float(payload["selected_alpha"])
        inst.scaler = TrainOnlyStandardScaler.from_dict(payload["scaler"])
        inst.intercept = float(payload["intercept"])
        inst.coef = np.asarray(payload["coef"], dtype=float)
        return inst
