"""Model 1 — Spectral SVD Ridge Regression Baseline (`iints-ridge-glucose-v1`).

Predicts `G_{t+30}` from standardized 12-sample historical CGM windows via
exact thin Singular Value Decomposition (SVD) Tikhonov filtering:
- Fits `TrainOnlyStandardScaler` strictly on `X_train` (never `val` or `test`).
- Analytically decouples the unpenalized intercept via centering
  (`b_0 = y_bar - z_bar @ w`) and computes `Z_c = U diag(sigma) V^T` once,
  avoiding the condition-number squaring `kappa(Z^T Z) = kappa(Z)^2` of normal
  equations on collinear 5-minute CGM lags.
- Selects `alpha` strictly by minimizing MAE on chronological `X_val` when
  provided, or via exact Golub-Heath-Wahba Generalized Cross-Validation (GCV)
  `MSE(alpha) / (1 - df_eff(alpha) / n)^2` when no validation set is supplied.
- Calibrates finite-sample locally-adaptive 90% split conformal intervals on
  `X_val` when available.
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
        self.effective_dof: float = 1.0
        self.design_condition_number: float = 1.0
        self.selection_criterion: str = "unfitted"
        self._input_length: Optional[int] = None
        self._n_channels: int = 1
        self._exo_mean: Optional[np.ndarray] = None
        self._exo_std: Optional[np.ndarray] = None
        self._conformal_state = None

    @staticmethod
    def _svd_prepare(z_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        z_mean = np.mean(z_train, axis=0)
        y_mean = float(np.mean(y_train))
        z_c = z_train - z_mean[None, :]
        y_c = y_train - y_mean
        u, s, vt = np.linalg.svd(z_c, full_matrices=False)
        uty = u.T @ y_c
        # Residual norm component orthogonal to column space of Z_c
        proj_norm_sq = float(np.dot(uty, uty))
        total_norm_sq = float(np.dot(y_c, y_c))
        perp_norm_sq = max(0.0, total_norm_sq - proj_norm_sq)
        s_pos = s[s > 1e-12]
        cond = float(s_pos[0] / s_pos[-1]) if s_pos.size >= 2 else 1.0
        return {
            "n": int(z_train.shape[0]),
            "d": int(z_train.shape[1]),
            "z_mean": z_mean,
            "y_mean": y_mean,
            "s": s,
            "vt": vt,
            "uty": uty,
            "perp_norm_sq": perp_norm_sq,
            "cond": cond,
        }

    @staticmethod
    def _svd_solve_alpha(svd_cache: Dict[str, Any], alpha: float) -> tuple[float, np.ndarray, float, float]:
        """Return ``(intercept, weights, effective_dof, gcv_score)`` for penalty ``alpha``."""
        s: np.ndarray = svd_cache["s"]
        vt: np.ndarray = svd_cache["vt"]
        uty: np.ndarray = svd_cache["uty"]
        n: int = svd_cache["n"]
        lam = float(alpha)

        s_sq = np.square(s)
        denom = s_sq + lam
        # Filter factors sigma_j / (sigma_j^2 + alpha), zeroing numerically rank-deficient modes at alpha=0
        filt = np.where(denom > 1e-18, s / np.where(denom > 1e-18, denom, 1.0), 0.0)
        w = (vt.T * filt[None, :]) @ uty
        b0 = float(svd_cache["y_mean"] - float(np.dot(svd_cache["z_mean"], w)))

        shrink_keep = np.where(denom > 1e-18, s_sq / np.where(denom > 1e-18, denom, 1.0), 0.0)
        df_eff = 1.0 + float(np.sum(shrink_keep))

        # Exact residual sum of squares ||y_c - Z_c w||_2^2 = perp_norm_sq + sum(((1 - shrink_keep) * uty)^2)
        rss = float(svd_cache["perp_norm_sq"] + np.sum(np.square((1.0 - shrink_keep) * uty)))
        denom_gcv = max(1e-6, 1.0 - df_eff / max(1.0, float(n)))
        gcv = (rss / max(1, n)) / (denom_gcv * denom_gcv)
        return b0, w.astype(np.float64), df_eff, float(gcv)

    def _flatten_design(self, arr: np.ndarray, *, fit_col_stats: bool = False) -> np.ndarray:
        if arr.ndim == 2:
            return self.scaler.transform(arr)
        if arr.ndim == 3 and arr.shape[2] >= 1:
            g_std = self.scaler.transform(arr[:, :, 0])
            if arr.shape[2] == 1:
                return g_std
            exo = arr[:, :, 1:].reshape(len(arr), -1)
            if fit_col_stats:
                self._exo_mean = np.mean(exo, axis=0)
                raw_s = np.std(exo, axis=0)
                self._exo_std = np.where(raw_s > 1e-6, raw_s, 1.0)
            exo_m = getattr(self, "_exo_mean", None)
            exo_s = getattr(self, "_exo_std", None)
            if exo_m is not None and exo_s is not None and len(exo_m) == exo.shape[1]:
                exo = (exo - exo_m[None, :]) / exo_s[None, :]
            return np.concatenate([g_std, exo], axis=1)
        raise ValueError(f"Expected 2-D [N, L] or 3-D [N, L, C] array, got {arr.shape}.")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "RidgeCGMPredictor":
        x_raw = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        if x_raw.ndim not in (2, 3) or len(x_raw) != len(y_tr) or len(x_raw) == 0 or x_raw.shape[1] < 1:
            raise ValueError("X_train must be non-empty [N, L] or [N, L, C] matching y_train [N].")
        if not (np.all(np.isfinite(x_raw)) and np.all(np.isfinite(y_tr))):
            raise ValueError("RidgeCGMPredictor.fit requires strictly finite X_train and y_train.")

        self._input_length = int(x_raw.shape[1])
        self._n_channels = 1 if x_raw.ndim == 2 else int(x_raw.shape[2])
        self._exo_mean = None
        self._exo_std = None
        g_tr = x_raw[:, :, 0] if x_raw.ndim == 3 else x_raw
        self.scaler.fit(g_tr)
        z_tr = self._flatten_design(x_raw, fit_col_stats=True)
        svd_cache = self._svd_prepare(z_tr, y_tr)
        self.design_condition_number = float(svd_cache["cond"])

        x_v: Optional[np.ndarray] = None
        y_v: Optional[np.ndarray] = None
        if X_val is not None or y_val is not None:
            if X_val is None or y_val is None:
                raise ValueError("Both X_val and y_val must be provided together when using validation tuning.")
            x_v = np.asarray(X_val, dtype=float)
            y_v = np.asarray(y_val, dtype=float).ravel()
            if len(x_v) != len(y_v):
                raise ValueError("X_val and y_val must have matching sample counts.")
            if len(x_v) > 0:
                if x_v.shape[1:] != x_raw.shape[1:]:
                    raise ValueError(f"X_val shape {x_v.shape} mismatches X_train {x_raw.shape}.")
                if not (np.all(np.isfinite(x_v)) and np.all(np.isfinite(y_v))):
                    raise ValueError("RidgeCGMPredictor.fit requires strictly finite X_val and y_val.")
            has_val = len(x_v) > 0
        else:
            has_val = False

        if has_val and x_v is not None and y_v is not None:
            z_val = self._flatten_design(x_v)
            best_mae = float("inf")
            best_alpha = float(self.alpha_grid[0])
            best_b0 = 0.0
            best_w = np.zeros(z_tr.shape[1], dtype=float)
            best_dof = 1.0
            for alpha in self.alpha_grid:
                b0, w, dof, _ = self._svd_solve_alpha(svd_cache, alpha)
                val_mae = float(np.mean(np.abs((b0 + z_val @ w) - y_v)))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_alpha = float(alpha)
                    best_b0 = b0
                    best_w = w
                    best_dof = dof
            self.selected_alpha = best_alpha
            self.intercept = best_b0
            self.coef = best_w
            self.effective_dof = best_dof
            self.selection_criterion = "validation_mae"
            self.calibrate_conformal(x_v, y_v, alpha=0.10)
        else:
            # Exact Golub-Heath-Wahba Generalized Cross-Validation (GCV) selection
            best_gcv = float("inf")
            best_alpha = float(self.alpha_grid[0])
            best_b0 = 0.0
            best_w = np.zeros(z_tr.shape[1], dtype=float)
            best_dof = 1.0
            for alpha in self.alpha_grid:
                b0, w, dof, gcv = self._svd_solve_alpha(svd_cache, alpha)
                if gcv < best_gcv:
                    best_gcv = gcv
                    best_alpha = float(alpha)
                    best_b0 = b0
                    best_w = w
                    best_dof = dof
            self.selected_alpha = best_alpha
            self.intercept = best_b0
            self.coef = best_w
            self.effective_dof = best_dof
            self.selection_criterion = "golub_heath_wahba_gcv"
            self.calibrate_conformal(x_raw, y_tr, alpha=0.10)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef is None or not self.scaler.is_fitted:
            raise RuntimeError("RidgeCGMPredictor must be fitted before predict().")
        arr = np.asarray(X, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("RidgeCGMPredictor.predict received non-finite CGM window values.")
        z = self._flatten_design(arr)
        if z.shape[1] != len(self.coef):
            raise ValueError(
                f"RidgeCGMPredictor expected design width {len(self.coef)}, got {z.shape[1]} from shape {arr.shape}."
            )
        return self.intercept + z @ self.coef

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.coef is None:
            raise RuntimeError("RidgeCGMPredictor is not fitted.")
        exo_m = getattr(self, "_exo_mean", None)
        exo_s = getattr(self, "_exo_std", None)
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "selected_alpha": self.selected_alpha,
            "alpha_grid": list(self.alpha_grid),
            "effective_dof": self.effective_dof,
            "design_condition_number": self.design_condition_number,
            "selection_criterion": self.selection_criterion,
            "input_length": getattr(self, "_input_length", None),
            "n_channels": getattr(self, "_n_channels", 1),
            "scaler": self.scaler.to_dict(),
            "exo_mean": exo_m.tolist() if exo_m is not None else None,
            "exo_std": exo_s.tolist() if exo_s is not None else None,
            "intercept": self.intercept,
            "coef": self.coef.tolist(),
            "conformal_state": self._serialize_conformal(),
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "RidgeCGMPredictor":
        inst = cls(
            alpha_grid=payload.get("alpha_grid", (1.0,)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        inst.selected_alpha = float(payload["selected_alpha"])
        inst.effective_dof = float(payload.get("effective_dof", 1.0))
        inst.design_condition_number = float(payload.get("design_condition_number", 1.0))
        inst.selection_criterion = str(payload.get("selection_criterion", "restored"))
        raw_in_len = payload.get("input_length")
        inst._input_length = int(raw_in_len) if raw_in_len is not None else None
        inst._n_channels = int(payload.get("n_channels", 1))
        inst._exo_mean = np.asarray(payload["exo_mean"], dtype=float) if payload.get("exo_mean") is not None else None
        inst._exo_std = np.asarray(payload["exo_std"], dtype=float) if payload.get("exo_std") is not None else None
        inst.scaler = TrainOnlyStandardScaler.from_dict(payload["scaler"])
        inst.intercept = float(payload["intercept"])
        inst.coef = np.asarray(payload["coef"], dtype=float)
        inst._restore_conformal(payload)
        return inst
