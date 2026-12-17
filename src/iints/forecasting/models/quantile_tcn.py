"""Model 5 — Non-Crossing Multi-Quantile Causal SE-TCN (`iints-qctcn-glucose-v1`).

Solves the **Conditional-Mean Shrinkage & Long-Horizon Hypoglycemia Zone-D Barrier**
discovered on real OhioT1DM (`Study 1` & `Round 1`):

1. **Guaranteed Monotone 7-Quantile Head (:math:`\\tau \\in \\{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\\}`)**:
   Uses softplus outward increments around the conditional median :math:`\\hat{Q}_{0.50}(x_t)` so
   quantile crossings are mathematically impossible (:math:`\\hat{Q}_{\\tau_0}(x) < \\dots < \\hat{Q}_{\\tau_6}(x)`).
2. **Strictly Proper Weighted Huberized Pinball Objective (Gneiting & Raftery, *JASA* 2007)**:
   Applies fixed positive level weights :math:`\\mathbf{w} = (1.5, 1.4, 1.2, 1.5, 1.0, 1.0, 1.0)` to prioritize
   lower-tail hypoglycemic resolution and median accuracy while keeping every :math:`\\tau_k`-quantile
   100% strictly proper (zero target-dependent tilt).
3. **Closed-Form Kovatchev Bayes Decision Readout (`predict_kovatchev_bayes_point`)**:
   Computes :math:`a_{\\text{Kov}}^*(x_t) = r^{-1}\\!\\left(\\sum_k \\pi_k r(\\hat{Q}_{\\tau_k}(x_t))\\right)` in Kovatchev
   symmetrized risk space, counteracting regression-to-the-mean shrinkage when the lower
   predictive tail enters hypoglycemia (`<70 mg/dL`).
4. **Predictive CDF Hypoglycemia Alert Probability (`predict_hypo_probability`)**:
   Evaluates :math:`\\hat{P}(G_{t+h} < 70 \\mid x_t)` directly from the monotone 7-quantile trajectory distribution.
5. **100% Static ONNX Opset-17 & TensorRT FP16 Compatible** (`Conv1d`, `ReLU`, `Sigmoid`, `Linear`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from iints.analysis.glycemic_math import (
    KOVATCHEV_ALPHA,
    KOVATCHEV_BETA,
    KOVATCHEV_GAMMA,
    kovatchev_symmetrize,
)
from iints.forecasting.data.preprocessing import TrainOnlyStandardScaler
from iints.forecasting.models.base import WindowForecaster
from iints.forecasting.models.gru import TORCH_AVAILABLE
from iints.forecasting.models.tcn import _causal_conv1d_forward

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

__all__ = [
    "CANONICAL_QUANTILE_LEVELS",
    "QuantileCQRTCNPredictor",
    "kovatchev_inverse_glucose",
    "numpy_qctcn_quantiles_forward",
]

CANONICAL_QUANTILE_LEVELS: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_TRAPEZOIDAL_MASS: np.ndarray = np.array([0.075, 0.10, 0.20, 0.25, 0.20, 0.10, 0.075], dtype=np.float64)
_LEVEL_WEIGHTS: Tuple[float, ...] = (1.5, 1.4, 1.2, 1.5, 1.0, 1.0, 1.0)


def kovatchev_inverse_glucose(risk_coord: np.ndarray) -> np.ndarray:
    """Exact analytical inverse :math:`r^{-1}(u) = \\exp((u / 1.509 + 5.381)^{1 / 1.084})` in mg/dL."""
    u = np.asarray(risk_coord, dtype=np.float64)
    base = np.maximum(1.2, u / KOVATCHEV_GAMMA + KOVATCHEV_BETA)
    ln_g = np.power(base, 1.0 / KOVATCHEV_ALPHA)
    return np.clip(np.exp(ln_g), 20.0, 600.0)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus_pos_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return np.log1p(np.exp(-np.abs(xc))) + np.maximum(xc, 0.0) + 1e-3


def _monotone_deltas_from_raw_np(raw_b7: np.ndarray) -> np.ndarray:
    """Map raw `(B, 7)` head outputs to strictly non-crossing deltas `d_0 < d_1 < ... < d_6`."""
    med = raw_b7[:, 3]
    inc_hi4 = _softplus_pos_np(raw_b7[:, 4])
    inc_hi5 = _softplus_pos_np(raw_b7[:, 5])
    inc_hi6 = _softplus_pos_np(raw_b7[:, 6])
    inc_lo2 = _softplus_pos_np(raw_b7[:, 2])
    inc_lo1 = _softplus_pos_np(raw_b7[:, 1])
    inc_lo0 = _softplus_pos_np(raw_b7[:, 0])

    d3 = med
    d4 = d3 + inc_hi4
    d5 = d4 + inc_hi5
    d6 = d5 + inc_hi6
    d2 = d3 - inc_lo2
    d1 = d2 - inc_lo1
    d0 = d1 - inc_lo0
    return np.stack([d0, d1, d2, d3, d4, d5, d6], axis=1)


def numpy_qctcn_quantiles_forward(
    z_blc: np.ndarray,
    w: Dict[str, np.ndarray],
    dilations: Tuple[int, int] = (1, 3),
) -> np.ndarray:
    """Exact NumPy forward pass returning `(B, 7)` monotone normalized deltas."""
    x = np.transpose(z_blc, (0, 2, 1))  # (B, C_in, L)
    c1 = _causal_conv1d_forward(x, w["b1_w1"], w["b1_b1"], dilations[0])
    a1 = np.maximum(0.0, c1)
    c2 = _causal_conv1d_forward(a1, w["b1_w2"], w["b1_b2"], dilations[0])
    res1 = _causal_conv1d_forward(x, w["b1_wres"], w["b1_bres"], 1)
    h1_pre = np.maximum(0.0, c2 + res1)
    s1_pool = np.mean(h1_pre, axis=2)
    se1_hid = np.maximum(0.0, s1_pool @ w["se1_w1"].T + w["se1_b1"][None, :])
    se1_gate = _sigmoid_np(se1_hid @ w["se1_w2"].T + w["se1_b2"][None, :])[:, :, None]
    h1 = h1_pre * se1_gate

    d1 = _causal_conv1d_forward(h1, w["b2_w1"], w["b2_b1"], dilations[1])
    da1 = np.maximum(0.0, d1)
    d2 = _causal_conv1d_forward(da1, w["b2_w2"], w["b2_b2"], dilations[1])
    h2_pre = np.maximum(0.0, d2 + h1)
    s2_pool = np.mean(h2_pre, axis=2)
    se2_hid = np.maximum(0.0, s2_pool @ w["se2_w1"].T + w["se2_b1"][None, :])
    se2_gate = _sigmoid_np(se2_hid @ w["se2_w2"].T + w["se2_b2"][None, :])[:, :, None]
    h2 = h2_pre * se2_gate

    feat = np.concatenate([h1[:, :, -1], h2[:, :, -1]], axis=1)  # (B, 2*C)
    raw = feat @ w["w_q"].T + w["b_q"][None, :]  # (B, 7)
    return _monotone_deltas_from_raw_np(raw)


class QuantileCQRTCNPredictor(WindowForecaster):
    """Non-Crossing 7-Quantile Causal SE-TCN (`iints-qctcn-glucose-v1`)."""

    model_id = "iints-qctcn-glucose-v1"
    architecture: Literal["qctcn"] = "qctcn"  # type: ignore[assignment]

    def __init__(
        self,
        *,
        channels: int = 24,
        kernel_size: int = 3,
        dilations: Tuple[int, int] = (1, 3),
        pinball_smoothing: float = 0.02,
        learning_rate: float = 1.8e-3,
        batch_size: int = 512,
        max_epochs: int = 30,
        early_stopping_patience: int = 7,
        seed: int = 42,
        backend: Literal["auto", "torch", "numpy"] = "auto",
        device: str = "auto",
        model_id: str = "iints-qctcn-glucose-v1",
    ) -> None:
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = (int(dilations[0]), int(dilations[1]))
        self.pinball_smoothing = float(max(1e-4, pinball_smoothing))
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.early_stopping_patience = int(early_stopping_patience)
        self.seed = int(seed)
        self.requested_backend = backend
        self.requested_device = device
        self.model_id = model_id

        self.scaler = TrainOnlyStandardScaler()
        self.step_scale: float = 5.0
        self.delta_scale: float = 20.0
        self.optimal_hypo_aversion: float = 0.0
        self._input_length: Optional[int] = None
        self._n_channels: Optional[int] = None
        self.weights: Optional[Dict[str, np.ndarray]] = None
        self.active_backend: str = "unfitted"
        self.train_loss_history: List[float] = []
        self.val_mae_history: List[float] = []
        self._conformal_state = None

    def _prepare_3d(self, X: np.ndarray, *, check_dims: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 2:
            g = arr
            extra = None
            in_ch = 1
        elif arr.ndim == 3 and arr.shape[2] >= 1:
            g = arr[:, :, 0]
            extra = arr[:, :, 1:] if arr.shape[2] > 1 else None
            in_ch = int(arr.shape[2])
        else:
            raise ValueError(f"Expected 2-D [N, L] or 3-D [N, L, C], got {arr.shape}")

        if not np.all(np.isfinite(arr)):
            raise ValueError("QuantileCQRTCNPredictor received non-finite values.")
        if check_dims:
            if self._input_length is not None and g.shape[1] != self._input_length:
                raise ValueError(f"Expected input_length={self._input_length}, got {g.shape[1]}.")
            if self._n_channels is not None and in_ch != self._n_channels:
                raise ValueError(f"Expected n_channels={self._n_channels}, got {in_ch}.")

        L = g.shape[1]
        last_g = g[:, -1]
        z_abs = self.scaler.transform(g)

        z_vel1 = np.zeros_like(g)
        if L > 1:
            z_vel1[:, 1:] = (g[:, 1:] - g[:, :-1]) / self.step_scale

        z_vel3 = np.zeros_like(g)
        if L > 3:
            z_vel3[:, 3:] = (g[:, 3:] - g[:, :-3]) / (3.0 * self.step_scale)
        elif L > 1:
            z_vel3[:, 1:] = z_vel1[:, 1:]

        z_acc = np.zeros_like(g)
        if L > 2:
            z_acc[:, 2:] = (g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]) / self.step_scale

        g_clamped = np.clip(g, 20.0, 600.0)
        z_kov = 0.5 * KOVATCHEV_GAMMA * (np.power(np.log(g_clamped), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)

        feats = [
            z_abs[:, :, None],
            z_vel1[:, :, None],
            z_vel3[:, :, None],
            z_acc[:, :, None],
            z_kov[:, :, None],
        ]
        if extra is not None:
            feats.append(extra)
        return np.concatenate(feats, axis=2), last_g

    def _resolve_device(self) -> str:
        if not TORCH_AVAILABLE or torch is None:
            return "cpu"
        if self.requested_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.requested_device

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "QuantileCQRTCNPredictor":
        arr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        if arr.ndim not in (2, 3) or len(arr) != len(y_tr) or len(y_tr) < 8:
            raise ValueError("QuantileCQRTCNPredictor.fit requires matching X_train and y_train with N >= 8.")

        g_tr = arr[:, :, 0] if arr.ndim == 3 else arr
        self._input_length = int(g_tr.shape[1])
        self._n_channels = 1 if arr.ndim == 2 else int(arr.shape[2])
        self.scaler.fit(g_tr)
        if g_tr.shape[1] >= 2:
            self.step_scale = max(1.0, float(np.std(np.diff(g_tr, axis=1))))
        else:
            self.step_scale = 5.0
        deltas = y_tr - g_tr[:, -1]
        self.delta_scale = max(1.0, float(np.std(deltas)))

        z_tr, last_tr = self._prepare_3d(arr, check_dims=False)
        target_tr = deltas / self.delta_scale

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            z_va, last_va = self._prepare_3d(np.asarray(X_val, dtype=np.float64))
            y_va = np.asarray(y_val, dtype=np.float64).ravel()
        else:
            z_va, last_va, y_va = None, None, None

        use_torch = (self.requested_backend in ("auto", "torch")) and TORCH_AVAILABLE
        if use_torch:
            self._fit_torch(z_tr, target_tr, z_va, last_va, y_va)
        else:
            self._fit_numpy_fallback(z_tr, target_tr)

        # Tune optional Kovatchev risk-aversion mix strictly on X_val / y_val (never on test!)
        self.optimal_hypo_aversion = 0.0
        if has_val and X_val is not None and y_val is not None and y_va is not None:
            q_va = self.predict_quantiles(X_val)
            best_score = float("inf")
            best_lam = 0.0
            r_true = kovatchev_symmetrize(np.clip(y_va, 20.0, 600.0))
            for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
                cand = self._kovatchev_mix_from_quantiles(q_va, lam)
                r_cand = kovatchev_symmetrize(cand)
                risk_rmse = float(np.sqrt(np.mean((r_cand - r_true) ** 2)))
                mae_pen = float(np.mean(np.abs(cand - y_va))) / max(1.0, self.delta_scale)
                # Balanced clinical-accuracy criterion on val_tune
                obj = 0.65 * risk_rmse + 0.35 * mae_pen
                if obj < best_score:
                    best_score = obj
                    best_lam = lam
            self.optimal_hypo_aversion = best_lam

        return self

    def _fit_torch(
        self,
        z_tr: np.ndarray,
        target_tr: np.ndarray,
        z_va: Optional[np.ndarray],
        last_va: Optional[np.ndarray],
        y_va: Optional[np.ndarray],
    ) -> None:
        assert torch is not None and nn is not None and F is not None
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        dev = torch.device(self._resolve_device())
        self.active_backend = f"torch:{dev.type}"

        c_in = int(z_tr.shape[2])
        ch = self.channels
        ks = self.kernel_size
        d_a, d_b = self.dilations
        se_mid = max(4, ch // 4)

        class _TorchQCTCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pad1 = (ks - 1) * d_a
                self.pad2 = (ks - 1) * d_b
                self.b1_conv1 = nn.Conv1d(c_in, ch, ks, dilation=d_a)
                self.b1_conv2 = nn.Conv1d(ch, ch, ks, dilation=d_a)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.se1_fc1 = nn.Linear(ch, se_mid)
                self.se1_fc2 = nn.Linear(se_mid, ch)

                self.b2_conv1 = nn.Conv1d(ch, ch, ks, dilation=d_b)
                self.b2_conv2 = nn.Conv1d(ch, ch, ks, dilation=d_b)
                self.se2_fc1 = nn.Linear(ch, se_mid)
                self.se2_fc2 = nn.Linear(se_mid, ch)

                self.head_q = nn.Linear(2 * ch, 7)

            def forward(self, x_blc: Any) -> Any:
                x = x_blc.transpose(1, 2)
                y1 = F.relu(self.b1_conv1(F.pad(x, (self.pad1, 0))))
                y1 = self.b1_conv2(F.pad(y1, (self.pad1, 0)))
                h1_pre = F.relu(y1 + self.b1_res(x))
                g1 = torch.sigmoid(self.se1_fc2(F.relu(self.se1_fc1(h1_pre.mean(dim=2))))).unsqueeze(2)
                h1 = h1_pre * g1

                y2 = F.relu(self.b2_conv1(F.pad(h1, (self.pad2, 0))))
                y2 = self.b2_conv2(F.pad(y2, (self.pad2, 0)))
                h2_pre = F.relu(y2 + h1)
                g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(h2_pre.mean(dim=2))))).unsqueeze(2)
                h2 = h2_pre * g2

                feat = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                raw = self.head_q(feat)
                d3 = raw[:, 3]
                d4 = d3 + F.softplus(raw[:, 4]) + 1e-3
                d5 = d4 + F.softplus(raw[:, 5]) + 1e-3
                d6 = d5 + F.softplus(raw[:, 6]) + 1e-3
                d2 = d3 - F.softplus(raw[:, 2]) - 1e-3
                d1 = d2 - F.softplus(raw[:, 1]) - 1e-3
                d0 = d1 - F.softplus(raw[:, 0]) - 1e-3
                return torch.stack([d0, d1, d2, d3, d4, d5, d6], dim=1)

        net = _TorchQCTCN().to(dev)
        use_foreach = dev.type == "cuda"
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=1e-4, foreach=use_foreach)

        x_t = torch.tensor(z_tr, dtype=torch.float32, device=dev)
        y_t = torch.tensor(target_tr, dtype=torch.float32, device=dev).unsqueeze(1)  # (N, 1)
        taus_t = torch.tensor(CANONICAL_QUANTILE_LEVELS, dtype=torch.float32, device=dev).unsqueeze(0)  # (1, 7)
        lw_t = torch.tensor(_LEVEL_WEIGHTS, dtype=torch.float32, device=dev).unsqueeze(0)
        lw_t = lw_t / lw_t.mean()
        kappa = float(self.pinball_smoothing)

        x_v_t: Optional[Any] = None
        last_v_t: Optional[Any] = None
        y_v_t: Optional[Any] = None
        if z_va is not None and last_va is not None and y_va is not None:
            x_v_t = torch.tensor(z_va, dtype=torch.float32, device=dev)
            last_v_t = torch.tensor(last_va, dtype=torch.float32, device=dev)
            y_v_t = torch.tensor(y_va, dtype=torch.float32, device=dev)

        n = len(z_tr)
        best_val = math.inf
        best_state: Optional[Dict[str, Any]] = None
        stale = 0
        self.train_loss_history = []
        self.val_mae_history = []
        perm_gen = torch.Generator(device=dev)
        perm_gen.manual_seed(self.seed + 313)

        for _ in range(self.max_epochs):
            net.train()
            idx = torch.randperm(n, generator=perm_gen, device=dev)
            loss_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
            for start in range(0, n, self.batch_size):
                b = idx[start : start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                q_deltas = net(x_t.index_select(0, b))  # (B, 7)
                res = y_t.index_select(0, b) - q_deltas  # (B, 7)
                abs_r = torch.abs(res)
                huber_mag = torch.where(abs_r <= kappa, 0.5 * (res * res) / kappa, abs_r - 0.5 * kappa)
                pinball = torch.where(res >= 0.0, taus_t * huber_mag, (1.0 - taus_t) * huber_mag)
                loss = torch.mean(pinball * lw_t)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0, foreach=use_foreach)
                opt.step()
                loss_sum_t = loss_sum_t + loss.detach() * len(b)
            epoch_loss = float(loss_sum_t.item()) / n
            self.train_loss_history.append(epoch_loss)

            if x_v_t is not None and last_v_t is not None and y_v_t is not None:
                net.eval()
                with torch.no_grad():
                    qd_v = net(x_v_t)
                    q_mgdl_v = torch.clamp(last_v_t.unsqueeze(1) + qd_v * float(self.delta_scale), 20.0, 600.0)
                    res_v_mgdl = y_v_t.unsqueeze(1) - q_mgdl_v
                    pin_v = torch.maximum(taus_t * res_v_mgdl, (taus_t - 1.0) * res_v_mgdl)
                    val_score = float(torch.mean(pin_v * lw_t).item())
                    val_mae = float(torch.mean(torch.abs(q_mgdl_v[:, 3] - y_v_t)).item())
                self.val_mae_history.append(val_mae)
                if val_score < best_val - 1e-5:
                    best_val = val_score
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.early_stopping_patience:
                        break
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        sd = net.cpu().state_dict()
        self.weights = {
            "b1_w1": sd["b1_conv1.weight"].numpy().astype(np.float64),
            "b1_b1": sd["b1_conv1.bias"].numpy().astype(np.float64),
            "b1_w2": sd["b1_conv2.weight"].numpy().astype(np.float64),
            "b1_b2": sd["b1_conv2.bias"].numpy().astype(np.float64),
            "b1_wres": sd["b1_res.weight"].numpy().astype(np.float64),
            "b1_bres": sd["b1_res.bias"].numpy().astype(np.float64),
            "se1_w1": sd["se1_fc1.weight"].numpy().astype(np.float64),
            "se1_b1": sd["se1_fc1.bias"].numpy().astype(np.float64),
            "se1_w2": sd["se1_fc2.weight"].numpy().astype(np.float64),
            "se1_b2": sd["se1_fc2.bias"].numpy().astype(np.float64),
            "b2_w1": sd["b2_conv1.weight"].numpy().astype(np.float64),
            "b2_b1": sd["b2_conv1.bias"].numpy().astype(np.float64),
            "b2_w2": sd["b2_conv2.weight"].numpy().astype(np.float64),
            "b2_b2": sd["b2_conv2.bias"].numpy().astype(np.float64),
            "se2_w1": sd["se2_fc1.weight"].numpy().astype(np.float64),
            "se2_b1": sd["se2_fc1.bias"].numpy().astype(np.float64),
            "se2_w2": sd["se2_fc2.weight"].numpy().astype(np.float64),
            "se2_b2": sd["se2_fc2.bias"].numpy().astype(np.float64),
            "w_q": sd["head_q.weight"].numpy().astype(np.float64),
            "b_q": sd["head_q.bias"].numpy().astype(np.float64),
        }

    def _fit_numpy_fallback(self, z_tr: np.ndarray, target_tr: np.ndarray) -> None:
        self.active_backend = "numpy_fallback"
        rng = np.random.default_rng(self.seed)
        c_in = int(z_tr.shape[2])
        ch = self.channels
        ks = self.kernel_size
        se_mid = max(4, ch // 4)
        w: Dict[str, np.ndarray] = {
            "b1_w1": rng.normal(0.0, math.sqrt(2.0 / (c_in * ks)), size=(ch, c_in, ks)),
            "b1_b1": np.zeros(ch),
            "b1_w2": rng.normal(0.0, math.sqrt(2.0 / (ch * ks)), size=(ch, ch, ks)),
            "b1_b2": np.zeros(ch),
            "b1_wres": rng.normal(0.0, math.sqrt(1.0 / c_in), size=(ch, c_in, 1)),
            "b1_bres": np.zeros(ch),
            "se1_w1": rng.normal(0.0, 0.1, size=(se_mid, ch)),
            "se1_b1": np.zeros(se_mid),
            "se1_w2": np.zeros((ch, se_mid)),
            "se1_b2": np.zeros(ch),
            "b2_w1": rng.normal(0.0, math.sqrt(2.0 / (ch * ks)), size=(ch, ch, ks)),
            "b2_b1": np.zeros(ch),
            "b2_w2": rng.normal(0.0, math.sqrt(2.0 / (ch * ks)), size=(ch, ch, ks)),
            "b2_b2": np.zeros(ch),
            "se2_w1": rng.normal(0.0, 0.1, size=(se_mid, ch)),
            "se2_b1": np.zeros(se_mid),
            "se2_w2": np.zeros((ch, se_mid)),
            "se2_b2": np.zeros(ch),
            "w_q": np.zeros((7, 2 * ch)),
            "b_q": np.array([-0.5, -0.5, -0.5, 0.0, -0.5, -0.5, -0.5], dtype=np.float64),
        }
        # Fit median linear head via ridge & empirical quantile offsets on residuals
        x = np.transpose(z_tr, (0, 2, 1))
        c1 = np.maximum(0.0, _causal_conv1d_forward(x, w["b1_w1"], w["b1_b1"], self.dilations[0]))
        h1 = 0.5 * np.maximum(
            0.0,
            _causal_conv1d_forward(c1, w["b1_w2"], w["b1_b2"], self.dilations[0])
            + _causal_conv1d_forward(x, w["b1_wres"], w["b1_bres"], 1),
        )
        d1 = np.maximum(0.0, _causal_conv1d_forward(h1, w["b2_w1"], w["b2_b1"], self.dilations[1]))
        h2 = 0.5 * np.maximum(0.0, _causal_conv1d_forward(d1, w["b2_w2"], w["b2_b2"], self.dilations[1]) + h1)
        feat = np.concatenate([h1[:, :, -1], h2[:, :, -1]], axis=1)
        design = np.column_stack([feat, np.ones(len(feat))])
        reg = np.eye(design.shape[1]) * 1.0
        reg[-1, -1] = 0.0
        beta = np.linalg.solve(design.T @ design + reg, design.T @ target_tr)
        w["w_q"][3, :] = beta[:-1]
        w["b_q"][3] = float(beta[-1])
        res = target_tr - (design @ beta)
        qs = np.quantile(res, CANONICAL_QUANTILE_LEVELS)

        def _inv_sp(val: float) -> float:
            v = max(1e-3, float(val) - 1e-3)
            return float(np.log(np.expm1(min(v, 30.0))))

        w["b_q"][4] = _inv_sp(qs[4] - qs[3])
        w["b_q"][5] = _inv_sp(qs[5] - qs[4])
        w["b_q"][6] = _inv_sp(qs[6] - qs[5])
        w["b_q"][2] = _inv_sp(qs[3] - qs[2])
        w["b_q"][1] = _inv_sp(qs[2] - qs[1])
        w["b_q"][0] = _inv_sp(qs[1] - qs[0])
        self.weights = w

    def _predict_quantiles_torch(self, z: np.ndarray) -> np.ndarray:
        assert torch is not None and F is not None and self.weights is not None
        w = self.weights
        dev = torch.device(self._resolve_device())
        d_a, d_b = self.dilations
        ks = int(w["b1_w1"].shape[2])
        pad1 = (ks - 1) * d_a
        pad2 = (ks - 1) * d_b

        with torch.no_grad():
            b1_w1 = torch.tensor(w["b1_w1"], dtype=torch.float32, device=dev)
            b1_b1 = torch.tensor(w["b1_b1"], dtype=torch.float32, device=dev)
            b1_w2 = torch.tensor(w["b1_w2"], dtype=torch.float32, device=dev)
            b1_b2 = torch.tensor(w["b1_b2"], dtype=torch.float32, device=dev)
            b1_wr = torch.tensor(w["b1_wres"], dtype=torch.float32, device=dev)
            b1_br = torch.tensor(w["b1_bres"], dtype=torch.float32, device=dev)
            se1_w1 = torch.tensor(w["se1_w1"], dtype=torch.float32, device=dev)
            se1_b1 = torch.tensor(w["se1_b1"], dtype=torch.float32, device=dev)
            se1_w2 = torch.tensor(w["se1_w2"], dtype=torch.float32, device=dev)
            se1_b2 = torch.tensor(w["se1_b2"], dtype=torch.float32, device=dev)

            b2_w1 = torch.tensor(w["b2_w1"], dtype=torch.float32, device=dev)
            b2_b1 = torch.tensor(w["b2_b1"], dtype=torch.float32, device=dev)
            b2_w2 = torch.tensor(w["b2_w2"], dtype=torch.float32, device=dev)
            b2_b2 = torch.tensor(w["b2_b2"], dtype=torch.float32, device=dev)
            se2_w1 = torch.tensor(w["se2_w1"], dtype=torch.float32, device=dev)
            se2_b1 = torch.tensor(w["se2_b1"], dtype=torch.float32, device=dev)
            se2_w2 = torch.tensor(w["se2_w2"], dtype=torch.float32, device=dev)
            se2_b2 = torch.tensor(w["se2_b2"], dtype=torch.float32, device=dev)

            w_q = torch.tensor(w["w_q"], dtype=torch.float32, device=dev)
            b_q = torch.tensor(w["b_q"], dtype=torch.float32, device=dev)

            chunks: List[np.ndarray] = []
            step = 4096
            for start in range(0, len(z), step):
                xb = torch.tensor(z[start : start + step], dtype=torch.float32, device=dev).transpose(1, 2)
                y1 = F.relu(F.conv1d(F.pad(xb, (pad1, 0)), b1_w1, b1_b1, dilation=d_a))
                y1 = F.conv1d(F.pad(y1, (pad1, 0)), b1_w2, b1_b2, dilation=d_a)
                h1_pre = F.relu(y1 + F.conv1d(xb, b1_wr, b1_br))
                g1 = torch.sigmoid(F.linear(F.relu(F.linear(h1_pre.mean(dim=2), se1_w1, se1_b1)), se1_w2, se1_b2)).unsqueeze(2)
                h1 = h1_pre * g1

                y2 = F.relu(F.conv1d(F.pad(h1, (pad2, 0)), b2_w1, b2_b1, dilation=d_b))
                y2 = F.conv1d(F.pad(y2, (pad2, 0)), b2_w2, b2_b2, dilation=d_b)
                h2_pre = F.relu(y2 + h1)
                g2 = torch.sigmoid(F.linear(F.relu(F.linear(h2_pre.mean(dim=2), se2_w1, se2_b1)), se2_w2, se2_b2)).unsqueeze(2)
                h2 = h2_pre * g2

                feat = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                raw = F.linear(feat, w_q, b_q)
                d3 = raw[:, 3]
                d4 = d3 + F.softplus(raw[:, 4]) + 1e-3
                d5 = d4 + F.softplus(raw[:, 5]) + 1e-3
                d6 = d5 + F.softplus(raw[:, 6]) + 1e-3
                d2 = d3 - F.softplus(raw[:, 2]) - 1e-3
                d1 = d2 - F.softplus(raw[:, 1]) - 1e-3
                d0 = d1 - F.softplus(raw[:, 0]) - 1e-3
                chunks.append(torch.stack([d0, d1, d2, d3, d4, d5, d6], dim=1).cpu().numpy().astype(np.float64))
        return np.vstack(chunks) if chunks else np.zeros((0, 7), dtype=np.float64)

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        """Return `(N, 7)` guaranteed non-crossing glucose quantiles in mg/dL at `CANONICAL_QUANTILE_LEVELS`."""
        if self.weights is None:
            raise RuntimeError("QuantileCQRTCNPredictor must be fitted before predict_quantiles().")
        z, last_g = self._prepare_3d(X)
        if TORCH_AVAILABLE and self.requested_backend != "numpy" and len(z) >= 64:
            q_deltas = self._predict_quantiles_torch(z)
        else:
            q_deltas = numpy_qctcn_quantiles_forward(z, self.weights, dilations=self.dilations)
        return np.clip(last_g[:, None] + q_deltas * self.delta_scale, 20.0, 600.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return conditional median forecast :math:`\\hat{Q}_{0.50}(x_t)` in mg/dL."""
        return self.predict_quantiles(X)[:, 3]

    @staticmethod
    def _kovatchev_mix_from_quantiles(q_n7: np.ndarray, risk_aversion: float = 1.0) -> np.ndarray:
        q_med = q_n7[:, 3]
        if risk_aversion <= 1e-9:
            return q_med.copy()
        r_grid = kovatchev_symmetrize(np.clip(q_n7, 20.0, 600.0))
        expected_r = r_grid @ _TRAPEZOIDAL_MASS
        kov_opt = kovatchev_inverse_glucose(expected_r)
        lam = float(np.clip(risk_aversion, 0.0, 1.0))
        return np.clip((1.0 - lam) * q_med + lam * kov_opt, 20.0, 600.0)

    def predict_kovatchev_bayes_point(self, X: np.ndarray, *, risk_aversion: Optional[float] = None) -> np.ndarray:
        """Return Kovatchev Bayes risk-optimal point forecast counteracting conditional-mean hypo shrinkage."""
        q_n7 = self.predict_quantiles(X)
        lam = self.optimal_hypo_aversion if risk_aversion is None else float(risk_aversion)
        return self._kovatchev_mix_from_quantiles(q_n7, lam)

    @staticmethod
    def hypo_probability_from_quantiles(q_n7: np.ndarray, *, threshold_mgdl: float = 70.0) -> np.ndarray:
        """Vectorized monotone CDF evaluation :math:`\\hat{P}(G_{t+h} < \\text{threshold} \\mid x_t) \\in [0, 1]`."""
        q = np.asarray(q_n7, dtype=np.float64)
        taus = np.asarray(CANONICAL_QUANTILE_LEVELS, dtype=np.float64)
        thr = float(threshold_mgdl)
        probs = np.zeros(len(q), dtype=np.float64)

        below = thr <= q[:, 0]
        if np.any(below):
            scale_lo = np.maximum(2.0, (q[below, 1] - q[below, 0]) / (taus[1] - taus[0]) * taus[0])
            probs[below] = taus[0] * np.exp(np.clip((thr - q[below, 0]) / scale_lo, -50.0, 0.0))

        above = thr >= q[:, -1]
        if np.any(above):
            scale_hi = np.maximum(2.0, (q[above, -1] - q[above, -2]) / (taus[-1] - taus[-2]) * (1.0 - taus[-1]))
            probs[above] = 1.0 - (1.0 - taus[-1]) * np.exp(np.clip(-(thr - q[above, -1]) / scale_hi, -50.0, 0.0))

        mid = (~below) & (~above)
        if np.any(mid):
            qm = q[mid]
            # Locate interval k in 0..5 where qm[:, k] <= thr < qm[:, k+1]
            k_idx = np.clip(np.sum(qm <= thr, axis=1) - 1, 0, len(taus) - 2)
            rows = np.arange(len(qm))
            q_left = qm[rows, k_idx]
            q_right = qm[rows, k_idx + 1]
            t_left = taus[k_idx]
            t_right = taus[k_idx + 1]
            frac = (thr - q_left) / np.maximum(1e-9, q_right - q_left)
            probs[mid] = t_left + np.clip(frac, 0.0, 1.0) * (t_right - t_left)

        return np.clip(probs, 0.0, 1.0)

    def predict_hypo_probability(self, X: np.ndarray, *, threshold_mgdl: float = 70.0) -> np.ndarray:
        """Compute predictive probability :math:`\\hat{P}(G_{t+h} < \\text{threshold} \\mid x_t) \\in [0, 1]`."""
        return self.hypo_probability_from_quantiles(self.predict_quantiles(X), threshold_mgdl=threshold_mgdl)

    def to_torch_module(self) -> Any:
        """Exportable static PyTorch module `(B, L, C) -> (B, 1)` (median) with zero dynamic ops."""
        if not TORCH_AVAILABLE or self.weights is None:
            raise RuntimeError("Fitted model and PyTorch required for ONNX export.")
        assert torch is not None and nn is not None and F is not None
        w = self.weights
        ch = int(w["b1_b1"].shape[0])
        c_in = int(w["b1_w1"].shape[1])
        ks = int(w["b1_w1"].shape[2])
        se_mid = int(w["se1_b1"].shape[0])
        d_a, d_b = self.dilations
        mean_f = float(self.scaler.mean_mgdl)
        std_f = float(self.scaler.std_mgdl)
        s_scale = float(self.step_scale)
        d_scale = float(self.delta_scale)

        class _ExportableQCTCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pad1 = (ks - 1) * d_a
                self.pad2 = (ks - 1) * d_b
                self.b1_conv1 = nn.Conv1d(c_in, ch, ks, dilation=d_a)
                self.b1_conv2 = nn.Conv1d(ch, ch, ks, dilation=d_a)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.se1_fc1 = nn.Linear(ch, se_mid)
                self.se1_fc2 = nn.Linear(se_mid, ch)
                self.b2_conv1 = nn.Conv1d(ch, ch, ks, dilation=d_b)
                self.b2_conv2 = nn.Conv1d(ch, ch, ks, dilation=d_b)
                self.se2_fc1 = nn.Linear(ch, se_mid)
                self.se2_fc2 = nn.Linear(se_mid, ch)
                self.head_med = nn.Linear(2 * ch, 1)

            def forward(self, raw_cgm: Any) -> Any:
                x3 = raw_cgm.unsqueeze(-1) if raw_cgm.dim() == 2 else raw_cgm
                g = x3[:, :, 0:1]
                L = g.shape[1]
                z_abs = (g - mean_f) / std_f
                zero1 = torch.zeros_like(g[:, :1, :])
                z_v1 = torch.cat([zero1, (g[:, 1:, :] - g[:, :-1, :]) / s_scale], dim=1) if L > 1 else zero1
                if L > 3:
                    z_v3 = torch.cat([torch.zeros_like(g[:, :3, :]), (g[:, 3:, :] - g[:, :-3, :]) / (3.0 * s_scale)], dim=1)
                else:
                    z_v3 = z_v1
                if L > 2:
                    z_acc = torch.cat(
                        [torch.zeros_like(g[:, :2, :]), (g[:, 2:, :] - 2.0 * g[:, 1:-1, :] + g[:, :-2, :]) / s_scale],
                        dim=1,
                    )
                else:
                    z_acc = torch.zeros_like(g)
                gc = torch.clamp(g, 20.0, 600.0)
                z_kov = 0.5 * float(KOVATCHEV_GAMMA) * (torch.pow(torch.log(gc), float(KOVATCHEV_ALPHA)) - float(KOVATCHEV_BETA))
                parts = [z_abs, z_v1, z_v3, z_acc, z_kov]
                if x3.shape[2] > 1:
                    parts.append(x3[:, :, 1:])
                z = torch.cat(parts, dim=2).transpose(1, 2)

                y1 = F.relu(self.b1_conv1(F.pad(z, (self.pad1, 0))))
                y1 = self.b1_conv2(F.pad(y1, (self.pad1, 0)))
                h1_pre = F.relu(y1 + self.b1_res(z))
                g1 = torch.sigmoid(self.se1_fc2(F.relu(self.se1_fc1(h1_pre.mean(dim=2))))).unsqueeze(2)
                h1 = h1_pre * g1

                y2 = F.relu(self.b2_conv1(F.pad(h1, (self.pad2, 0))))
                y2 = self.b2_conv2(F.pad(y2, (self.pad2, 0)))
                h2_pre = F.relu(y2 + h1)
                g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(h2_pre.mean(dim=2))))).unsqueeze(2)
                h2 = h2_pre * g2

                feat = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                d_med = self.head_med(feat)
                return torch.clamp(g[:, -1, :] + d_med * d_scale, 20.0, 600.0)

        mod = _ExportableQCTCN()
        with torch.no_grad():
            for attr, key in (
                ("b1_conv1", "b1_1"),
                ("b1_conv2", "b1_2"),
                ("b1_res", "b1_res"),
                ("se1_fc1", "se1_1"),
                ("se1_fc2", "se1_2"),
                ("b2_conv1", "b2_1"),
                ("b2_conv2", "b2_2"),
                ("se2_fc1", "se2_1"),
                ("se2_fc2", "se2_2"),
            ):
                blk_p, idx_s = key.split("_")
                wk = f"{blk_p}_wres" if idx_s == "res" else f"{blk_p}_w{idx_s}"
                bk = f"{blk_p}_bres" if idx_s == "res" else f"{blk_p}_b{idx_s}"
                getattr(mod, attr).weight.copy_(torch.tensor(w[wk], dtype=torch.float32))
                getattr(mod, attr).bias.copy_(torch.tensor(w[bk], dtype=torch.float32))
            mod.head_med.weight.copy_(torch.tensor(w["w_q"][3:4, :], dtype=torch.float32))
            mod.head_med.bias.copy_(torch.tensor(w["b_q"][3:4], dtype=torch.float32))
        mod.eval()
        return mod

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("Cannot serialize unfitted QuantileCQRTCNPredictor.")
        return {
            "architecture": self.architecture,
            "model_id": self.model_id,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "dilations": list(self.dilations),
            "pinball_smoothing": self.pinball_smoothing,
            "optimal_hypo_aversion": self.optimal_hypo_aversion,
            "seed": self.seed,
            "input_length": self._input_length,
            "n_channels": self._n_channels,
            "step_scale": self.step_scale,
            "delta_scale": self.delta_scale,
            "active_backend": self.active_backend,
            "quantile_levels": list(CANONICAL_QUANTILE_LEVELS),
            "scaler": self.scaler.to_dict(),
            "weights": {k: v.tolist() for k, v in self.weights.items()},
            "conformal_state": self._serialize_conformal(),
        }

    @classmethod
    def from_checkpoint_dict(cls, data: Dict[str, Any]) -> "QuantileCQRTCNPredictor":
        dil = data.get("dilations", [1, 3])
        inst = cls(
            channels=int(data["channels"]),
            kernel_size=int(data.get("kernel_size", 3)),
            dilations=(int(dil[0]), int(dil[1])),
            pinball_smoothing=float(data.get("pinball_smoothing", 0.02)),
            seed=int(data.get("seed", 42)),
            model_id=str(data.get("model_id", cls.model_id)),
        )
        inst._input_length = int(data["input_length"]) if data.get("input_length") is not None else None
        inst._n_channels = int(data["n_channels"]) if data.get("n_channels") is not None else 1
        inst.step_scale = float(data.get("step_scale", 5.0))
        inst.delta_scale = float(data["delta_scale"])
        inst.optimal_hypo_aversion = float(data.get("optimal_hypo_aversion", 0.0))
        inst.active_backend = str(data.get("active_backend", "checkpoint"))
        inst.scaler = TrainOnlyStandardScaler.from_dict(data["scaler"])
        inst.weights = {k: np.asarray(v, dtype=np.float64) for k, v in data["weights"].items()}
        inst._restore_conformal(data)
        return inst
