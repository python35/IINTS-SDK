"""Model 3 — Causal Temporal Convolutional Network (`iints-tcn-glucose-v1`).

Architecture:
- Two strictly causal dilated 1D convolution residual blocks (`channels=16`,
  `kernel_size=3`, `dilations=(1, 2)`) giving an exact causal receptive field of
  `1 + (3-1)*(1 + 2)*2 = 13 >= 12` steps, followed by a linear delta head on the
  final causal timestep `t`.
- Uses ONLY static TensorRT-friendly ops (`Conv1d` with left-causal padding,
  `ReLU`, residual `1x1 Conv1d` + `Add`, and `Linear`), making conversion to ONNX
  and NVIDIA Jetson Orin Nano TensorRT (`trtexec --fp16`) completely seamless.
- Dual backend: `torch.nn` (CUDA/CPU) when installed + exact analytical NumPy
  backprop/Adam fallback with identical weight layouts `(C_out, C_in, K)`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np

from iints.forecasting.data.preprocessing import TrainOnlyStandardScaler
from iints.forecasting.models.base import WindowForecaster
from iints.forecasting.models.gru import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

__all__ = ["TCNGlucosePredictor", "numpy_causal_tcn_forward"]


def _causal_conv1d_forward(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    """Strictly causal 1D convolution.

    `x`: `(B, C_in, L)`, `weight`: `(C_out, C_in, K)`, `bias`: `(C_out,)`.
    Output shape: `(B, C_out, L)` — output at `t` depends ONLY on `<= t`.
    """
    bsz, c_in, seq_len = x.shape
    c_out, _, k_size = weight.shape
    pad = (k_size - 1) * int(dilation)
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant") if pad > 0 else x
    out = np.broadcast_to(bias[None, :, None], (bsz, c_out, seq_len)).copy()
    for k in range(k_size):
        offset = k * int(dilation)
        slice_x = x_pad[:, :, offset : offset + seq_len]  # (B, C_in, L)
        # tensordot over C_in: slice_x (B, C_in, L) with weight[:, :, k] (C_out, C_in) -> (B, L, C_out)
        contrib = np.einsum("bcl,oc->bol", slice_x, weight[:, :, k])
        out += contrib
    return out


def _causal_conv1d_backward(
    dout: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    dilation: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, c_in, seq_len = x.shape
    c_out, _, k_size = weight.shape
    pad = (k_size - 1) * int(dilation)
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant") if pad > 0 else x
    dx_pad = np.zeros_like(x_pad)
    dw = np.zeros_like(weight)
    db = np.sum(dout, axis=(0, 2))
    for k in range(k_size):
        offset = k * int(dilation)
        slice_x = x_pad[:, :, offset : offset + seq_len]
        dw[:, :, k] = np.einsum("bol,bcl->oc", dout, slice_x)
        dx_pad[:, :, offset : offset + seq_len] += np.einsum("bol,oc->bcl", dout, weight[:, :, k])
    dx = dx_pad[:, :, pad:] if pad > 0 else dx_pad
    return dx, dw, db


def numpy_causal_tcn_forward(x_blc: np.ndarray, w: Dict[str, np.ndarray], dilations: Tuple[int, int] = (1, 2)) -> np.ndarray:
    """Exact forward pass of the 2-block causal residual TCN on `x_blc` `(B, L, C)`."""
    x = np.transpose(x_blc, (0, 2, 1))  # (B, C_in, L)
    # Block 1 (dilation d0)
    c1 = _causal_conv1d_forward(x, w["b1_w1"], w["b1_b1"], dilations[0])
    a1 = np.maximum(0.0, c1)
    c2 = _causal_conv1d_forward(a1, w["b1_w2"], w["b1_b2"], dilations[0])
    res1 = _causal_conv1d_forward(x, w["b1_wres"], w["b1_bres"], 1)
    h1 = np.maximum(0.0, c2 + res1)

    # Block 2 (dilation d1)
    d1 = _causal_conv1d_forward(h1, w["b2_w1"], w["b2_b1"], dilations[1])
    da1 = np.maximum(0.0, d1)
    d2 = _causal_conv1d_forward(da1, w["b2_w2"], w["b2_b2"], dilations[1])
    h2 = np.maximum(0.0, d2 + h1)

    last_feat = h2[:, :, -1]  # (B, channels)
    return (last_feat @ w["w_out"].T + w["b_out"][None, :]).ravel()


def _train_numpy_tcn(
    z_train: np.ndarray,
    target_delta: np.ndarray,
    z_val: Optional[np.ndarray],
    last_val_mgdl: Optional[np.ndarray],
    y_val_mgdl: Optional[np.ndarray],
    delta_scale: float,
    *,
    channels: int,
    kernel_size: int,
    dilations: Tuple[int, int],
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> tuple[Dict[str, np.ndarray], List[float], List[float]]:
    rng = np.random.default_rng(seed)
    n_samples, _, c_in = z_train.shape
    ch = int(channels)
    ks = int(kernel_size)
    huber_beta = 0.5

    def _he(fan_in: int, shape: tuple[int, ...]) -> np.ndarray:
        return rng.normal(0.0, np.sqrt(2.0 / max(1, fan_in)), size=shape).astype(np.float64)

    params: Dict[str, np.ndarray] = {
        "b1_w1": _he(c_in * ks, (ch, c_in, ks)),
        "b1_b1": np.zeros(ch, dtype=np.float64),
        "b1_w2": _he(ch * ks, (ch, ch, ks)),
        "b1_b2": np.zeros(ch, dtype=np.float64),
        "b1_wres": _he(c_in, (ch, c_in, 1)),
        "b1_bres": np.zeros(ch, dtype=np.float64),
        "b2_w1": _he(ch * ks, (ch, ch, ks)),
        "b2_b1": np.zeros(ch, dtype=np.float64),
        "b2_w2": _he(ch * ks, (ch, ch, ks)),
        "b2_b2": np.zeros(ch, dtype=np.float64),
        "w_out": rng.normal(0.0, 1.0 / np.sqrt(ch), size=(1, ch)).astype(np.float64),
        "b_out": np.zeros(1, dtype=np.float64),
    }
    m_s = {k: np.zeros_like(v) for k, v in params.items()}
    v_s = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    weight_decay = 1e-4
    step_num = 0
    n_epochs = max(1, int(max_epochs))

    best_params = {k: v.copy() for k, v in params.items()}
    best_val = float("inf")
    stale = 0
    tr_hist: List[float] = []
    va_hist: List[float] = []

    for ep in range(n_epochs):
        eta_t = float(lr) * (
            0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_epochs - 1)))
        )
        perm = rng.permutation(n_samples)
        ep_loss = 0.0
        for s in range(0, n_samples, max(1, int(batch_size))):
            idx = perm[s : s + batch_size]
            xb = np.transpose(z_train[idx], (0, 2, 1))
            yb = target_delta[idx]
            bsz = len(idx)

            # Forward
            c1 = _causal_conv1d_forward(xb, params["b1_w1"], params["b1_b1"], dilations[0])
            a1 = np.maximum(0.0, c1)
            c2 = _causal_conv1d_forward(a1, params["b1_w2"], params["b1_b2"], dilations[0])
            res1 = _causal_conv1d_forward(xb, params["b1_wres"], params["b1_bres"], 1)
            s1 = c2 + res1
            h1 = np.maximum(0.0, s1)

            d1 = _causal_conv1d_forward(h1, params["b2_w1"], params["b2_b1"], dilations[1])
            da1 = np.maximum(0.0, d1)
            d2 = _causal_conv1d_forward(da1, params["b2_w2"], params["b2_b2"], dilations[1])
            s2 = d2 + h1
            h2 = np.maximum(0.0, s2)

            last_f = h2[:, :, -1]
            pred = (last_f @ params["w_out"].T + params["b_out"][None, :]).ravel()
            diff = pred - yb
            abs_d = np.abs(diff)
            huber = np.where(abs_d < huber_beta, 0.5 * (diff ** 2) / huber_beta, abs_d - 0.5 * huber_beta)
            ep_loss += float(np.sum(huber))

            # Backward (exact SmoothL1(beta=0.5) gradient)
            grads: Dict[str, np.ndarray] = {}
            d_pred = (np.clip(diff / huber_beta, -1.0, 1.0) / bsz)[:, None]
            grads["w_out"] = d_pred.T @ last_f
            grads["b_out"] = np.sum(d_pred, axis=0)

            dh2 = np.zeros_like(h2)
            dh2[:, :, -1] = d_pred @ params["w_out"]
            ds2 = dh2 * (s2 > 0.0)

            dda1, grads["b2_w2"], grads["b2_b2"] = _causal_conv1d_backward(ds2, da1, params["b2_w2"], dilations[1])
            dd1 = dda1 * (d1 > 0.0)
            dh1_conv, grads["b2_w1"], grads["b2_b1"] = _causal_conv1d_backward(dd1, h1, params["b2_w1"], dilations[1])
            dh1 = ds2 + dh1_conv

            ds1 = dh1 * (s1 > 0.0)
            da1_b, grads["b1_w2"], grads["b1_b2"] = _causal_conv1d_backward(ds1, a1, params["b1_w2"], dilations[0])
            dc1 = da1_b * (c1 > 0.0)
            _, grads["b1_w1"], grads["b1_b1"] = _causal_conv1d_backward(dc1, xb, params["b1_w1"], dilations[0])
            _, grads["b1_wres"], grads["b1_bres"] = _causal_conv1d_backward(ds1, xb, params["b1_wres"], 1)

            step_num += 1
            for k in params:
                g_c = np.clip(grads[k], -2.0, 2.0)
                m_s[k] = beta1 * m_s[k] + (1.0 - beta1) * g_c
                v_s[k] = beta2 * v_s[k] + (1.0 - beta2) * (g_c ** 2)
                mh = m_s[k] / (1.0 - beta1 ** step_num)
                vh = v_s[k] / (1.0 - beta2 ** step_num)
                wd = weight_decay * params[k] if params[k].ndim >= 2 else 0.0
                params[k] -= eta_t * (mh / (np.sqrt(vh) + eps) + wd)

        tr_hist.append(float(ep_loss / max(1, n_samples)))
        if z_val is not None and last_val_mgdl is not None and y_val_mgdl is not None and len(z_val) > 0:
            vp = numpy_causal_tcn_forward(z_val, params, dilations=dilations)
            v_pred_mgdl = np.clip(last_val_mgdl + vp * delta_scale, 20.0, 600.0)
            v_mae = float(np.mean(np.abs(v_pred_mgdl - y_val_mgdl)))
            va_hist.append(v_mae)
            if v_mae < best_val - 1e-4:
                best_val = v_mae
                best_params = {k: v.copy() for k, v in params.items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        else:
            best_params = {k: v.copy() for k, v in params.items()}

    return best_params, tr_hist, va_hist


class TCNGlucosePredictor(WindowForecaster):
    """Compact 2-block Causal TCN glucose predictor (`iints-tcn-glucose-v1`)."""

    model_id = "iints-tcn-glucose-v1"
    architecture: Literal["tcn"] = "tcn"

    def __init__(
        self,
        *,
        channels: int = 16,
        kernel_size: int = 3,
        dilations: Tuple[int, int] = (1, 2),
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 60,
        early_stopping_patience: int = 8,
        seed: int = 42,
        backend: Literal["auto", "torch", "numpy"] = "auto",
        device: str = "auto",
        model_id: str = "iints-tcn-glucose-v1",
    ) -> None:
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = (int(dilations[0]), int(dilations[1]))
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
        self.delta_scale: float = 25.0
        self._input_length: Optional[int] = None
        self._n_channels: Optional[int] = None
        self.weights: Optional[Dict[str, np.ndarray]] = None
        self.train_loss_history: List[float] = []
        self.val_mae_history: List[float] = []
        self.active_backend: str = "uninitialized"

    def _prepare_3d(self, X: np.ndarray, *, check_dims: bool = True) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 2:
            g = arr
            extra = None
            n_chan = 1
        elif arr.ndim == 3 and arr.shape[2] >= 1:
            g = arr[:, :, 0]
            extra = arr[:, :, 1:] if arr.shape[2] > 1 else None
            n_chan = int(arr.shape[2])
        else:
            raise ValueError(f"Expected 2-D or 3-D CGM input, got {arr.shape}")
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected non-empty CGM input windows, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("TCNGlucosePredictor received non-finite CGM window values.")
        if check_dims:
            if self._input_length is not None and arr.shape[1] != self._input_length:
                raise ValueError(
                    f"TCNGlucosePredictor expected input_length={self._input_length}, got {arr.shape[1]}."
                )
            if self._n_channels is not None and n_chan != self._n_channels:
                raise ValueError(
                    f"TCNGlucosePredictor expected n_channels={self._n_channels}, got {n_chan}."
                )
        last_g = g[:, -1]
        z_abs = self.scaler.transform(g)
        z_diff = np.zeros_like(g)
        if g.shape[1] > 1:
            z_diff[:, 1:] = (g[:, 1:] - g[:, :-1]) / self.step_scale
        z_rel0 = (g - g[:, :1]) / self.delta_scale
        feats = [z_abs[:, :, None], z_diff[:, :, None], z_rel0[:, :, None]]
        if extra is not None:
            feats.append(extra)
        return np.concatenate(feats, axis=2), last_g

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "TCNGlucosePredictor":
        arr_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        if arr_tr.ndim not in (2, 3) or len(arr_tr) == 0 or len(arr_tr) != len(y_tr) or arr_tr.shape[1] < 1:
            raise ValueError("X_train must be non-empty [N, L] or [N, L, C] matching y_train [N].")
        if not (np.all(np.isfinite(arr_tr)) and np.all(np.isfinite(y_tr))):
            raise ValueError("TCNGlucosePredictor.fit requires strictly finite X_train and y_train.")

        self._input_length = int(arr_tr.shape[1])
        self._n_channels = 1 if arr_tr.ndim == 2 else int(arr_tr.shape[2])
        # Automatically expand default (1, 2) dilations when lookback L exceeds receptive field 1 + 2*(K-1)*(d1+d2)
        rf = 1 + 2 * (self.kernel_size - 1) * (self.dilations[0] + self.dilations[1])
        if self.dilations == (1, 2) and self._input_length > rf:
            needed = max(3, int(math.ceil((self._input_length - 1) / float(2 * max(1, self.kernel_size - 1)))))
            d1 = max(1, int(math.ceil(needed / 3.0)))
            self.dilations = (d1, max(2, needed - d1))

        g_channel = arr_tr[:, :, 0] if arr_tr.ndim == 3 else arr_tr
        self.scaler.fit(g_channel)
        diffs_tr = np.diff(g_channel, axis=1) if g_channel.shape[1] > 1 else np.zeros_like(g_channel)
        self.step_scale = float(max(1.0, float(np.std(diffs_tr))))
        raw_delta_tr = y_tr - g_channel[:, -1]
        self.delta_scale = float(max(5.0, float(np.std(raw_delta_tr))))

        z_tr, _ = self._prepare_3d(arr_tr, check_dims=True)
        norm_delta_tr = raw_delta_tr / self.delta_scale

        z_val: Optional[np.ndarray] = None
        last_val: Optional[np.ndarray] = None
        y_v_mgdl: Optional[np.ndarray] = None
        if X_val is not None or y_val is not None:
            if X_val is None or y_val is None:
                raise ValueError("Both X_val and y_val must be provided together when using validation early stopping.")
            x_v_arr = np.asarray(X_val, dtype=np.float64)
            y_v_arr = np.asarray(y_val, dtype=np.float64).ravel()
            if len(x_v_arr) != len(y_v_arr):
                raise ValueError("X_val and y_val must have matching sample counts.")
            if len(x_v_arr) > 0:
                if not np.all(np.isfinite(y_v_arr)):
                    raise ValueError("TCNGlucosePredictor.fit requires strictly finite y_val.")
                z_val, last_val = self._prepare_3d(x_v_arr, check_dims=True)
                y_v_mgdl = y_v_arr

        use_torch = (self.requested_backend == "torch") or (
            self.requested_backend == "auto" and TORCH_AVAILABLE
        )
        if self.requested_backend == "torch" and not TORCH_AVAILABLE:
            raise ImportError("PyTorch requested (`backend='torch'`) but `torch` is not installed.")

        if use_torch:
            self._fit_torch(z_tr, norm_delta_tr, z_val, last_val, y_v_mgdl)
        else:
            self.active_backend = "numpy_causal_conv"
            w, tr_h, va_h = _train_numpy_tcn(
                z_tr,
                norm_delta_tr,
                z_val,
                last_val,
                y_v_mgdl,
                self.delta_scale,
                channels=self.channels,
                kernel_size=self.kernel_size,
                dilations=self.dilations,
                lr=self.learning_rate,
                batch_size=self.batch_size,
                max_epochs=self.max_epochs,
                patience=self.early_stopping_patience,
                seed=self.seed,
            )
            self.weights = w
            self.train_loss_history = tr_h
            self.val_mae_history = va_h

        if X_val is not None and y_v_mgdl is not None and len(y_v_mgdl) > 0:
            self.calibrate_conformal(np.asarray(X_val, dtype=np.float64), y_v_mgdl, alpha=0.10)
        else:
            self.calibrate_conformal(arr_tr, y_tr, alpha=0.10)
        return self

    def _fit_torch(
        self,
        z_tr: np.ndarray,
        norm_delta_tr: np.ndarray,
        z_val: Optional[np.ndarray],
        last_val_mgdl: Optional[np.ndarray],
        y_val_mgdl: Optional[np.ndarray],
    ) -> None:
        assert torch is not None and nn is not None and F is not None
        dev = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.requested_device == "auto"
            else torch.device(self.requested_device)
        )
        self.active_backend = f"torch:{dev.type}"
        c_in = z_tr.shape[2]
        ch, ks = self.channels, self.kernel_size
        d0, d1 = self.dilations

        class _TorchTCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.b1_c1 = nn.Conv1d(c_in, ch, ks, dilation=d0)
                self.b1_c2 = nn.Conv1d(ch, ch, ks, dilation=d0)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.b2_c1 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.b2_c2 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.head = nn.Linear(ch, 1)

            def forward(self, x_blc: Any) -> Any:
                x = x_blc.transpose(1, 2)
                p0 = (ks - 1) * d0
                p1 = (ks - 1) * d1
                a1 = F.relu(self.b1_c1(F.pad(x, (p0, 0))))
                c2 = self.b1_c2(F.pad(a1, (p0, 0)))
                h1 = F.relu(c2 + self.b1_res(x))
                da1 = F.relu(self.b2_c1(F.pad(h1, (p1, 0))))
                d2 = self.b2_c2(F.pad(da1, (p1, 0)))
                h2 = F.relu(d2 + h1)
                return self.head(h2[:, :, -1])

        fork_devs = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(self.seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(self.seed)
            net = _TorchTCN().to(dev)

        all_params = [p for _, p in net.named_parameters()]
        decay_p = [p for _, p in net.named_parameters() if p.ndim >= 2]
        nodecay_p = [p for _, p in net.named_parameters() if p.ndim < 2]
        foreach_flag = True if dev.type == "cuda" else None
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 1e-4}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=self.learning_rate,
            foreach=foreach_flag,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.max_epochs), eta_min=0.1 * self.learning_rate
        )
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        x_t = torch.tensor(z_tr, dtype=torch.float32, device=dev)
        y_t = torch.tensor(norm_delta_tr[:, None], dtype=torch.float32, device=dev)
        xv_t = torch.tensor(z_val, dtype=torch.float32, device=dev) if z_val is not None else None
        lv_t = torch.tensor(last_val_mgdl[:, None], dtype=torch.float32, device=dev) if last_val_mgdl is not None else None
        yv_t = torch.tensor(y_val_mgdl[:, None], dtype=torch.float32, device=dev) if y_val_mgdl is not None else None

        best_val = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        stale = 0
        rng = np.random.default_rng(self.seed)
        self.train_loss_history = []
        self.val_mae_history = []

        prev_threads = torch.get_num_threads()
        if dev.type == "cpu" and prev_threads > 2:
            torch.set_num_threads(2)
        try:
            for _ in range(max(1, self.max_epochs)):
                net.train()
                perm_t = torch.as_tensor(rng.permutation(len(z_tr)), dtype=torch.long, device=dev)
                x_shuf = x_t.index_select(0, perm_t)
                y_shuf = y_t.index_select(0, perm_t)
                ep_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
                bsz_step = max(1, self.batch_size)
                for s in range(0, len(z_tr), bsz_step):
                    xb = x_shuf[s : s + bsz_step]
                    yb = y_shuf[s : s + bsz_step]
                    opt.zero_grad(set_to_none=True)
                    pred = net(xb)
                    loss = loss_fn(pred, yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(all_params, 2.0, foreach=foreach_flag)
                    opt.step()
                    ep_loss_t = ep_loss_t + loss.detach() * xb.shape[0]
                sched.step()
                self.train_loss_history.append(float(ep_loss_t.item()) / max(1, len(z_tr)))

                if xv_t is not None and lv_t is not None and yv_t is not None:
                    net.eval()
                    with torch.no_grad():
                        vp = net(xv_t)
                        pred_mgdl = torch.clamp(lv_t + vp * self.delta_scale, 20.0, 600.0)
                        v_mae = float(torch.mean(torch.abs(pred_mgdl - yv_t)).item())
                    self.val_mae_history.append(v_mae)
                    if v_mae < best_val - 1e-4:
                        best_val = v_mae
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        stale = 0
                    else:
                        stale += 1
                        if stale >= self.early_stopping_patience:
                            break
                else:
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        finally:
            if dev.type == "cpu" and torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)
        self.weights = {
            "b1_w1": best_sd["b1_c1.weight"].numpy().astype(np.float64),
            "b1_b1": best_sd["b1_c1.bias"].numpy().astype(np.float64),
            "b1_w2": best_sd["b1_c2.weight"].numpy().astype(np.float64),
            "b1_b2": best_sd["b1_c2.bias"].numpy().astype(np.float64),
            "b1_wres": best_sd["b1_res.weight"].numpy().astype(np.float64),
            "b1_bres": best_sd["b1_res.bias"].numpy().astype(np.float64),
            "b2_w1": best_sd["b2_c1.weight"].numpy().astype(np.float64),
            "b2_b1": best_sd["b2_c1.bias"].numpy().astype(np.float64),
            "b2_w2": best_sd["b2_c2.weight"].numpy().astype(np.float64),
            "b2_b2": best_sd["b2_c2.bias"].numpy().astype(np.float64),
            "w_out": best_sd["head.weight"].numpy().astype(np.float64),
            "b_out": best_sd["head.bias"].numpy().astype(np.float64),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or not self.scaler.is_fitted:
            raise RuntimeError("TCNGlucosePredictor must be fitted before predict().")
        z, last_g = self._prepare_3d(X)
        norm_delta = numpy_causal_tcn_forward(z, self.weights, dilations=self.dilations)
        return np.clip(last_g + norm_delta * self.delta_scale, 20.0, 600.0)

    def to_torch_module(self) -> Any:
        """Construct a standalone static-shape TensorRT-ready `torch.nn.Module`."""
        if not TORCH_AVAILABLE or torch is None or nn is None or F is None:
            raise ImportError("`torch` is required to construct a PyTorch module for ONNX export.")
        if self.weights is None:
            raise RuntimeError("Fit TCNGlucosePredictor before exporting to PyTorch/ONNX.")

        w = self.weights
        c_in = int(w["b1_w1"].shape[1])
        ch = int(w["b1_w1"].shape[0])
        ks = int(w["b1_w1"].shape[2])
        d0, d1 = self.dilations
        mean_f = float(self.scaler.mean_mgdl)
        std_f = float(self.scaler.std_mgdl)
        step_f = float(self.step_scale)
        d_scale = float(self.delta_scale)

        has_multi_steps = int(self._input_length or 12) > 1
        has_extra_ch = c_in > 3

        class _ExportableTCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.b1_c1 = nn.Conv1d(c_in, ch, ks, dilation=d0)
                self.b1_c2 = nn.Conv1d(ch, ch, ks, dilation=d0)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.b2_c1 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.b2_c2 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.head = nn.Linear(ch, 1)

            def forward(self, x_raw: Any) -> Any:
                g = x_raw[:, :, 0:1]
                last_g = g[:, -1, :]
                z_abs = (g - mean_f) / std_f
                if has_multi_steps:
                    z_diff = torch.cat([torch.zeros_like(g[:, :1, :]), (g[:, 1:, :] - g[:, :-1, :]) / step_f], dim=1)
                else:
                    z_diff = torch.zeros_like(g)
                z_rel0 = (g - g[:, :1, :]) / d_scale
                feats = [z_abs, z_diff, z_rel0]
                if has_extra_ch:
                    feats.append(x_raw[:, :, 1:])
                z_in = torch.cat(feats, dim=2)
                x = z_in.transpose(1, 2)
                p0 = (ks - 1) * d0
                p1 = (ks - 1) * d1
                a1 = F.relu(self.b1_c1(F.pad(x, (p0, 0))))
                c2 = self.b1_c2(F.pad(a1, (p0, 0)))
                h1 = F.relu(c2 + self.b1_res(x))
                da1 = F.relu(self.b2_c1(F.pad(h1, (p1, 0))))
                d2 = self.b2_c2(F.pad(da1, (p1, 0)))
                h2 = F.relu(d2 + h1)
                delta = self.head(h2[:, :, -1]) * d_scale
                return torch.clamp(last_g + delta, 20.0, 600.0)

        mod = _ExportableTCN()
        assert mod.b1_c1.bias is not None
        assert mod.b1_c2.bias is not None
        assert mod.b1_res.bias is not None
        assert mod.b2_c1.bias is not None
        assert mod.b2_c2.bias is not None
        with torch.no_grad():
            mod.b1_c1.weight.copy_(torch.tensor(w["b1_w1"], dtype=torch.float32))
            mod.b1_c1.bias.copy_(torch.tensor(w["b1_b1"], dtype=torch.float32))
            mod.b1_c2.weight.copy_(torch.tensor(w["b1_w2"], dtype=torch.float32))
            mod.b1_c2.bias.copy_(torch.tensor(w["b1_b2"], dtype=torch.float32))
            mod.b1_res.weight.copy_(torch.tensor(w["b1_wres"], dtype=torch.float32))
            mod.b1_res.bias.copy_(torch.tensor(w["b1_bres"], dtype=torch.float32))
            mod.b2_c1.weight.copy_(torch.tensor(w["b2_w1"], dtype=torch.float32))
            mod.b2_c1.bias.copy_(torch.tensor(w["b2_b1"], dtype=torch.float32))
            mod.b2_c2.weight.copy_(torch.tensor(w["b2_w2"], dtype=torch.float32))
            mod.b2_c2.bias.copy_(torch.tensor(w["b2_b2"], dtype=torch.float32))
            mod.head.weight.copy_(torch.tensor(w["w_out"], dtype=torch.float32))
            mod.head.bias.copy_(torch.tensor(w["b_out"], dtype=torch.float32))
        mod.eval()
        return mod

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("TCNGlucosePredictor is not fitted.")
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "dilations": list(self.dilations),
            "input_length": self._input_length,
            "n_channels": self._n_channels,
            "seed": self.seed,
            "active_backend": self.active_backend,
            "scaler": self.scaler.to_dict(),
            "step_scale": self.step_scale,
            "delta_scale": self.delta_scale,
            "weights": {k: v.tolist() for k, v in self.weights.items()},
            "train_loss_history": self.train_loss_history,
            "val_mae_history": self.val_mae_history,
            "conformal_state": self._serialize_conformal(),
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "TCNGlucosePredictor":
        dil = payload.get("dilations", [1, 2])
        inst = cls(
            channels=int(payload["channels"]),
            kernel_size=int(payload["kernel_size"]),
            dilations=(int(dil[0]), int(dil[1])),
            seed=int(payload.get("seed", 42)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        inst._input_length = int(payload["input_length"]) if payload.get("input_length") is not None else None
        inst._n_channels = int(payload["n_channels"]) if payload.get("n_channels") is not None else None
        inst.active_backend = str(payload.get("active_backend", "restored"))
        inst.scaler = TrainOnlyStandardScaler.from_dict(payload["scaler"])
        inst.step_scale = float(payload.get("step_scale", 5.0))
        inst.delta_scale = float(payload["delta_scale"])
        inst.weights = {k: np.asarray(v, dtype=np.float64) for k, v in payload["weights"].items()}
        inst.train_loss_history = [float(x) for x in payload.get("train_loss_history", [])]
        inst.val_mae_history = [float(x) for x in payload.get("val_mae_history", [])]
        inst._restore_conformal(payload)
        return inst
