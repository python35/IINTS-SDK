"""Model 2 — Compact GRU Neural Forecaster (`iints-gru-glucose-v1`).

Architecture:
- Single-layer Gated Recurrent Unit (`hidden_size=32` default) over `L=12`
  standardized historical CGM steps, followed by a linear delta head predicting
  `Delta G_{t+30} = G_{t+30} - G_t` (so `G_hat = G_t + Delta_hat`).
- Primary backend: `torch.nn.GRU` (CPU or NVIDIA Jetson CUDA GPU when `torch` is
  installed).
- Deterministic reference fallback: exact analytical NumPy GRU + BPTT + Adam
  implementing the identical gate equations (`r_t, z_t, n_t, h_t`) and identical
  weight shapes `(3*H, C)`, `(3*H, H)` so training, checkpoints, and numerical
  parity verification work in every environment.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from typing import cast
import numpy as np

from iints.forecasting.data.preprocessing import TrainOnlyStandardScaler
from iints.forecasting.models.base import WindowForecaster

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

__all__ = ["TORCH_AVAILABLE", "GRUGlucosePredictor", "numpy_gru_forward"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def numpy_gru_forward(
    x_seq: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    w_out: np.ndarray,
    b_out: np.ndarray,
) -> np.ndarray:
    """Exact PyTorch-equivalent 1-layer GRU forward pass on `x_seq` of shape `(B, L, C)`.

    Gate ordering matches `torch.nn.GRU`: `[reset (r), update (z), new (n)]` each of size `H`.
    """
    bsz, seq_len, _ = x_seq.shape
    hidden = w_hh.shape[1]
    h = np.zeros((bsz, hidden), dtype=np.float64)

    for t in range(seq_len):
        gi = x_seq[:, t, :] @ w_ih.T + b_ih[None, :]
        gh = h @ w_hh.T + b_hh[None, :]
        i_r, i_z, i_n = np.split(gi, 3, axis=1)
        h_r, h_z, h_n = np.split(gh, 3, axis=1)
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        h = (1.0 - z) * n + z * h

    return (h @ w_out.T + b_out[None, :]).ravel()


def _train_numpy_gru(
    z_train: np.ndarray,
    target_delta: np.ndarray,
    z_val: Optional[np.ndarray],
    last_val_mgdl: Optional[np.ndarray],
    y_val_mgdl: Optional[np.ndarray],
    delta_scale: float,
    *,
    hidden_size: int,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> tuple[Dict[str, np.ndarray], List[float], List[float]]:
    """Exact analytical BPTT + Adam optimizer (SmoothL1/Huber loss) for 1-layer GRU in vectorized NumPy."""
    rng = np.random.default_rng(seed)
    n_samples, seq_len, n_feat = z_train.shape
    H = int(hidden_size)
    scale = 1.0 / np.sqrt(max(1, H))
    huber_beta = 0.5

    params: Dict[str, np.ndarray] = {
        "w_ih": rng.uniform(-scale, scale, size=(3 * H, n_feat)).astype(np.float64),
        "w_hh": rng.uniform(-scale, scale, size=(3 * H, H)).astype(np.float64),
        "b_ih": np.zeros(3 * H, dtype=np.float64),
        "b_hh": np.zeros(3 * H, dtype=np.float64),
        "w_out": rng.uniform(-scale, scale, size=(1, H)).astype(np.float64),
        "b_out": np.zeros(1, dtype=np.float64),
    }
    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_num = 0

    best_params = {k: v.copy() for k, v in params.items()}
    best_val = float("inf")
    stale_epochs = 0
    train_losses: List[float] = []
    val_losses: List[float] = []

    n_epochs = max(1, int(max_epochs))
    weight_decay = 1e-4
    lr_min = 0.1 * float(lr)
    for ep in range(n_epochs):
        lr_ep = lr_min + 0.5 * (float(lr) - lr_min) * (1.0 + float(np.cos(np.pi * ep / n_epochs)))
        perm = rng.permutation(n_samples)
        epoch_loss_sum = 0.0

        for start in range(0, n_samples, max(1, int(batch_size))):
            idx = perm[start : start + batch_size]
            xb = z_train[idx]
            yb = target_delta[idx]
            bsz = len(idx)

            # Forward pass caching gates for exact BPTT
            h_hist = np.zeros((seq_len + 1, bsz, H), dtype=np.float64)
            r_hist = np.empty((seq_len, bsz, H), dtype=np.float64)
            z_hist = np.empty((seq_len, bsz, H), dtype=np.float64)
            n_hist = np.empty((seq_len, bsz, H), dtype=np.float64)
            hn_hist = np.empty((seq_len, bsz, H), dtype=np.float64)

            for t in range(seq_len):
                h_prev = h_hist[t]
                gi = xb[:, t, :] @ params["w_ih"].T + params["b_ih"][None, :]
                gh = h_prev @ params["w_hh"].T + params["b_hh"][None, :]
                i_r, i_z, i_n = np.split(gi, 3, axis=1)
                h_r, h_z, h_n = np.split(gh, 3, axis=1)
                r = _sigmoid(i_r + h_r)
                z = _sigmoid(i_z + h_z)
                n = np.tanh(i_n + r * h_n)
                h_hist[t + 1] = (1.0 - z) * n + z * h_prev
                r_hist[t], z_hist[t], n_hist[t], hn_hist[t] = r, z, n, h_n

            h_last = h_hist[seq_len]
            pred = (h_last @ params["w_out"].T + params["b_out"][None, :]).ravel()
            diff = pred - yb
            abs_d = np.abs(diff)
            huber = np.where(abs_d < huber_beta, 0.5 * (diff ** 2) / huber_beta, abs_d - 0.5 * huber_beta)
            epoch_loss_sum += float(np.sum(huber))

            # Exact SmoothL1(beta=0.5) gradient: dL/dpred = clip(diff / beta, -1, 1) / B
            d_pred = (np.clip(diff / huber_beta, -1.0, 1.0) / bsz)[:, None]
            grads = {k: np.zeros_like(v) for k, v in params.items()}
            grads["w_out"] = d_pred.T @ h_last
            grads["b_out"] = np.sum(d_pred, axis=0)

            dh = d_pred @ params["w_out"]
            for t in range(seq_len - 1, -1, -1):
                h_prev = h_hist[t]
                r, z, n, h_n = r_hist[t], z_hist[t], n_hist[t], hn_hist[t]

                dn = dh * (1.0 - z) * (1.0 - n ** 2)
                dz = dh * (h_prev - n) * z * (1.0 - z)
                dr = dn * h_n * r * (1.0 - r)

                d_gi = np.concatenate([dr, dz, dn], axis=1)
                d_gh = np.concatenate([dr, dz, dn * r], axis=1)

                grads["w_ih"] += d_gi.T @ xb[:, t, :]
                grads["b_ih"] += np.sum(d_gi, axis=0)
                grads["w_hh"] += d_gh.T @ h_prev
                grads["b_hh"] += np.sum(d_gh, axis=0)

                dh = dh * z + d_gh @ params["w_hh"]

            step_num += 1
            for k in params:
                g_clip = np.clip(grads[k], -2.0, 2.0)
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g_clip
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g_clip ** 2)
                m_hat = m_state[k] / (1.0 - beta1 ** step_num)
                v_hat = v_state[k] / (1.0 - beta2 ** step_num)
                if not k.startswith("b_"):
                    params[k] *= (1.0 - lr_ep * weight_decay)
                params[k] -= lr_ep * m_hat / (np.sqrt(v_hat) + eps)

        train_losses.append(float(epoch_loss_sum / max(1, n_samples)))

        if z_val is not None and last_val_mgdl is not None and y_val_mgdl is not None and len(z_val) > 0:
            v_norm_delta = numpy_gru_forward(
                z_val,
                params["w_ih"],
                params["w_hh"],
                params["b_ih"],
                params["b_hh"],
                params["w_out"],
                params["b_out"],
            )
            v_pred_mgdl = np.clip(last_val_mgdl + v_norm_delta * delta_scale, 20.0, 600.0)
            v_mae = float(np.mean(np.abs(v_pred_mgdl - y_val_mgdl)))
            val_losses.append(v_mae)
            if v_mae < best_val - 1e-4:
                best_val = v_mae
                best_params = {k: v.copy() for k, v in params.items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        else:
            best_params = {k: v.copy() for k, v in params.items()}

    return best_params, train_losses, val_losses


class GRUGlucosePredictor(WindowForecaster):
    """Compact 1-layer GRU glucose predictor (`iints-gru-glucose-v1`)."""

    model_id = "iints-gru-glucose-v1"
    architecture: Literal["gru"] = "gru"

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 60,
        early_stopping_patience: int = 8,
        seed: int = 42,
        backend: Literal["auto", "torch", "numpy"] = "auto",
        device: str = "auto",
        model_id: str = "iints-gru-glucose-v1",
    ) -> None:
        self.hidden_size = int(hidden_size)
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
            raise ValueError(f"Expected 2-D or 3-D CGM input array, got shape {arr.shape}")
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected non-empty CGM input windows, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("GRUGlucosePredictor received non-finite CGM window values.")
        if check_dims:
            if self._input_length is not None and arr.shape[1] != self._input_length:
                raise ValueError(
                    f"GRUGlucosePredictor expected input_length={self._input_length}, got {arr.shape[1]}."
                )
            if self._n_channels is not None and n_chan != self._n_channels:
                raise ValueError(
                    f"GRUGlucosePredictor expected n_channels={self._n_channels}, got {n_chan}."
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
    ) -> "GRUGlucosePredictor":
        arr_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        if arr_tr.ndim not in (2, 3) or len(arr_tr) == 0 or len(arr_tr) != len(y_tr) or arr_tr.shape[1] < 1:
            raise ValueError("X_train must be non-empty [N, L] or [N, L, C] matching y_train [N].")
        if not (np.all(np.isfinite(arr_tr)) and np.all(np.isfinite(y_tr))):
            raise ValueError("GRUGlucosePredictor.fit requires strictly finite X_train and y_train.")

        self._input_length = int(arr_tr.shape[1])
        self._n_channels = 1 if arr_tr.ndim == 2 else int(arr_tr.shape[2])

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
                    raise ValueError("GRUGlucosePredictor.fit requires strictly finite y_val.")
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
            self.active_backend = "numpy_bptt"
            w, tr_h, va_h = _train_numpy_gru(
                z_tr,
                norm_delta_tr,
                z_val,
                last_val,
                y_v_mgdl,
                self.delta_scale,
                hidden_size=self.hidden_size,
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
        assert torch is not None and nn is not None
        if self.requested_device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(self.requested_device)
        self.active_backend = f"torch:{dev.type}"

        n_feat = z_tr.shape[2]
        fork_devs = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(self.seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(self.seed)
            gru = nn.GRU(input_size=n_feat, hidden_size=self.hidden_size, num_layers=1, batch_first=True).to(dev)
            head = nn.Linear(self.hidden_size, 1).to(dev)

        all_named = list(gru.named_parameters()) + list(head.named_parameters())
        all_params = [p for _, p in all_named]
        decay_params = [p for _, p in all_named if p.ndim >= 2]
        nodecay_params = [p for _, p in all_named if p.ndim < 2]
        foreach_flag = True if dev.type == "cuda" else None
        opt = torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": 1e-4}, {"params": nodecay_params, "weight_decay": 0.0}],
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
        best_state = (
            {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
            {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        )
        stale = 0
        rng = np.random.default_rng(self.seed)
        self.train_loss_history = []
        self.val_mae_history = []

        prev_threads = torch.get_num_threads()
        if dev.type == "cpu" and prev_threads > 2:
            torch.set_num_threads(2)
        try:
            for _ in range(max(1, self.max_epochs)):
                gru.train()
                head.train()
                perm_t = torch.as_tensor(rng.permutation(len(z_tr)), dtype=torch.long, device=dev)
                x_shuf = x_t.index_select(0, perm_t)
                y_shuf = y_t.index_select(0, perm_t)
                ep_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
                bsz_step = max(1, self.batch_size)
                for s in range(0, len(z_tr), bsz_step):
                    xb = x_shuf[s : s + bsz_step]
                    yb = y_shuf[s : s + bsz_step]
                    opt.zero_grad(set_to_none=True)
                    out_seq, _ = gru(xb)
                    pred = head(out_seq[:, -1, :])
                    loss = loss_fn(pred, yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(all_params, 2.0, foreach=foreach_flag)
                    opt.step()
                    ep_loss_t = ep_loss_t + loss.detach() * xb.shape[0]
                sched.step()
                self.train_loss_history.append(float(ep_loss_t.item()) / max(1, len(z_tr)))

                if xv_t is not None and lv_t is not None and yv_t is not None:
                    gru.eval()
                    head.eval()
                    with torch.no_grad():
                        vo, _ = gru(xv_t)
                        vp = head(vo[:, -1, :])
                        pred_mgdl = torch.clamp(lv_t + vp * self.delta_scale, 20.0, 600.0)
                        v_mae = float(torch.mean(torch.abs(pred_mgdl - yv_t)).item())
                    self.val_mae_history.append(v_mae)
                    if v_mae < best_val - 1e-4:
                        best_val = v_mae
                        best_state = (
                            {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                            {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                        )
                        stale = 0
                    else:
                        stale += 1
                        if stale >= self.early_stopping_patience:
                            break
                else:
                    best_state = (
                        {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                        {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    )
        finally:
            if dev.type == "cpu" and torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)

        g_sd, h_sd = best_state
        self.weights = {
            "w_ih": g_sd["weight_ih_l0"].numpy().astype(np.float64),
            "w_hh": g_sd["weight_hh_l0"].numpy().astype(np.float64),
            "b_ih": g_sd["bias_ih_l0"].numpy().astype(np.float64),
            "b_hh": g_sd["bias_hh_l0"].numpy().astype(np.float64),
            "w_out": h_sd["weight"].numpy().astype(np.float64),
            "b_out": h_sd["bias"].numpy().astype(np.float64),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or not self.scaler.is_fitted:
            raise RuntimeError("GRUGlucosePredictor must be fitted before predict().")
        z, last_g = self._prepare_3d(X)
        norm_delta = numpy_gru_forward(
            z,
            self.weights["w_ih"],
            self.weights["w_hh"],
            self.weights["b_ih"],
            self.weights["b_hh"],
            self.weights["w_out"],
            self.weights["b_out"],
        )
        return np.clip(last_g + norm_delta * self.delta_scale, 20.0, 600.0)

    def to_torch_module(self) -> Any:
        """Construct a standalone `torch.nn.Module` populated with fitted weights for ONNX/Jetson."""
        if not TORCH_AVAILABLE or torch is None or nn is None:
            raise ImportError("`torch` is required to construct a PyTorch module for ONNX export.")
        if self.weights is None:
            raise RuntimeError("Fit GRUGlucosePredictor before exporting to PyTorch/ONNX.")

        w = self.weights
        n_feat = int(w["w_ih"].shape[1])
        hidden = int(w["w_hh"].shape[1])
        mean_f = float(self.scaler.mean_mgdl)
        std_f = float(self.scaler.std_mgdl)
        step_f = float(self.step_scale)
        d_scale = float(self.delta_scale)

        has_multi_steps = int(self._input_length or 12) > 1
        has_extra_ch = n_feat > 3

        class _ExportableGRU(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gru = nn.GRU(input_size=n_feat, hidden_size=hidden, num_layers=1, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x_raw: Any) -> Any:
                # x_raw shape: (B, L, C) where channel 0 is raw glucose in mg/dL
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
                out_seq, _ = self.gru(z_in)
                delta = self.head(out_seq[:, -1, :]) * d_scale
                return torch.clamp(last_g + delta, 20.0, 600.0)

        mod = _ExportableGRU()
        with torch.no_grad():
            cast(Any, mod.gru).weight_ih_l0.copy_(torch.tensor(w["w_ih"], dtype=torch.float32))
            cast(Any, mod.gru).weight_hh_l0.copy_(torch.tensor(w["w_hh"], dtype=torch.float32))
            cast(Any, mod.gru).bias_ih_l0.copy_(torch.tensor(w["b_ih"], dtype=torch.float32))
            cast(Any, mod.gru).bias_hh_l0.copy_(torch.tensor(w["b_hh"], dtype=torch.float32))
            mod.head.weight.copy_(torch.tensor(w["w_out"], dtype=torch.float32))
            mod.head.bias.copy_(torch.tensor(w["b_out"], dtype=torch.float32))
        mod.eval()
        return mod

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("GRUGlucosePredictor is not fitted.")
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "hidden_size": self.hidden_size,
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
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "GRUGlucosePredictor":
        inst = cls(
            hidden_size=int(payload["hidden_size"]),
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
