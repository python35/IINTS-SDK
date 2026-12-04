"""Model 4 — Causal Squeeze-and-Excitation Attention TCN (`iints-atcn-glucose-v1`).

Mathematical & architectural advances over standard `TCNGlucosePredictor`:
1. **5-Channel Causal Kinematic & Kovatchev Manifold Front-End**:
   - Standardized glucose :math:`z_t = (G_t - \\mu)/\\sigma`
   - 1-step causal velocity :math:`(G_t - G_{t-1}) / s_{\\text{step}}`
   - 3-step smoothed causal velocity :math:`(G_t - G_{t-3}) / (3 s_{\\text{step}})` (filters high-frequency CGM noise)
   - Causal second-order acceleration :math:`(G_t - 2G_{t-1} + G_{t-2}) / s_{\\text{step}}`
   - Exact Kovatchev logarithmic risk coordinate :math:`0.5 \\cdot 1.509 ((\\ln G_t)^{1.084} - 5.381)`
   - Plus optional causal exogenous channels (`IOB`, `Insulin Activity`, `COB`, `Carb Ra`, `Circadian`).
2. **Squeeze-and-Excitation (SE) Channel Attention + Multi-Scale Skip Readout**:
   - Causal residual dilated Conv1d blocks (`d = (1, 3)` by default, receptive field `17 >= 12`)
     with channel-wise SE gating over causal temporal summaries and concatenated multi-scale
     skip readout (`[h1_last, h2_last] -> Linear`) so both fast derivatives and slow PK/PD states
     couple directly to the output head.
3. **Proper Composite Kovatchev Risk + SmoothL1 Loss (`kovatchev_loss_weight`)**:
   - Combines normalized delta Huber loss with Kovatchev symmetrized SmoothL1 loss
     :math:`f(G) = 1.509 ((\\ln G)^{1.084} - 5.381)`, increasing gradient precision in
     hypoglycemia (`<70 mg/dL`) without breaking point-forecast unbiasedness (:math:`f(\\hat{y})=f(y) \\iff \\hat{y}=y`).
4. **L2-Anchored Per-Participant Personalization (`finetune_for_subject`)**:
   - Adapts a population-pretrained checkpoint strictly on a participant's own `train_fit`
     with proximal anchor :math:`\\mu \\|\\theta - \\theta_{\\text{pop}}\\|_2^2` and `val_tune` safety gating.
5. **100% Static TensorRT / ONNX Opset-17 Compatible** (`Conv1d`, `Pad`, `ReLU`, `Sigmoid`, `Mul`, `Linear`).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from iints.analysis.glycemic_math import KOVATCHEV_ALPHA, KOVATCHEV_BETA, KOVATCHEV_GAMMA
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

__all__ = ["CausalAttentionTCNPredictor", "numpy_atcn_forward"]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def numpy_atcn_forward(
    z_blc: np.ndarray,
    w: Dict[str, np.ndarray],
    dilations: Tuple[int, int] = (1, 3),
) -> np.ndarray:
    """Exact NumPy forward pass matching `_TorchATCN` bit-for-bit up to FP32 precision."""
    x = np.transpose(z_blc, (0, 2, 1))  # (B, C_in, L)
    # Block 1
    c1 = _causal_conv1d_forward(x, w["b1_w1"], w["b1_b1"], dilations[0])
    a1 = np.maximum(0.0, c1)
    c2 = _causal_conv1d_forward(a1, w["b1_w2"], w["b1_b2"], dilations[0])
    res1 = _causal_conv1d_forward(x, w["b1_wres"], w["b1_bres"], 1)
    h1_pre = np.maximum(0.0, c2 + res1)
    # SE Gate 1 over causal temporal mean
    s1_pool = np.mean(h1_pre, axis=2)  # (B, C)
    se1_hid = np.maximum(0.0, s1_pool @ w["se1_w1"].T + w["se1_b1"][None, :])
    se1_gate = _sigmoid_np(se1_hid @ w["se1_w2"].T + w["se1_b2"][None, :])[:, :, None]
    h1 = h1_pre * se1_gate

    # Block 2
    d1 = _causal_conv1d_forward(h1, w["b2_w1"], w["b2_b1"], dilations[1])
    da1 = np.maximum(0.0, d1)
    d2 = _causal_conv1d_forward(da1, w["b2_w2"], w["b2_b2"], dilations[1])
    h2_pre = np.maximum(0.0, d2 + h1)
    s2_pool = np.mean(h2_pre, axis=2)
    se2_hid = np.maximum(0.0, s2_pool @ w["se2_w1"].T + w["se2_b1"][None, :])
    se2_gate = _sigmoid_np(se2_hid @ w["se2_w2"].T + w["se2_b2"][None, :])[:, :, None]
    h2 = h2_pre * se2_gate

    feat = np.concatenate([h1[:, :, -1], h2[:, :, -1]], axis=1)  # (B, 2*C)
    return (feat @ w["w_out"].T + w["b_out"][None, :]).ravel()


class CausalAttentionTCNPredictor(WindowForecaster):
    """Multi-scale Squeeze-and-Excitation Causal TCN (`iints-atcn-glucose-v1`)."""

    model_id = "iints-atcn-glucose-v1"
    architecture: Literal["atcn"] = "atcn"  # type: ignore[assignment]

    def __init__(
        self,
        *,
        channels: int = 24,
        kernel_size: int = 3,
        dilations: Tuple[int, int] = (1, 3),
        kovatchev_loss_weight: float = 0.0,
        learning_rate: float = 1.5e-3,
        batch_size: int = 256,
        max_epochs: int = 30,
        early_stopping_patience: int = 7,
        seed: int = 42,
        backend: Literal["auto", "torch", "numpy"] = "auto",
        device: str = "auto",
        model_id: str = "iints-atcn-glucose-v1",
    ) -> None:
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = (int(dilations[0]), int(dilations[1]))
        self.kovatchev_loss_weight = float(np.clip(kovatchev_loss_weight, 0.0, 0.95))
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
            raise ValueError("CausalAttentionTCNPredictor received non-finite values.")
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

    def _build_torch_net(self, c_in: int, dev: Any) -> Any:
        assert torch is not None and nn is not None and F is not None
        ch, ks = self.channels, self.kernel_size
        d0, d1 = self.dilations
        se_mid = max(4, ch // 3)

        class _TorchATCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.b1_c1 = nn.Conv1d(c_in, ch, ks, dilation=d0)
                self.b1_c2 = nn.Conv1d(ch, ch, ks, dilation=d0)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.se1_fc1 = nn.Linear(ch, se_mid)
                self.se1_fc2 = nn.Linear(se_mid, ch)

                self.b2_c1 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.b2_c2 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.se2_fc1 = nn.Linear(ch, se_mid)
                self.se2_fc2 = nn.Linear(se_mid, ch)

                self.head = nn.Linear(2 * ch, 1)

            def forward(self, x_blc: Any) -> Any:
                x = x_blc.transpose(1, 2)
                p0 = (ks - 1) * d0
                p1 = (ks - 1) * d1

                a1 = F.relu(self.b1_c1(F.pad(x, (p0, 0))))
                c2 = self.b1_c2(F.pad(a1, (p0, 0)))
                h1_pre = F.relu(c2 + self.b1_res(x))
                g1 = torch.sigmoid(self.se1_fc2(F.relu(self.se1_fc1(h1_pre.mean(dim=2))))).unsqueeze(2)
                h1 = h1_pre * g1

                da1 = F.relu(self.b2_c1(F.pad(h1, (p1, 0))))
                d2 = self.b2_c2(F.pad(da1, (p1, 0)))
                h2_pre = F.relu(d2 + h1)
                g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(h2_pre.mean(dim=2))))).unsqueeze(2)
                h2 = h2_pre * g2

                cat_last = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                return self.head(cat_last)

        fork_devs = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(self.seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(self.seed)
            net = _TorchATCN().to(dev)
        return net

    @staticmethod
    def _extract_sd_weights(sd: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return {
            "b1_w1": sd["b1_c1.weight"].numpy().astype(np.float64),
            "b1_b1": sd["b1_c1.bias"].numpy().astype(np.float64),
            "b1_w2": sd["b1_c2.weight"].numpy().astype(np.float64),
            "b1_b2": sd["b1_c2.bias"].numpy().astype(np.float64),
            "b1_wres": sd["b1_res.weight"].numpy().astype(np.float64),
            "b1_bres": sd["b1_res.bias"].numpy().astype(np.float64),
            "se1_w1": sd["se1_fc1.weight"].numpy().astype(np.float64),
            "se1_b1": sd["se1_fc1.bias"].numpy().astype(np.float64),
            "se1_w2": sd["se1_fc2.weight"].numpy().astype(np.float64),
            "se1_b2": sd["se1_fc2.bias"].numpy().astype(np.float64),
            "b2_w1": sd["b2_c1.weight"].numpy().astype(np.float64),
            "b2_b1": sd["b2_c1.bias"].numpy().astype(np.float64),
            "b2_w2": sd["b2_c2.weight"].numpy().astype(np.float64),
            "b2_b2": sd["b2_c2.bias"].numpy().astype(np.float64),
            "se2_w1": sd["se2_fc1.weight"].numpy().astype(np.float64),
            "se2_b1": sd["se2_fc1.bias"].numpy().astype(np.float64),
            "se2_w2": sd["se2_fc2.weight"].numpy().astype(np.float64),
            "se2_b2": sd["se2_fc2.bias"].numpy().astype(np.float64),
            "w_out": sd["head.weight"].numpy().astype(np.float64),
            "b_out": sd["head.bias"].numpy().astype(np.float64),
        }

    @staticmethod
    def _load_weights_into_net(net: Any, w: Dict[str, np.ndarray], dev: Any) -> None:
        assert torch is not None
        mapping = {
            "b1_c1.weight": "b1_w1",
            "b1_c1.bias": "b1_b1",
            "b1_c2.weight": "b1_w2",
            "b1_c2.bias": "b1_b2",
            "b1_res.weight": "b1_wres",
            "b1_res.bias": "b1_bres",
            "se1_fc1.weight": "se1_w1",
            "se1_fc1.bias": "se1_b1",
            "se1_fc2.weight": "se1_w2",
            "se1_fc2.bias": "se1_b2",
            "b2_c1.weight": "b2_w1",
            "b2_c1.bias": "b2_b1",
            "b2_c2.weight": "b2_w2",
            "b2_c2.bias": "b2_b2",
            "se2_fc1.weight": "se2_w1",
            "se2_fc1.bias": "se2_b1",
            "se2_fc2.weight": "se2_w2",
            "se2_fc2.bias": "se2_b2",
            "head.weight": "w_out",
            "head.bias": "b_out",
        }
        with torch.no_grad():
            sd = net.state_dict()
            for t_key, w_key in mapping.items():
                sd[t_key].copy_(torch.tensor(w[w_key], dtype=torch.float32, device=dev))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CausalAttentionTCNPredictor":
        if not TORCH_AVAILABLE or torch is None or nn is None:
            raise ImportError("CausalAttentionTCNPredictor requires PyTorch (`torch`).")

        arr_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        if arr_tr.ndim not in (2, 3) or len(arr_tr) == 0 or len(arr_tr) != len(y_tr):
            raise ValueError("X_train must be non-empty [N, L] or [N, L, C] matching y_train [N].")

        self._input_length = int(arr_tr.shape[1])
        self._n_channels = 1 if arr_tr.ndim == 2 else int(arr_tr.shape[2])

        rf = 1 + 2 * (self.kernel_size - 1) * (self.dilations[0] + self.dilations[1])
        if self._input_length > rf:
            needed = max(4, int(math.ceil((self._input_length - 1) / float(2 * max(1, self.kernel_size - 1)))))
            d0 = max(1, int(math.ceil(needed / 3.0)))
            self.dilations = (d0, max(2, needed - d0))

        g_tr = arr_tr[:, :, 0] if arr_tr.ndim == 3 else arr_tr
        self.scaler.fit(g_tr)
        diffs_tr = np.diff(g_tr, axis=1) if g_tr.shape[1] > 1 else np.zeros_like(g_tr)
        self.step_scale = float(max(1.0, float(np.std(diffs_tr))))
        raw_delta_tr = y_tr - g_tr[:, -1]
        self.delta_scale = float(max(5.0, float(np.std(raw_delta_tr))))

        z_tr, last_tr = self._prepare_3d(arr_tr, check_dims=True)
        norm_delta_tr = raw_delta_tr / self.delta_scale

        z_val, last_val, y_v_mgdl = None, None, None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            x_v_arr = np.asarray(X_val, dtype=np.float64)
            y_v_mgdl = np.asarray(y_val, dtype=np.float64).ravel()
            z_val, last_val = self._prepare_3d(x_v_arr, check_dims=True)

        self._train_torch_loop(
            z_tr,
            last_tr,
            y_tr,
            norm_delta_tr,
            z_val,
            last_val,
            y_v_mgdl,
            init_weights=None,
            anchor_mu=0.0,
            lr_override=None,
            epochs_override=None,
        )

        if X_val is not None and y_v_mgdl is not None and len(y_v_mgdl) > 0:
            self.calibrate_conformal(np.asarray(X_val, dtype=np.float64), y_v_mgdl, alpha=0.10)
        else:
            self.calibrate_conformal(arr_tr, y_tr, alpha=0.10)
        return self

    def finetune_for_subject(
        self,
        X_subj_train: np.ndarray,
        y_subj_train: np.ndarray,
        X_subj_val: np.ndarray,
        y_subj_val: np.ndarray,
        *,
        lr: float = 3e-4,
        max_epochs: int = 12,
        anchor_mu: float = 0.02,
    ) -> "CausalAttentionTCNPredictor":
        """Create an L2-anchored personalized copy on subject's `train_fit`, gated strictly by `val_tune`."""
        if self.weights is None:
            raise RuntimeError("Population model must be fitted before finetune_for_subject().")
        clone = copy.deepcopy(self)
        if len(X_subj_train) < 32 or len(X_subj_val) < 16:
            return clone

        arr_tr = np.asarray(X_subj_train, dtype=np.float64)
        y_tr = np.asarray(y_subj_train, dtype=np.float64).ravel()
        arr_va = np.asarray(X_subj_val, dtype=np.float64)
        y_va = np.asarray(y_subj_val, dtype=np.float64).ravel()

        pop_val_mae = float(np.mean(np.abs(self.predict(arr_va) - y_va)))
        z_tr, last_tr = clone._prepare_3d(arr_tr, check_dims=True)
        norm_delta_tr = (y_tr - last_tr) / clone.delta_scale
        z_va, last_va = clone._prepare_3d(arr_va, check_dims=True)

        clone._train_torch_loop(
            z_tr,
            last_tr,
            y_tr,
            norm_delta_tr,
            z_va,
            last_va,
            y_va,
            init_weights=self.weights,
            anchor_mu=float(anchor_mu),
            lr_override=float(lr),
            epochs_override=int(max_epochs),
        )
        ft_val_mae = float(np.mean(np.abs(clone.predict(arr_va) - y_va)))
        # Strict validation safety gate: revert to population checkpoint if val_tune did not improve!
        if ft_val_mae >= pop_val_mae - 1e-4:
            clone.weights = copy.deepcopy(self.weights)
        return clone

    def _train_torch_loop(
        self,
        z_tr: np.ndarray,
        last_tr_mgdl: np.ndarray,
        y_tr_mgdl: np.ndarray,
        norm_delta_tr: np.ndarray,
        z_val: Optional[np.ndarray],
        last_val_mgdl: Optional[np.ndarray],
        y_val_mgdl: Optional[np.ndarray],
        *,
        init_weights: Optional[Dict[str, np.ndarray]],
        anchor_mu: float,
        lr_override: Optional[float],
        epochs_override: Optional[int],
    ) -> None:
        assert torch is not None and nn is not None
        dev = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.requested_device == "auto"
            else torch.device(self.requested_device)
        )
        self.active_backend = f"torch:{dev.type}"
        net = self._build_torch_net(z_tr.shape[2], dev)
        if init_weights is not None:
            self._load_weights_into_net(net, init_weights, dev)

        anchor_tensors: Optional[List[Any]] = None
        all_params = [p for _, p in net.named_parameters()]
        if init_weights is not None and anchor_mu > 0.0:
            anchor_tensors = [p.detach().clone() for p in all_params]

        lr_use = lr_override if lr_override is not None else self.learning_rate
        ep_use = epochs_override if epochs_override is not None else self.max_epochs
        foreach_flag = True if dev.type == "cuda" else None

        decay_p = [p for _, p in net.named_parameters() if p.ndim >= 2]
        nodecay_p = [p for _, p in net.named_parameters() if p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 1e-4}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr_use,
            foreach=foreach_flag,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep_use), eta_min=0.1 * lr_use)
        huber_delta = nn.SmoothL1Loss(beta=0.5)
        huber_kov = nn.SmoothL1Loss(beta=0.25)
        lam_kov = self.kovatchev_loss_weight

        x_t = torch.tensor(z_tr, dtype=torch.float32, device=dev)
        y_nd_t = torch.tensor(norm_delta_tr[:, None], dtype=torch.float32, device=dev)
        l_tr_t = torch.tensor(last_tr_mgdl[:, None], dtype=torch.float32, device=dev)
        y_mg_t = torch.tensor(y_tr_mgdl[:, None], dtype=torch.float32, device=dev)
        f_true_t = (
            KOVATCHEV_GAMMA * (torch.pow(torch.log(torch.clamp(y_mg_t, 22.0, 580.0)), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)
            if lam_kov > 0.0
            else None
        )

        xv_t = torch.tensor(z_val, dtype=torch.float32, device=dev) if z_val is not None else None
        lv_t = torch.tensor(last_val_mgdl[:, None], dtype=torch.float32, device=dev) if last_val_mgdl is not None else None
        yv_t = torch.tensor(y_val_mgdl[:, None], dtype=torch.float32, device=dev) if y_val_mgdl is not None else None

        best_val = float("inf")
        if xv_t is not None and lv_t is not None and yv_t is not None and init_weights is not None:
            net.eval()
            with torch.no_grad():
                vp0 = net(xv_t)
                best_val = float(torch.mean(torch.abs(torch.clamp(lv_t + vp0 * self.delta_scale, 20.0, 600.0) - yv_t)).item())
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        stale = 0
        rng = np.random.default_rng(self.seed)
        bsz_step = max(1, min(self.batch_size, len(z_tr)))
        self.train_loss_history = []
        self.val_mae_history = []

        for _ in range(max(1, ep_use)):
            net.train()
            perm_t = torch.as_tensor(rng.permutation(len(z_tr)), dtype=torch.long, device=dev)
            x_shuf = x_t.index_select(0, perm_t)
            ynd_shuf = y_nd_t.index_select(0, perm_t)
            ltr_shuf = l_tr_t.index_select(0, perm_t) if lam_kov > 0.0 else None
            ftrue_shuf = f_true_t.index_select(0, perm_t) if f_true_t is not None else None

            ep_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
            for s in range(0, len(z_tr), bsz_step):
                xb = x_shuf[s : s + bsz_step]
                yb_nd = ynd_shuf[s : s + bsz_step]
                opt.zero_grad(set_to_none=True)
                pred_nd = net(xb)
                loss = huber_delta(pred_nd, yb_nd)

                if lam_kov > 0.0 and ltr_shuf is not None and ftrue_shuf is not None:
                    lb = ltr_shuf[s : s + bsz_step]
                    fb = ftrue_shuf[s : s + bsz_step]
                    pred_mgdl = torch.clamp(lb + pred_nd * self.delta_scale, 22.0, 580.0)
                    f_pred = KOVATCHEV_GAMMA * (torch.pow(torch.log(pred_mgdl), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)
                    loss = (1.0 - lam_kov) * loss + lam_kov * huber_kov(f_pred, fb)

                if anchor_tensors is not None and anchor_mu > 0.0:
                    prox = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(all_params, anchor_tensors))
                    loss = loss + 0.5 * anchor_mu * prox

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
                    v_pred = torch.clamp(lv_t + vp * self.delta_scale, 20.0, 600.0)
                    v_mae = float(torch.mean(torch.abs(v_pred - yv_t)).item())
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

        self.weights = self._extract_sd_weights(best_sd)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or not self.scaler.is_fitted:
            raise RuntimeError("CausalAttentionTCNPredictor must be fitted before predict().")
        z, last_g = self._prepare_3d(X)
        norm_delta = numpy_atcn_forward(z, self.weights, dilations=self.dilations)
        return np.clip(last_g + norm_delta * self.delta_scale, 20.0, 600.0)

    def to_torch_module(self) -> Any:
        """Construct a static-shape ONNX opset-17 & TensorRT FP16 `.plan`-ready `torch.nn.Module`."""
        if not TORCH_AVAILABLE or torch is None or nn is None or F is None:
            raise ImportError("`torch` is required to export CausalAttentionTCNPredictor to ONNX.")
        if self.weights is None:
            raise RuntimeError("Fit CausalAttentionTCNPredictor before exporting to ONNX.")

        w = self.weights
        c_in = int(w["b1_w1"].shape[1])
        ch = int(w["b1_w1"].shape[0])
        ks = int(w["b1_w1"].shape[2])
        se_mid = int(w["se1_w1"].shape[0])
        d0, d1 = self.dilations
        mean_f = float(self.scaler.mean_mgdl)
        std_f = float(self.scaler.std_mgdl)
        step_f = float(self.step_scale)
        d_scale = float(self.delta_scale)
        L = int(self._input_length or 12)
        has_extra = c_in > 5

        class _ExportableATCN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.b1_c1 = nn.Conv1d(c_in, ch, ks, dilation=d0)
                self.b1_c2 = nn.Conv1d(ch, ch, ks, dilation=d0)
                self.b1_res = nn.Conv1d(c_in, ch, 1)
                self.se1_fc1 = nn.Linear(ch, se_mid)
                self.se1_fc2 = nn.Linear(se_mid, ch)

                self.b2_c1 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.b2_c2 = nn.Conv1d(ch, ch, ks, dilation=d1)
                self.se2_fc1 = nn.Linear(ch, se_mid)
                self.se2_fc2 = nn.Linear(se_mid, ch)
                self.head = nn.Linear(2 * ch, 1)

            def forward(self, x_raw: Any) -> Any:
                g = x_raw[:, :, 0:1]
                last_g = g[:, -1, :]
                z_abs = (g - mean_f) / std_f

                z1 = torch.zeros_like(g[:, :1, :])
                z_vel1 = torch.cat([z1, (g[:, 1:, :] - g[:, :-1, :]) / step_f], dim=1) if L > 1 else torch.zeros_like(g)
                if L > 3:
                    z_vel3 = torch.cat([torch.zeros_like(g[:, :3, :]), (g[:, 3:, :] - g[:, :-3, :]) / (3.0 * step_f)], dim=1)
                else:
                    z_vel3 = z_vel1
                if L > 2:
                    z_acc = torch.cat(
                        [torch.zeros_like(g[:, :2, :]), (g[:, 2:, :] - 2.0 * g[:, 1:-1, :] + g[:, :-2, :]) / step_f],
                        dim=1,
                    )
                else:
                    z_acc = torch.zeros_like(g)

                g_clamp = torch.clamp(g, 20.0, 600.0)
                z_kov = 0.5 * KOVATCHEV_GAMMA * (torch.pow(torch.log(g_clamp), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)

                feats = [z_abs, z_vel1, z_vel3, z_acc, z_kov]
                if has_extra:
                    feats.append(x_raw[:, :, 1:])
                x = torch.cat(feats, dim=2).transpose(1, 2)

                p0 = (ks - 1) * d0
                p1 = (ks - 1) * d1
                a1 = F.relu(self.b1_c1(F.pad(x, (p0, 0))))
                c2 = self.b1_c2(F.pad(a1, (p0, 0)))
                h1_pre = F.relu(c2 + self.b1_res(x))
                g1 = torch.sigmoid(self.se1_fc2(F.relu(self.se1_fc1(h1_pre.mean(dim=2))))).unsqueeze(2)
                h1 = h1_pre * g1

                da1 = F.relu(self.b2_c1(F.pad(h1, (p1, 0))))
                d2 = self.b2_c2(F.pad(da1, (p1, 0)))
                h2_pre = F.relu(d2 + h1)
                g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(h2_pre.mean(dim=2))))).unsqueeze(2)
                h2 = h2_pre * g2

                cat_last = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                delta = self.head(cat_last) * d_scale
                return torch.clamp(last_g + delta, 20.0, 600.0)

        mod = _ExportableATCN()
        self._load_weights_into_net(mod, w, torch.device("cpu"))
        mod.eval()
        return mod

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("CausalAttentionTCNPredictor is not fitted.")
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "dilations": list(self.dilations),
            "kovatchev_loss_weight": self.kovatchev_loss_weight,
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
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "CausalAttentionTCNPredictor":
        dil = payload.get("dilations", [1, 3])
        inst = cls(
            channels=int(payload["channels"]),
            kernel_size=int(payload["kernel_size"]),
            dilations=(int(dil[0]), int(dil[1])),
            kovatchev_loss_weight=float(payload.get("kovatchev_loss_weight", 0.0)),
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
        inst._restore_conformal(payload)
        return inst
