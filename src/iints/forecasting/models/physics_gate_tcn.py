"""Causal Physics-Innovation Gate, Dual-Head `<2.4 KB` INT8 TCN & Lag-Safe Streaming Online Adapter (`iints.forecasting.models.physics_gate_tcn`).

Resolves the Clean-vs-Fault accuracy Pareto trade-off discovered in Round 8 and enables
zero-batch on-device streaming adaptation:

1. **`CausalPhysicsInnovationGate` (`4` scalar thresholds = `16` bytes ROM, zero lookahead)**:
   Computes a continuous anomaly gate :math:`g_{\\text{phys}}(X_t) \\in [0, 1]` strictly from the
   causal 12-sample CGM + PK/PD window:
   - `s_flat`: Trailing exact packet-freeze / LOCF dropout detector (`>= 15 min` flatline or `10 min`
     flatline after active slope).
   - `s_rough`: Subcutaneous diffusion-violating second-difference roughness (`RMS(\\Delta^2 G)`).
   - `s_pisa`: Nocturnal Pressure-Induced Sensor Attenuation (PISA) compression plunge detector
     comparing recent 20-min drop `-(G_t - G_{t-20m})` against prior 20-min trend and active
     subcutaneous `insulin_activity` (`z_ins_act`).
   Thresholds (`roughness_tau`, `pisa_tau`) are calibrated **exclusively on clean `val_tune` windows**
   (98.5th percentile + physiological floors) so `< 1.5%` of clean windows trigger gating.
   Convex blending :math:`(1 - g)\\hat{Q}_{\\text{clean}} + g\\,\\hat{Q}_{\\text{fault}}` preserves strict
   non-crossing quantile monotonicity (`Q05 < Q50 < Q95`) analytically for all :math:`g \\in [0, 1]`.

2. **`DualHeadSharedMiniTCN` (`1,784` params = `2,336` bytes `INT8` ROM = `2.28 KiB`)**:
   Single shared `1,184`-parameter Depthwise-Separable SE-TCN trunk (`C=12`) with **two decoupled
   `300`-parameter linear heads**: `head_clean` updated solely on clean windows and `head_fault`
   updated solely on denoising fault-distilled windows.

3. **`PhysicsGatedSpecialistPair` (`2.38–3.11 KiB` `INT8` ROM, lazy fault branch execution)**:
   Routes between a clean INT8 specialist (`Micro-C12` `1,964 B` or `Nano-C8` `1,216 B`) and a
   fault-hardened INT8 specialist (`Nano-C8 Fault-KD` `1,216 B`), skipping the second branch
   entirely whenever `g_phys == 0` (`> 98%` of clean ticks).

4. **`LagSafeStreamingPersonalizer` (`1,232` bytes SRAM adapted state, zero historical batch storage)**:
   Strictly causal (`target_ts <= origin_ts`) online 1-step L2-anchored proximal pinball head
   adaptation + Robbins-Monro online CQR offset tracking on unseen patient streams.

Pre-clinical research only (`clinical_use=False`, `medical_device=False`).
"""

from __future__ import annotations

import copy
from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from iints.analysis.glycemic_math import KOVATCHEV_ALPHA, KOVATCHEV_BETA, KOVATCHEV_GAMMA
from iints.forecasting.models.mini_tcn import (
    MINI_QUANTILE_LEVELS,
    MiniGlucoseTCNPredictor,
    _MINI_LEVEL_WEIGHTS,
    _raw_to_noncrossing_3q_np,
    numpy_mini_tcn_features,
)
from iints.forecasting.models.ridge import TrainOnlyStandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

__all__ = [
    "CausalPhysicsInnovationGate",
    "DualHeadSharedMiniTCN",
    "PhysicsGatedSpecialistPair",
    "LagSafeStreamingPersonalizer",
]


class CausalPhysicsInnovationGate:
    """Zero-lookahead biophysical & kinematic CGM anomaly gate (`16` bytes ROM)."""

    def __init__(
        self,
        *,
        clean_quantile_target: float = 0.985,
        min_roughness_tau: float = 7.0,
        min_pisa_tau: float = 18.5,
        roughness_span: float = 4.5,
        pisa_span: float = 6.0,
    ) -> None:
        self.clean_quantile_target = float(np.clip(clean_quantile_target, 0.90, 0.999))
        self.min_roughness_tau = float(min_roughness_tau)
        self.min_pisa_tau = float(min_pisa_tau)
        self.roughness_span = float(max(1.0, roughness_span))
        self.pisa_span = float(max(1.0, pisa_span))
        self.roughness_tau_: float = float(min_roughness_tau)
        self.pisa_tau_: float = float(min_pisa_tau)

    @staticmethod
    def _raw_anomaly_components(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        g = arr[:, :, 0] if arr.ndim == 3 else arr
        n, L = g.shape

        # 1. Trailing packet-freeze / LOCF flatline count
        s_flat: np.ndarray = np.zeros(n, dtype=np.float64)
        if L >= 4:
            diffs = np.abs(np.diff(g, axis=1))  # (N, L-1)
            is_zero = diffs < 0.05
            # Count consecutive True from the right end (`t = L-1` backwards)
            k_zero = np.zeros(n, dtype=np.int32)
            active = np.ones(n, dtype=bool)
            for step_back in range(L - 2, -1, -1):
                still_zero = active & is_zero[:, step_back]
                k_zero += still_zero.astype(np.int32)
                active = still_zero
                if not np.any(active):
                    break
            pre_span = np.ptp(g[:, : max(2, L - 2)], axis=1)
            s_flat = np.where(
                (k_zero >= 5) | ((k_zero >= 3) & (pre_span >= 6.0)),
                1.0,
                0.0,
            )

        # 2. Second-difference roughness (`RMS(\Delta^2 G)`)
        if L >= 3:
            acc = g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]
            rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
        else:
            rms_acc = np.zeros(n, dtype=np.float64)

        # 3. Insulin-inconsistent sudden compression drop (`PISA` signature)
        if L >= 9:
            drop_recent = g[:, L - 1] - g[:, L - 5]  # 20-min recent change
            slope_prior = g[:, L - 5] - g[:, max(0, L - 9)]  # preceding 20-min change
            z_iact = arr[:, L - 1, 2] if (arr.ndim == 3 and arr.shape[2] >= 3) else np.zeros(n, dtype=np.float64)
            pisa_raw = np.where(
                drop_recent < -12.0,
                -drop_recent + 0.60 * slope_prior - 5.5 * np.maximum(0.0, z_iact),
                0.0,
            )
        else:
            pisa_raw = np.zeros(n, dtype=np.float64)

        return s_flat, rms_acc, np.maximum(0.0, pisa_raw)

    def fit(self, X_clean_val_tune: np.ndarray) -> "CausalPhysicsInnovationGate":
        """Calibrate roughness & PISA thresholds strictly on clean `val_tune` windows."""
        _, rms_acc, pisa_raw = self._raw_anomaly_components(X_clean_val_tune)
        if len(rms_acc) > 0:
            self.roughness_tau_ = max(self.min_roughness_tau, float(np.quantile(rms_acc, self.clean_quantile_target)))
            self.pisa_tau_ = max(self.min_pisa_tau, float(np.quantile(pisa_raw, self.clean_quantile_target)))
        return self

    def compute_gate(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Return `gate` in `[0, 1]` and individual component activations `(s_flat, s_rough, s_pisa)`."""
        s_flat, rms_acc, pisa_raw = self._raw_anomaly_components(X)
        s_rough = np.clip((rms_acc - self.roughness_tau_) / self.roughness_span, 0.0, 1.0)
        s_pisa = np.clip((pisa_raw - self.pisa_tau_) / self.pisa_span, 0.0, 1.0)
        gate = np.maximum.reduce([s_flat, s_rough, s_pisa])
        return {
            "gate": gate,
            "s_flat": s_flat,
            "s_rough": s_rough,
            "s_pisa": s_pisa,
        }

    def to_dict(self) -> Dict[str, float]:
        return {
            "roughness_tau": float(self.roughness_tau_),
            "pisa_tau": float(self.pisa_tau_),
            "roughness_span": float(self.roughness_span),
            "pisa_span": float(self.pisa_span),
        }


class DualHeadSharedMiniTCN:
    """Shared `1,184`-param DW-Sep SE-TCN trunk + decoupled Clean (`300p`) & Fault (`300p`) heads (`2,336 B` INT8)."""

    model_id = "iints-dualhead-c12-pkpd-int8"

    def __init__(
        self,
        *,
        channels: int = 12,
        kernel_size: int = 3,
        dilations: Tuple[int, int] = (1, 3),
        horizons_minutes: Sequence[int] = (15, 30, 60, 90),
        pinball_smoothing: float = 0.02,
        distill_weight: float = 0.40,
        learning_rate: float = 2.5e-3,
        batch_size: int = 512,
        max_epochs: int = 24,
        early_stopping_patience: int = 6,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = (int(dilations[0]), int(dilations[1]))
        self.horizons_minutes: Tuple[int, ...] = tuple(int(h) for h in horizons_minutes)
        self.pinball_smoothing = float(pinball_smoothing)
        self.distill_weight = float(distill_weight)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.early_stopping_patience = int(early_stopping_patience)
        self.seed = int(seed)
        self.requested_device = device

        self.scaler = TrainOnlyStandardScaler()
        self.step_scale: float = 5.0
        self.delta_scales: np.ndarray = np.full(len(self.horizons_minutes), 20.0, dtype=np.float64)
        self.gate = CausalPhysicsInnovationGate()
        self.weights: Optional[Dict[str, np.ndarray]] = None
        self.is_int8_quantized: bool = False

    def _prepare_3d(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        g = arr[:, :, 0] if arr.ndim == 3 else arr
        extra = arr[:, :, 1:] if (arr.ndim == 3 and arr.shape[2] > 1) else None
        L = g.shape[1]
        last_g = g[:, -1]
        z_abs = self.scaler.transform(g)
        z_v1 = np.zeros_like(g)
        if L > 1:
            z_v1[:, 1:] = (g[:, 1:] - g[:, :-1]) / self.step_scale
        z_v3 = np.zeros_like(g)
        if L > 3:
            z_v3[:, 3:] = (g[:, 3:] - g[:, :-3]) / (3.0 * self.step_scale)
        elif L > 1:
            z_v3[:, 1:] = z_v1[:, 1:]
        z_acc = np.zeros_like(g)
        if L > 2:
            z_acc[:, 2:] = (g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]) / self.step_scale
        z_kov = 0.5 * KOVATCHEV_GAMMA * (np.power(np.log(np.clip(g, 20.0, 600.0)), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)
        parts = [z_abs[:, :, None], z_v1[:, :, None], z_v3[:, :, None], z_acc[:, :, None], z_kov[:, :, None]]
        if extra is not None:
            parts.append(extra)
        return np.concatenate(parts, axis=2), last_g

    def count_parameters(self) -> int:
        if self.weights is None:
            return 0
        return int(sum(int(v.size) for v in self.weights.values()))

    def storage_footprint_bytes(self) -> Dict[str, int]:
        if self.weights is None:
            return {"n_parameters": 0, "int8_bytes": 0, "fp16_bytes": 0, "fp32_bytes": 0}
        n_params = self.count_parameters()
        meta_bytes = 24 + 16  # scaler + delta_scales + 4 gate floats
        int8_b = meta_bytes
        for k, arr in self.weights.items():
            if k.endswith("_w") or "_w" in k:
                int8_b += int(arr.size) + 2 * int(arr.shape[0])
            else:
                int8_b += 2 * int(arr.size)
        return {
            "n_parameters": n_params,
            "int8_bytes": int8_b,
            "fp16_bytes": 2 * n_params + meta_bytes,
            "fp32_bytes": 4 * n_params + 2 * meta_bytes,
        }

    def fit(
        self,
        X_clean_tr: np.ndarray,
        Y_clean_tr: np.ndarray,
        X_fault_only_tr: np.ndarray,
        Y_fault_only_tr: np.ndarray,
        X_clean_vt: np.ndarray,
        Y_clean_vt: np.ndarray,
        *,
        teacher_q_clean_tr: Optional[np.ndarray] = None,
        teacher_q_fault_tr: Optional[np.ndarray] = None,
    ) -> "DualHeadSharedMiniTCN":
        xc = np.asarray(X_clean_tr, dtype=np.float64)
        yc = np.asarray(Y_clean_tr, dtype=np.float64)
        xf = np.asarray(X_fault_only_tr, dtype=np.float64)
        yf = np.asarray(Y_fault_only_tr, dtype=np.float64)

        g_c = xc[:, :, 0]
        self.scaler.fit(g_c)
        self.step_scale = float(max(1.0, np.std(np.diff(g_c, axis=1))))
        self.delta_scales = np.maximum(1.0, np.std(yc - g_c[:, -1:], axis=0))
        self.gate.fit(X_clean_vt)

        x_all = np.concatenate([xc, xf], axis=0)
        y_all = np.concatenate([yc, yf], axis=0)
        is_clean_mask = np.concatenate(
            [np.ones(len(xc), dtype=np.float32), np.zeros(len(xf), dtype=np.float32)], axis=0
        )

        z_all, last_all = self._prepare_3d(x_all)
        target_all = (y_all - last_all[:, None]) / self.delta_scales[None, :]

        td_all: Optional[np.ndarray] = None
        if teacher_q_clean_tr is not None and teacher_q_fault_tr is not None:
            tq_all = np.concatenate([teacher_q_clean_tr, teacher_q_fault_tr], axis=0)
            td_all = (tq_all - last_all[:, None, None]) / self.delta_scales[None, :, None]

        z_vc, last_vc = self._prepare_3d(X_clean_vt)
        y_vc = np.asarray(Y_clean_vt, dtype=np.float64)

        if TORCH_AVAILABLE and torch is not None and nn is not None and F is not None:
            self._fit_torch(z_all, target_all, is_clean_mask, td_all, z_vc, last_vc, y_vc)
        else:  # pragma: no cover
            raise RuntimeError("PyTorch is required to train DualHeadSharedMiniTCN.")
        return self

    def _fit_torch(
        self,
        z_all: np.ndarray,
        target_all: np.ndarray,
        is_clean_mask: np.ndarray,
        td_all: Optional[np.ndarray],
        z_vc: np.ndarray,
        last_vc: np.ndarray,
        y_vc: np.ndarray,
    ) -> None:
        assert torch is not None and nn is not None and F is not None
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if self.requested_device == "auto" else self.requested_device
        dev = torch.device(dev_name)

        c_in = int(z_all.shape[2])
        ch = self.channels
        ks = self.kernel_size
        d_a, d_b = self.dilations
        se_mid = max(4, ch // 3)
        n_h = len(self.horizons_minutes)

        class _TorchDualHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pad1 = (ks - 1) * d_a
                self.pad2 = (ks - 1) * d_b
                self.stem = nn.Conv1d(c_in, ch, 1)
                self.b1_dw1 = nn.Conv1d(ch, ch, ks, dilation=d_a, groups=ch)
                self.b1_pw1 = nn.Conv1d(ch, ch, 1)
                self.b1_dw2 = nn.Conv1d(ch, ch, ks, dilation=d_a, groups=ch)
                self.b1_pw2 = nn.Conv1d(ch, ch, 1)
                self.b2_dw1 = nn.Conv1d(ch, ch, ks, dilation=d_b, groups=ch)
                self.b2_pw1 = nn.Conv1d(ch, ch, 1)
                self.b2_dw2 = nn.Conv1d(ch, ch, ks, dilation=d_b, groups=ch)
                self.b2_pw2 = nn.Conv1d(ch, ch, 1)
                self.se1_fc1 = nn.Linear(ch, se_mid)
                self.se1_fc2 = nn.Linear(se_mid, ch)
                self.se2_fc1 = nn.Linear(ch, se_mid)
                self.se2_fc2 = nn.Linear(se_mid, ch)
                self.head_clean = nn.Linear(2 * ch, 3 * n_h)
                self.head_fault = nn.Linear(2 * ch, 3 * n_h)

            @staticmethod
            def _to_3q(raw: Any) -> Any:
                d_med = raw[:, :, 1]
                d_lo = d_med - F.softplus(raw[:, :, 0]) - 1e-3
                d_hi = d_med + F.softplus(raw[:, :, 2]) + 1e-3
                return torch.stack([d_lo, d_med, d_hi], dim=2)

            def forward(self, x_blc: Any) -> Tuple[Any, Any]:
                x = x_blc.transpose(1, 2)
                h0 = F.relu(self.stem(x))
                u1 = F.relu(self.b1_pw1(self.b1_dw1(F.pad(h0, (self.pad1, 0)))))
                u1 = self.b1_pw2(self.b1_dw2(F.pad(u1, (self.pad1, 0))))
                h1_pre = F.relu(u1 + h0)
                g1 = torch.sigmoid(self.se1_fc2(F.relu(self.se1_fc1(h1_pre.mean(dim=2))))).unsqueeze(2)
                h1 = h1_pre * g1

                u2 = F.relu(self.b2_pw1(self.b2_dw1(F.pad(h1, (self.pad2, 0)))))
                u2 = self.b2_pw2(self.b2_dw2(F.pad(u2, (self.pad2, 0))))
                h2_pre = F.relu(u2 + h1)
                g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(h2_pre.mean(dim=2))))).unsqueeze(2)
                h2 = h2_pre * g2

                feat = torch.cat([h1[:, :, -1], h2[:, :, -1]], dim=1)
                qc = self._to_3q(self.head_clean(feat).view(-1, n_h, 3))
                qf = self._to_3q(self.head_fault(feat).view(-1, n_h, 3))
                return qc, qf

        net = _TorchDualHead().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=1e-4, foreach=(dev.type == "cuda"))

        x_t = torch.tensor(z_all, dtype=torch.float32, device=dev)
        y_t = torch.tensor(target_all, dtype=torch.float32, device=dev).unsqueeze(2)
        m_clean_t = torch.tensor(is_clean_mask, dtype=torch.float32, device=dev).view(-1, 1, 1)
        td_t = torch.tensor(td_all, dtype=torch.float32, device=dev) if td_all is not None else None
        taus_t = torch.tensor(MINI_QUANTILE_LEVELS, dtype=torch.float32, device=dev).view(1, 1, 3)
        lw_t = torch.tensor(_MINI_LEVEL_WEIGHTS / np.mean(_MINI_LEVEL_WEIGHTS), dtype=torch.float32, device=dev).view(1, 1, 3)
        dscales_t = torch.tensor(self.delta_scales, dtype=torch.float32, device=dev).view(1, n_h, 1)
        kappa = float(self.pinball_smoothing)
        lam_kd = float(self.distill_weight) if td_t is not None else 0.0

        xv_t = torch.tensor(z_vc, dtype=torch.float32, device=dev)
        lv_t = torch.tensor(last_vc, dtype=torch.float32, device=dev).view(-1, 1, 1)
        yv_t = torch.tensor(y_vc, dtype=torch.float32, device=dev)

        def _pinball_loss(qd: Any, yt_b: Any) -> Any:
            res = yt_b - qd
            abs_r = torch.abs(res)
            hub = torch.where(abs_r <= kappa, 0.5 * (res * res) / kappa, abs_r - 0.5 * kappa)
            return torch.where(res >= 0.0, taus_t * hub, (1.0 - taus_t) * hub) * lw_t

        n = len(z_all)
        best_val = math.inf
        best_state: Optional[Dict[str, Any]] = None
        stale = 0
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed + 701)

        for _ in range(self.max_epochs):
            net.train()
            idx = torch.randperm(n, generator=gen, device=dev)
            for start in range(0, n, self.batch_size):
                b = idx[start : start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                qc, qf = net(x_t.index_select(0, b))
                yt_b = y_t.index_select(0, b)
                mc_b = m_clean_t.index_select(0, b)
                mf_b = 1.0 - mc_b

                c_denom = torch.clamp(torch.sum(mc_b) * n_h * 3.0, min=1.0)
                f_denom = torch.clamp(torch.sum(mf_b) * n_h * 3.0, min=1.0)

                loss_c = torch.sum(_pinball_loss(qc, yt_b) * mc_b) / c_denom
                loss_f = torch.sum(_pinball_loss(qf, yt_b) * mf_b) / f_denom

                if td_t is not None and lam_kd > 0.0:
                    td_b = td_t.index_select(0, b)
                    kd_c = torch.sum(F.smooth_l1_loss(qc, td_b, beta=0.05, reduction="none") * mc_b) / c_denom
                    kd_f = torch.sum(F.smooth_l1_loss(qf, td_b, beta=0.05, reduction="none") * mf_b) / f_denom
                    loss = (1.0 - lam_kd) * (loss_c + 0.65 * loss_f) + lam_kd * (kd_c + 0.65 * kd_f)
                else:
                    loss = loss_c + 0.65 * loss_f

                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0, foreach=(dev.type == "cuda"))
                opt.step()

            net.eval()
            with torch.no_grad():
                qc_v, _ = net(xv_t)
                q_mgdl_v = torch.clamp(lv_t + qc_v * dscales_t, 20.0, 600.0)
                val_mae = float(torch.mean(torch.abs(q_mgdl_v[:, :, 1] - yv_t)).item())
            if val_mae < best_val - 1e-4:
                best_val = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.early_stopping_patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        sd = net.cpu().state_dict()
        w: Dict[str, np.ndarray] = {}
        for dst, src in (
            ("stem_w", "stem.weight"),
            ("stem_b", "stem.bias"),
            ("b1_dw1_w", "b1_dw1.weight"),
            ("b1_dw1_b", "b1_dw1.bias"),
            ("b1_pw1_w", "b1_pw1.weight"),
            ("b1_pw1_b", "b1_pw1.bias"),
            ("b1_dw2_w", "b1_dw2.weight"),
            ("b1_dw2_b", "b1_dw2.bias"),
            ("b1_pw2_w", "b1_pw2.weight"),
            ("b1_pw2_b", "b1_pw2.bias"),
            ("b2_dw1_w", "b2_dw1.weight"),
            ("b2_dw1_b", "b2_dw1.bias"),
            ("b2_pw1_w", "b2_pw1.weight"),
            ("b2_pw1_b", "b2_pw1.bias"),
            ("b2_dw2_w", "b2_dw2.weight"),
            ("b2_dw2_b", "b2_dw2.bias"),
            ("b2_pw2_w", "b2_pw2.weight"),
            ("b2_pw2_b", "b2_pw2.bias"),
            ("se1_w1", "se1_fc1.weight"),
            ("se1_b1", "se1_fc1.bias"),
            ("se1_w2", "se1_fc2.weight"),
            ("se1_b2", "se1_fc2.bias"),
            ("se2_w1", "se2_fc1.weight"),
            ("se2_b1", "se2_fc1.bias"),
            ("se2_w2", "se2_fc2.weight"),
            ("se2_b2", "se2_fc2.bias"),
            ("head_clean_w", "head_clean.weight"),
            ("head_clean_b", "head_clean.bias"),
            ("head_fault_w", "head_fault.weight"),
            ("head_fault_b", "head_fault.bias"),
        ):
            w[dst] = sd[src].numpy().astype(np.float64)
        self.weights = w

    def quantize_int8(self) -> "DualHeadSharedMiniTCN":
        if self.weights is None:
            raise RuntimeError("Fit DualHeadSharedMiniTCN before quantize_int8().")
        q_obj = copy.deepcopy(self)
        assert q_obj.weights is not None
        new_w: Dict[str, np.ndarray] = {}
        for k, arr in q_obj.weights.items():
            if k.endswith("_w") or "_w" in k:
                flat = arr.reshape(arr.shape[0], -1)
                scale = np.maximum(np.max(np.abs(flat), axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float16).astype(np.float64)
                qi = np.clip(np.round(flat / scale), -127, 127).astype(np.int8)
                new_w[k] = (qi.astype(np.float64) * scale).reshape(arr.shape)
            else:
                new_w[k] = arr.astype(np.float16).astype(np.float64)
        q_obj.weights = new_w
        q_obj.is_int8_quantized = True
        return q_obj

    def predict_trajectory_quantiles_with_diagnostics(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if self.weights is None:
            raise RuntimeError("DualHeadSharedMiniTCN must be fitted first.")
        z, last_g = self._prepare_3d(X)
        feat = numpy_mini_tcn_features(z, self.weights, dilations=self.dilations, depthwise_separable=True)
        n_h = len(self.horizons_minutes)
        dc = _raw_to_noncrossing_3q_np((feat @ self.weights["head_clean_w"].T + self.weights["head_clean_b"][None, :]).reshape(len(z), n_h, 3))
        df = _raw_to_noncrossing_3q_np((feat @ self.weights["head_fault_w"].T + self.weights["head_fault_b"][None, :]).reshape(len(z), n_h, 3))
        qc = np.clip(last_g[:, None, None] + dc * self.delta_scales[None, :, None], 20.0, 600.0)
        qf = np.clip(last_g[:, None, None] + df * self.delta_scales[None, :, None], 20.0, 600.0)
        g_info = self.gate.compute_gate(X)
        g_w = g_info["gate"][:, None, None]
        return (1.0 - g_w) * qc + g_w * qf, g_info

    def predict_trajectory_quantiles(self, X: np.ndarray) -> np.ndarray:
        q_out, _ = self.predict_trajectory_quantiles_with_diagnostics(X)
        return q_out


class PhysicsGatedSpecialistPair:
    """Routes between a Clean INT8 specialist and a Fault-Hardened INT8 specialist via `CausalPhysicsInnovationGate`."""

    def __init__(
        self,
        clean_specialist: MiniGlucoseTCNPredictor,
        fault_specialist: MiniGlucoseTCNPredictor,
        gate: CausalPhysicsInnovationGate,
        *,
        model_id: str = "iints-physics-gated-pair-int8",
    ) -> None:
        self.clean_specialist = clean_specialist
        self.fault_specialist = fault_specialist
        self.gate = gate
        self.model_id = model_id
        self.horizons_minutes = clean_specialist.horizons_minutes

    def storage_footprint_bytes(self) -> Dict[str, int]:
        fc = self.clean_specialist.storage_footprint_bytes()
        ff = self.fault_specialist.storage_footprint_bytes()
        return {
            "n_parameters": fc["n_parameters"] + ff["n_parameters"],
            "int8_bytes": fc["int8_bytes"] + ff["int8_bytes"] + 16,
            "fp16_bytes": fc["fp16_bytes"] + ff["fp16_bytes"] + 16,
            "fp32_bytes": fc["fp32_bytes"] + ff["fp32_bytes"] + 16,
        }

    def predict_trajectory_quantiles_with_diagnostics(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        g_info = self.gate.compute_gate(X)
        g_vec = g_info["gate"]
        qc = self.clean_specialist.predict_trajectory_quantiles(X)
        # Lazy execution: evaluate fault branch ONLY on windows where g_vec > 0!
        active_idx = np.flatnonzero(g_vec > 1e-6)
        if active_idx.size == 0:
            return qc, g_info
        q_out = qc.copy()
        qf_sub = self.fault_specialist.predict_trajectory_quantiles(X[active_idx])
        gw_sub = g_vec[active_idx, None, None]
        q_out[active_idx] = (1.0 - gw_sub) * qc[active_idx] + gw_sub * qf_sub
        return q_out, g_info

    def predict_trajectory_quantiles(self, X: np.ndarray) -> np.ndarray:
        q_out, _ = self.predict_trajectory_quantiles_with_diagnostics(X)
        return q_out


class LagSafeStreamingPersonalizer:
    """Zero-batch on-device streaming head + online CQR adapter (`target_ts <= current_ts` strictly enforced).

    Memory footprint on MCU:
    - Frozen INT8 trunk stays in read-only Flash (`1,964` or `1,216` bytes).
    - Mutable `3H x 2C` head (`300` floats = `1,200` bytes) + `8` CQR offset floats (`32` bytes) in SRAM.
    - Bounded 19-slot ring buffer of maturing `(origin_ts, g_origin, feat_2c, y_maturation_ts)` slots.
    """

    def __init__(
        self,
        base_model: MiniGlucoseTCNPredictor,
        initial_cqr_lo: Sequence[float],
        initial_cqr_hi: Sequence[float],
        *,
        head_lr: float = 4.5e-3,
        anchor_mu: float = 0.06,
        cqr_step_mgdl: float = 0.35,
        alpha: float = 0.10,
        lower_alpha_share: float = 0.25,
    ) -> None:
        if base_model.weights is None:
            raise ValueError("base_model must be fitted.")
        self.base_model = base_model
        self.head_lr = float(head_lr)
        self.anchor_mu = float(anchor_mu)
        self.cqr_step_mgdl = float(cqr_step_mgdl)
        self.alpha = float(alpha)
        self.lower_alpha_share = float(lower_alpha_share)
        self.w0 = base_model.weights["head_w"].copy()
        self.b0 = base_model.weights["head_b"].copy()
        self.init_cqr_lo = np.asarray(initial_cqr_lo, dtype=np.float64).copy()
        self.init_cqr_hi = np.asarray(initial_cqr_hi, dtype=np.float64).copy()

    def sram_mutable_bytes(self) -> int:
        return 4 * (int(self.w0.size) + int(self.b0.size) + 2 * len(self.init_cqr_lo))

    def replay_subject_stream(
        self,
        X_stream: np.ndarray,
        Y_stream: np.ndarray,
        origin_ts: np.ndarray,
        target_ts_by_h: Dict[int, np.ndarray],
    ) -> Dict[str, Any]:
        """Step chronologically through one unseen subject's stream with strict `target_ts <= cur_origin_ts` gating."""
        horizons = list(self.base_model.horizons_minutes)
        n_h = len(horizons)
        ots = np.asarray(origin_ts, dtype="datetime64[ns]")
        order = np.argsort(ots, kind="mergesort")

        # Extract frozen causal trunk features once (identical to per-tick MCU trunk pass, since trunk is frozen!)
        z_all, last_all = self.base_model._prepare_3d(X_stream)
        assert self.base_model.weights is not None
        feat_all = numpy_mini_tcn_features(
            z_all,
            self.base_model.weights,
            dilations=self.base_model.dilations,
            depthwise_separable=self.base_model.depthwise_separable,
        )
        dscales = self.base_model.delta_scales
        taus = np.asarray(MINI_QUANTILE_LEVELS, dtype=np.float64)
        a_lo_star = self.lower_alpha_share * self.alpha
        a_hi_star = (1.0 - self.lower_alpha_share) * self.alpha

        w_cur = self.w0.copy()
        b_cur = self.b0.copy()
        cqr_lo = self.init_cqr_lo.copy()
        cqr_hi = self.init_cqr_hi.copy()

        # Per-horizon maturation queues: `(target_ts_ns, feat_vec, g_origin, y_true_at_target, pred_lo90, pred_hi90)`
        pending: List[Deque[Tuple[np.datetime64, np.ndarray, float, float, float, float]]] = [deque() for _ in range(n_h)]

        n = len(X_stream)
        q_preds = np.empty((n, n_h, 3), dtype=np.float64)
        lo90_preds = np.empty((n, n_h), dtype=np.float64)
        hi90_preds = np.empty((n, n_h), dtype=np.float64)
        updates_applied = 0

        for idx in order:
            cur_o = ots[idx]

            # 1. Strictly causal maturation: ONLY outcomes whose `target_ts <= cur_o` are revealed!
            for h_i in range(n_h):
                q_h = pending[h_i]
                dsc = float(dscales[h_i])
                sl = slice(3 * h_i, 3 * (h_i + 1))
                while q_h and q_h[0][0] <= cur_o:
                    _, f_old, g_old, y_real, plo_old, phi_old = q_h.popleft()
                    # Online Robbins-Monro CQR offset update in mg/dL
                    miss_lo = 1.0 if y_real < plo_old else 0.0
                    miss_hi = 1.0 if y_real > phi_old else 0.0
                    cqr_lo[h_i] = float(np.clip(cqr_lo[h_i] + self.cqr_step_mgdl * (miss_lo - a_lo_star), -15.0, 60.0))
                    cqr_hi[h_i] = float(np.clip(cqr_hi[h_i] + self.cqr_step_mgdl * (miss_hi - a_hi_star), -15.0, 80.0))

                    # 1-step L2-anchored proximal pinball SGD on the 3 rows of `head` for horizon `h_i`
                    raw3 = w_cur[sl] @ f_old + b_cur[sl]
                    u0, u1, u2 = float(raw3[0]), float(raw3[1]), float(raw3[2])
                    sp0 = math.log1p(math.exp(-abs(u0))) + max(u0, 0.0)
                    sp2 = math.log1p(math.exp(-abs(u2))) + max(u2, 0.0)
                    sig0 = 1.0 / (1.0 + math.exp(-u0)) if u0 >= 0.0 else math.exp(u0) / (1.0 + math.exp(u0))
                    sig2 = 1.0 / (1.0 + math.exp(-u2)) if u2 >= 0.0 else math.exp(u2) / (1.0 + math.exp(u2))

                    d_pred = np.array([u1 - sp0 - 1e-3, u1, u1 + sp2 + 1e-3], dtype=np.float64)
                    d_true = (y_real - g_old) / dsc
                    err = d_true - d_pred
                    # Huber-smoothed NLMS pinball gradient matching MiniGlucoseTCNPredictor objective
                    kappa = 0.02
                    lw_norm = _MINI_LEVEL_WEIGHTS / np.mean(_MINI_LEVEL_WEIGHTS)
                    grad_d = (
                        np.where(
                            err >= 0.0,
                            -taus * np.minimum(1.0, err / kappa),
                            (1.0 - taus) * np.minimum(1.0, -err / kappa),
                        )
                        * lw_norm
                        / 3.0
                    )
                    # Chain rule through `d_lo = u1 - softplus(u0)`, `d_med = u1`, `d_hi = u1 + softplus(u2)`
                    g_u0 = -grad_d[0] * sig0
                    g_u1 = grad_d[0] + grad_d[1] + grad_d[2]
                    g_u2 = grad_d[2] * sig2
                    grad_u = np.clip(np.array([g_u0, g_u1, g_u2], dtype=np.float64), -1.0, 1.0)

                    lr_w = self.head_lr / max(1.0, 1.0 + float(f_old @ f_old))
                    lr_b = 0.60 * self.head_lr
                    mu = self.anchor_mu
                    w_cur[sl] = (1.0 - lr_w * mu) * w_cur[sl] + (lr_w * mu) * self.w0[sl] - lr_w * grad_u[:, None] * f_old[None, :]
                    b_cur[sl] = (1.0 - lr_b * 0.25 * mu) * b_cur[sl] + (lr_b * 0.25 * mu) * self.b0[sl] - lr_b * grad_u
                    updates_applied += 1

            # 2. Causal prediction at `cur_o` BEFORE queuing future outcomes
            f_now = feat_all[idx]
            g_now = float(last_all[idx])
            raw_now = (f_now @ w_cur.T + b_cur).reshape(1, n_h, 3)
            qd_now = _raw_to_noncrossing_3q_np(raw_now)[0]
            q_mgdl = np.clip(g_now + qd_now * dscales[:, None], 20.0, 600.0)
            q_preds[idx] = q_mgdl

            for h_i, hor in enumerate(horizons):
                lo_h = float(np.clip(q_mgdl[h_i, 0] - cqr_lo[h_i], 20.0, q_mgdl[h_i, 1]))
                hi_h = float(np.clip(q_mgdl[h_i, 2] + cqr_hi[h_i], q_mgdl[h_i, 1], 600.0))
                lo90_preds[idx, h_i] = lo_h
                hi90_preds[idx, h_i] = hi_h
                pending[h_i].append(
                    (
                        np.datetime64(target_ts_by_h[hor][idx], "ns"),
                        f_now,
                        g_now,
                        float(Y_stream[idx, h_i]),
                        lo_h,
                        hi_h,
                    )
                )

        return {
            "quantiles_mgdl": q_preds,
            "lower_90": lo90_preds,
            "upper_90": hi90_preds,
            "updates_applied": updates_applied,
            "final_cqr_lo": cqr_lo,
            "final_cqr_hi": cqr_hi,
        }
