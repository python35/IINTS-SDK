"""Baseline and neural forecasting models for `iints.forecasting`."""

from iints.forecasting.models.base import WindowForecaster
from iints.forecasting.models.gru import TORCH_AVAILABLE, GRUGlucosePredictor
from iints.forecasting.models.mini_tcn import (
    MINI_QUANTILE_LEVELS,
    MiniGlucoseTCNPredictor,
)
from iints.forecasting.models.persistence import PersistencePredictor
from iints.forecasting.models.physics_gate_tcn import (
    CausalPhysicsInnovationGate,
    DualHeadSharedMiniTCN,
    LagSafeStreamingPersonalizer,
    PhysicsGatedSpecialistPair,
)
from iints.forecasting.models.physio_tcn import CausalAttentionTCNPredictor
from iints.forecasting.models.quantile_tcn import (
    CANONICAL_QUANTILE_LEVELS,
    QuantileCQRTCNPredictor,
    kovatchev_inverse_glucose,
)
from iints.forecasting.models.ridge import RidgeCGMPredictor
from iints.forecasting.models.tcn import TCNGlucosePredictor
from iints.forecasting.models.tdd_adaptive_v2 import (
    CausalTDDAdaptiveExogenousScaler,
    FaultSafeOnlineStreamingV2,
    HypoPreservingPhysicsGatedV2,
)
from iints.forecasting.models.bundled_mcu_v2_weights import (
    FROZEN_CHECKPOINT_SHA256,
    FROZEN_CQR_OFFSETS,
    FROZEN_OHIO_EXO_MEAN,
    FROZEN_OHIO_EXO_STD,
    load_bundled_mini_tcn,
    load_bundled_v2_physics_gated_forecaster,
)

__all__ = [
    "TORCH_AVAILABLE",
    "CANONICAL_QUANTILE_LEVELS",
    "MINI_QUANTILE_LEVELS",
    "kovatchev_inverse_glucose",
    "WindowForecaster",
    "PersistencePredictor",
    "RidgeCGMPredictor",
    "GRUGlucosePredictor",
    "TCNGlucosePredictor",
    "CausalAttentionTCNPredictor",
    "QuantileCQRTCNPredictor",
    "MiniGlucoseTCNPredictor",
    "CausalPhysicsInnovationGate",
    "DualHeadSharedMiniTCN",
    "PhysicsGatedSpecialistPair",
    "LagSafeStreamingPersonalizer",
    "CausalTDDAdaptiveExogenousScaler",
    "HypoPreservingPhysicsGatedV2",
    "FaultSafeOnlineStreamingV2",
    "FROZEN_OHIO_EXO_MEAN",
    "FROZEN_OHIO_EXO_STD",
    "FROZEN_CQR_OFFSETS",
    "FROZEN_CHECKPOINT_SHA256",
    "load_bundled_mini_tcn",
    "load_bundled_v2_physics_gated_forecaster",
]
