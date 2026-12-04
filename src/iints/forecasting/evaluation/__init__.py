"""Evaluation & CGM robustness benchmarks for `iints.forecasting`."""

from iints.forecasting.evaluation.episode_replay import (
    HypoEpisode,
    calibrate_alarm_threshold,
    composite_multihorizon_hypo_risk,
    evaluate_episode_alarm_stream,
    extract_hypoglycemia_episodes,
    inject_nocturnal_pisa_stream_events,
    linear_trend_hypo_risk,
)
from iints.forecasting.evaluation.metrics import (
    compare_models_by_subject,
    evaluate_hypo_event_detection,
    evaluate_predictions,
    run_phase2_baseline_benchmark,
)
from iints.forecasting.evaluation.robustness import (
    DEFAULT_ROBUSTNESS_CONDITIONS,
    EXTENDED_MCU_ROBUSTNESS_CONDITIONS,
    PerturbationSpec,
    perturb_windows,
    run_cgm_robustness_benchmark,
)
from iints.forecasting.evaluation.temporal_sweep import (
    TemporalIntervalConfig,
    count_forecaster_parameters,
    optimal_tcn_dilations,
    run_temporal_interval_study,
)

__all__ = [
    "HypoEpisode",
    "composite_multihorizon_hypo_risk",
    "linear_trend_hypo_risk",
    "extract_hypoglycemia_episodes",
    "calibrate_alarm_threshold",
    "evaluate_episode_alarm_stream",
    "inject_nocturnal_pisa_stream_events",
    "evaluate_predictions",
    "evaluate_hypo_event_detection",
    "compare_models_by_subject",
    "run_phase2_baseline_benchmark",
    "PerturbationSpec",
    "DEFAULT_ROBUSTNESS_CONDITIONS",
    "EXTENDED_MCU_ROBUSTNESS_CONDITIONS",
    "perturb_windows",
    "run_cgm_robustness_benchmark",
    "TemporalIntervalConfig",
    "optimal_tcn_dilations",
    "count_forecaster_parameters",
    "run_temporal_interval_study",
]
