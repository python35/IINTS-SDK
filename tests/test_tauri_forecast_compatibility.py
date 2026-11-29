"""The desktop sandbox supports point-only SDK prediction records."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest

from iints.forecasting import ForecastingModelRegistry, PersistencePredictor
from iints_desktop.tauri_bridge import _forecasting_predict_window


@pytest.mark.parametrize("has_intervals", [False, True])
def test_registered_point_model_is_used_without_optional_intervals(tmp_path, monkeypatch, capsys, has_intervals):
    model = PersistencePredictor(model_id="registered-compatibility-model")
    model.fit(np.full((2, 12), 140.0), np.full(2, 140.0))
    registry = ForecastingModelRegistry(tmp_path / "model_registry")
    registry.register(
        model,
        dataset_id="iints_virtual",
        is_synthetic=True,
        benchmark_tier="synthetic_software_validation",
        dataset_sha256="fixture",
        input_length=12,
        elapsed_input_span_minutes=55.0,
        horizon_minutes=30,
        training_config={},
        split_counts={},
        validation_metrics={},
    )
    original = PersistencePredictor.predict_records

    def point_records(self, *args, **kwargs):
        records = original(self, *args, **kwargs)
        result = []
        for record in records:
            values = record.model_dump(exclude={"lower_90_mgdl", "upper_90_mgdl"})
            if has_intervals:
                values.update(lower_90_mgdl=130.0, upper_90_mgdl=150.0)
            result.append(SimpleNamespace(**values))
        return result

    monkeypatch.setattr(PersistencePredictor, "predict_records", point_records)
    _forecasting_predict_window(argparse.Namespace(
        study_dir=str(tmp_path), values=",".join(["140"] * 12),
        perturbation="clean", severity=0.0, horizon_minutes=30,
    ))
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["used_registry"] is True
    assert len(data["predictions"]) == 1
    prediction = data["predictions"][0]
    assert prediction["model_id"] == model.model_id
    assert prediction["clean_predicted_mgdl"] == 140.0
    assert prediction["lower_90_mgdl"] == (130.0 if has_intervals else None)
    assert prediction["upper_90_mgdl"] == (150.0 if has_intervals else None)
