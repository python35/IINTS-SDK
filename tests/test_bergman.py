"""Tests for the Bergman Minimal Model patient simulation."""
import pytest
import numpy as np

from iints.core.patient.bergman_model import BergmanPatientModel, BergmanParameters


class TestBergmanPatientModel:
    def test_init_default(self):
        model = BergmanPatientModel()
        assert model.current_glucose == 120.0
        assert model.insulin_on_board == 0.0
        assert model.carbs_on_board == 0.0
        assert model.params.gamma == 0.0

    def test_default_t1d_mode_disables_endogenous_secretion(self):
        model = BergmanPatientModel(initial_glucose=220.0)
        d_state = model._ode(0.0, model._state.copy(), 0.0, 0.0, 0.0)
        assert d_state[2] == pytest.approx(0.0), "Default T1D Bergman mode should not add endogenous insulin secretion"

    def test_reset(self):
        model = BergmanPatientModel(initial_glucose=130.0)
        # Perturb state
        model.update(5.0, 1.0, 30.0)
        assert model.current_glucose != 130.0
        model.reset()
        assert model.current_glucose == 130.0
        assert model.insulin_on_board == 0.0

    def test_glucose_decreases_with_insulin(self):
        model = BergmanPatientModel(initial_glucose=200.0)
        # Give 2U bolus
        model.update(5.0, 2.0, 0.0)
        # Run several more steps
        for _ in range(20):
            model.update(5.0, 0.0, 0.0)
        assert model.current_glucose < 200.0, "Insulin should lower glucose"

    def test_glucose_rises_with_carbs(self):
        model = BergmanPatientModel(initial_glucose=100.0)
        model.update(5.0, 0.0, 50.0)  # 50g carbs
        for _ in range(10):
            model.update(5.0, 0.0, 0.0)
        assert model.current_glucose > 100.0, "Carbs should raise glucose"

    def test_meal_absorption_has_physiological_lag(self):
        model = BergmanPatientModel(initial_glucose=100.0)

        first_step = model.update(5.0, 0.0, 50.0)

        assert first_step < 115.0, "A meal should not create an immediate CGM-sized spike"
        assert model.get_patient_state()["stomach_glucose_mg"] > 0.0

    def test_glucose_floor(self):
        model = BergmanPatientModel(initial_glucose=50.0)
        # Massive insulin bolus
        model.update(5.0, 20.0, 0.0)
        for _ in range(100):
            model.update(5.0, 0.0, 0.0)
        assert model.current_glucose >= 20.0, "Glucose must not drop below 20 mg/dL"

    def test_iob_tracks_insulin(self):
        model = BergmanPatientModel()
        model.update(5.0, 3.0, 0.0)
        assert model.insulin_on_board > 0.0

    def test_iob_decays(self):
        model = BergmanPatientModel()
        model.update(5.0, 3.0, 0.0)
        iob_after_bolus = model.insulin_on_board
        # Run without insulin for DIA
        for _ in range(60):
            model.update(5.0, 0.0, 0.0)
        assert model.insulin_on_board < iob_after_bolus

    def test_cob_tracks_carbs(self):
        model = BergmanPatientModel()
        model.update(5.0, 0.0, 40.0)
        assert model.carbs_on_board > 0.0

    def test_exercise_lowers_glucose(self):
        model_ex = BergmanPatientModel(initial_glucose=150.0)
        model_no = BergmanPatientModel(initial_glucose=150.0)
        model_ex.start_exercise(0.7)
        for _ in range(20):
            model_ex.update(5.0, 0.0, 0.0)
            model_no.update(5.0, 0.0, 0.0)
        model_ex.stop_exercise()
        assert model_ex.current_glucose < model_no.current_glucose

    def test_meal_mismatch(self):
        model_a = BergmanPatientModel(initial_glucose=100.0, meal_mismatch_epsilon=0.7)
        model_b = BergmanPatientModel(initial_glucose=100.0, meal_mismatch_epsilon=1.3)
        model_a.update(5.0, 0.0, 50.0)
        model_b.update(5.0, 0.0, 50.0)
        for _ in range(20):
            model_a.update(5.0, 0.0, 0.0)
            model_b.update(5.0, 0.0, 0.0)
        # Higher epsilon -> more carbs -> higher glucose
        assert model_b.current_glucose > model_a.current_glucose

    def test_meal_bioavailability_limits_absorbed_carbs(self):
        model_low = BergmanPatientModel(
            initial_glucose=100.0,
            bergman_params=BergmanParameters(f_bio=0.6),
        )
        model_high = BergmanPatientModel(
            initial_glucose=100.0,
            bergman_params=BergmanParameters(f_bio=1.0),
        )
        model_low.update(5.0, 0.0, 60.0)
        model_high.update(5.0, 0.0, 60.0)
        for _ in range(20):
            model_low.update(5.0, 0.0, 0.0)
            model_high.update(5.0, 0.0, 0.0)

        assert model_high.current_glucose > model_low.current_glucose

    def test_interface_compatibility(self):
        """Bergman should expose the same methods as CustomPatientModel."""
        model = BergmanPatientModel()
        # All interface methods must exist and return correct types
        assert isinstance(model.get_current_glucose(), float)
        assert isinstance(model.get_patient_state(), dict)
        assert isinstance(model.get_ratio_state(), dict)
        model.set_ratio_state(isf=60.0, icr=12.0)
        assert model.insulin_sensitivity == 60.0
        assert model.carb_factor == 12.0
        state = model.get_state()
        assert "ode_state" in state
        model.set_state(state)
        model.trigger_event("test", 1)  # should not raise

    def test_loads_legacy_four_state_snapshot(self):
        model = BergmanPatientModel(initial_glucose=110.0)

        model.set_state(
            {
                "ode_state": [142.0, 0.01, 8.0, 250.0],
                "current_glucose": 142.0,
            }
        )

        assert len(model.get_state()["ode_state"]) == 14
        assert model.update(5.0, 0.0, 0.0) >= 20.0

    def test_custom_bergman_params(self):
        params = BergmanParameters(p1=0.03, Gb=110.0)
        model = BergmanPatientModel(initial_glucose=110.0, bergman_params=params)
        assert model.params.p1 == 0.03
        assert model.params.Gb == 110.0

    def test_patient_state_extra_fields(self):
        model = BergmanPatientModel()
        model.update(5.0, delivered_insulin=0.15, carb_intake=0.0)
        state = model.get_patient_state()
        assert "plasma_insulin_mU_L" in state
        assert "remote_insulin_action" in state
        assert "gut_glucose_mg" in state
        assert state["delivered_insulin"] == pytest.approx(0.15)
        assert "active_insulin" in state
        assert "insulin_effect" in state

    def test_stem_cell_engraftment_adds_glucose_responsive_secretion(self):
        no_graft = BergmanPatientModel(initial_glucose=120.0)
        graft = BergmanPatientModel(
            initial_glucose=120.0,
            stem_cell_engraftment_percent=100.0,
            stem_cell_subq_fraction=0.0,
        )

        no_graft.update(5.0, 0.0, 60.0)
        graft.update(5.0, 0.0, 60.0)
        for step in range(47):
            no_graft.update(5.0, 0.0, 0.0, current_time=float((step + 1) * 5))
            graft.update(5.0, 0.0, 0.0, current_time=float((step + 1) * 5))

        no_graft_state = no_graft.get_patient_state()
        graft_state = graft.get_patient_state()
        assert graft.current_glucose < no_graft.current_glucose
        assert graft_state["plasma_insulin_mU_L"] > no_graft_state["plasma_insulin_mU_L"]
        assert graft_state["stem_cell_graft_mass_fraction"] == pytest.approx(1.0)

    def test_subcutaneous_stem_cell_graft_delays_insulin_appearance(self):
        portal_graft = BergmanPatientModel(
            initial_glucose=120.0,
            stem_cell_engraftment_percent=100.0,
            stem_cell_subq_fraction=0.0,
        )
        subq_graft = BergmanPatientModel(
            initial_glucose=120.0,
            stem_cell_engraftment_percent=100.0,
            stem_cell_subq_fraction=1.0,
        )

        portal_graft.update(5.0, 0.0, 60.0)
        subq_graft.update(5.0, 0.0, 60.0)
        portal_insulin_60m = None
        subq_insulin_60m = None
        for step in range(47):
            portal_graft.update(5.0, 0.0, 0.0, current_time=float((step + 1) * 5))
            subq_graft.update(5.0, 0.0, 0.0, current_time=float((step + 1) * 5))
            if (step + 1) * 5 == 60:
                portal_insulin_60m = portal_graft.get_patient_state()["plasma_insulin_mU_L"]
                subq_insulin_60m = subq_graft.get_patient_state()["plasma_insulin_mU_L"]

        portal_state = portal_graft.get_patient_state()
        subq_state = subq_graft.get_patient_state()
        assert subq_insulin_60m is not None and portal_insulin_60m is not None
        assert subq_insulin_60m < portal_insulin_60m
        assert subq_graft.current_glucose > portal_graft.current_glucose
        assert subq_state["subcut_insulin_1_mU"] > 0.0
        assert subq_state["subcut_insulin_2_mU"] > 0.0

    def test_stem_cell_graft_mass_decays_with_rejection_rate(self):
        model = BergmanPatientModel(
            initial_glucose=120.0,
            stem_cell_engraftment_percent=80.0,
            immune_rejection_rate=0.001,
        )

        initial_mass = model.get_patient_state()["stem_cell_graft_mass_fraction"]
        for _ in range(12):
            model.update(5.0, 0.0, 0.0)

        assert initial_mass == pytest.approx(0.8)
        assert model.get_patient_state()["stem_cell_graft_mass_fraction"] < initial_mass

    def test_simulation_12h_stable(self):
        """A 12h simulation without events should not crash or diverge."""
        model = BergmanPatientModel(initial_glucose=120.0)
        for step in range(144):  # 12h at 5-min steps
            g = model.update(5.0, 0.0, 0.0, current_time=float(step * 5))
            assert 20.0 <= g <= 400.0, f"Glucose out of range at step {step}: {g}"
