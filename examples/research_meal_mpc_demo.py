"""Run the experimental controller against a virtual patient; no pump connection."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from iints.core.algorithms.research_meal_mpc import ResearchMealMPC
from iints.core.control import MealLinearModel, linearise
from iints.core.patient.hovorka_model import HovorkaPatientModel
from iints.core.simulator import Simulator, StressEvent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=int, default=360)
    parser.add_argument('--output', type=Path, default=Path('results/meal_mpc_demo'))
    args = parser.parse_args()
    if args.minutes < 1:
        parser.error('--minutes must be positive')
    patient = HovorkaPatientModel.from_clinical_targets(insulin_sensitivity=50,
                                                       target_glucose_mgdl=120)
    controller = ResearchMealMPC(MealLinearModel.from_plant(linearise(patient)))
    simulator = Simulator(patient_model=patient, algorithm=controller, seed=42)
    simulator.add_stress_event(StressEvent(start_time=120, event_type='missed_meal', value=30))
    frame, report = simulator.run_batch(args.minutes)
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / 'trace.csv', index=False)
    print({'research_only': True, 'rows': len(frame),
           'terminated_early': report.get('terminated_early', False),
           'trace': str((args.output / 'trace.csv').resolve())})
