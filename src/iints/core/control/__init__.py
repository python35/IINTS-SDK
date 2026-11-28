"""Derived control: linear models and controllers with provable properties.

Research and education only; not a medical device.
"""
from iints.core.control.linear_plant import LinearPlant, linearise
from iints.core.control.mpc_qp import (
    BoxQP,
    PredictionMatrices,
    QPSolution,
    build_qp,
    kkt_residual,
    prediction_matrices,
    solve_box_qp,
)
from iints.core.control.synthesis import (
    LQRDesign,
    ReducedModel,
    closed_loop_response,
    design_estimator,
    design_lqr,
    reduce_to_slowest_poles,
    solve_dare,
    steady_state_target,
)
from iints.core.control.transfer_function import TransferFunction, transfer_function
from iints.core.control.meal_observer import MealLinearModel, MealObserver

__all__ = [
    # part 1: the linearised plant
    "LinearPlant",
    "linearise",
    # part 2: the closed-form transfer function
    "TransferFunction",
    "transfer_function",
    # part 3: model reduction and optimal feedback
    "ReducedModel",
    "LQRDesign",
    "reduce_to_slowest_poles",
    "solve_dare",
    "design_lqr",
    "design_estimator",
    "steady_state_target",
    "closed_loop_response",
    # part 4: the constrained quadratic programme
    "PredictionMatrices",
    "BoxQP",
    "QPSolution",
    "prediction_matrices",
    "build_qp",
    "solve_box_qp",
    "kkt_residual",
    "MealLinearModel",
    "MealObserver",
]
