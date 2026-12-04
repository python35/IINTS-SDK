"""Scaled Hovorka linearisation with a transient, two-compartment meal input.

Research model only. The latent meal-shaped disturbance is not an identifiable
measurement of eaten carbohydrates. Covariance is conditional on this model,
not an externally calibrated confidence interval.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib

import numpy as np
from scipy.linalg import expm

from .linear_plant import LinearPlant


@dataclass(frozen=True)
class MealLinearModel:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    scales: np.ndarray
    basal_u_per_h: float
    glucose_mgdl: float
    meal_tau_minutes: float
    bioavailability: float

    @classmethod
    def from_plant(cls, plant: LinearPlant, *, meal_tau_minutes: float = 40.0,
                   bioavailability: float = 0.8) -> "MealLinearModel":
        if plant.A.shape != (8, 8) or not plant.is_stable():
            raise ValueError("A stable eight-state Hovorka linearisation is required")
        if not np.isfinite(meal_tau_minutes) or meal_tau_minutes <= 0:
            raise ValueError("meal_tau_minutes must be positive and finite")
        if not np.isfinite(bioavailability) or not 0 < bioavailability <= 1:
            raise ValueError("bioavailability must be in (0, 1]")
        # Physical states: eight Hovorka deviations, then stomach/gut grams.
        scales = np.array([1000, 1000, 1000, 1000, 10, .01, .01, .1, 60, 60.])
        physical = np.zeros((10, 10))
        physical[:8, :8] = plant.A
        physical[8, 8] = physical[9, 9] = -1 / meal_tau_minutes
        physical[9, 8] = 1 / meal_tau_minutes
        physical[0, 9] = 1000 * bioavailability / meal_tau_minutes  # g/min -> mg/min
        A = physical * scales[None, :] / scales[:, None]
        B = np.zeros(10)
        B[:8] = plant.B * (1000 / 60) / scales[:8]  # input: U/hour deviation
        C = np.zeros(10)
        C[:8] = plant.C * scales[:8]
        return cls(A, B, C, scales, plant.operating_point["basal_rate_u_per_h"],
                   plant.operating_point["glucose_mgdl"], float(meal_tau_minutes),
                   float(bioavailability))

    def discretise(self, minutes: float, *, sensitivity: float = 1.0,
                   absorption: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        if not all(np.isfinite(v) and v > 0 for v in (minutes, sensitivity, absorption)):
            raise ValueError("Step and scenario multipliers must be finite and positive")
        A = self.A.copy()
        for i, j in ((0, 5), (0, 7), (1, 5), (1, 6)):
            A[i, j] *= sensitivity
        A[8:, 8:] /= absorption
        A[0, 9] /= absorption
        block = np.zeros((11, 11))
        block[:10, :10], block[:10, 10] = A, self.B
        discrete = expm(block * minutes)
        return discrete[:10, :10], discrete[:10, 10]

    def fingerprint(self) -> str:
        values = np.r_[self.A.ravel(), self.B, self.C, self.basal_u_per_h,
                       self.glucose_mgdl, self.meal_tau_minutes, self.bioavailability]
        return hashlib.sha256(values.astype('<f8').tobytes()).hexdigest()


class MealObserver:
    """Time-varying Kalman filter, updated with CGM and confirmed delivery only."""

    def __init__(self, model: MealLinearModel, *, sensor_sd: float = 8.0,
                 meal_noise_g_per_sqrt_min: float = 0.4,
                 sensor_tau_minutes: float = 0.0, noise_ar1_phi: float = 0.0):
        if not np.isfinite(sensor_sd) or sensor_sd <= 0:
            raise ValueError("sensor_sd must be finite and positive")
        if not np.isfinite(meal_noise_g_per_sqrt_min) or meal_noise_g_per_sqrt_min < 0:
            raise ValueError("meal noise must be finite and nonnegative")
        if not np.isfinite(sensor_tau_minutes) or sensor_tau_minutes < 0:
            raise ValueError("sensor_tau_minutes must be finite and nonnegative")
        if not np.isfinite(noise_ar1_phi) or not 0 <= noise_ar1_phi < 1:
            raise ValueError("noise_ar1_phi must be in [0, 1)")
        self.model = model
        self.sensor_tau_minutes = float(sensor_tau_minutes)
        self.noise_ar1_phi = float(noise_ar1_phi)
        self.sensor_variance = sensor_sd ** 2
        self.Q = np.diag([1e-4, 1e-5, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7,
                          (meal_noise_g_per_sqrt_min / 60) ** 2, 1e-8])
        self.x: np.ndarray = np.zeros(10)
        self.P = np.diag([sensor_sd ** 2 / model.C[0] ** 2] + [.01] * 7 + [1e-4] * 2)
        # Sensor states use mg/dL; the first ten states retain the plant units.
        n = 10 + int(sensor_tau_minutes > 0) + int(noise_ar1_phi > 0)
        self.continuous_A = np.zeros((n, n))
        self.continuous_A[:10, :10] = model.A
        self.continuous_B = np.r_[model.B, np.zeros(n - 10)]
        self.measurement_C = np.r_[model.C, np.zeros(n - 10)]
        self.sensor_index = 10 if sensor_tau_minutes > 0 else None
        self.noise_index = n - 1 if noise_ar1_phi > 0 else None
        initial_covariance = np.zeros((n, n))
        initial_covariance[:10, :10] = self.P
        if self.sensor_index is not None:
            i = self.sensor_index
            self.continuous_A[i, :10] = model.C / sensor_tau_minutes
            self.continuous_A[i, i] = -1 / sensor_tau_minutes
            self.measurement_C[:] = 0
            self.measurement_C[i] = 1
            # Initially blood and interstitial glucose have the same uncertainty.
            initial_covariance[i, :10] = model.C @ self.P
            initial_covariance[:10, i] = self.P @ model.C
            initial_covariance[i, i] = model.C @ self.P @ model.C
        if self.noise_index is not None:
            i = self.noise_index
            self.continuous_A[i, i] = np.log(noise_ar1_phi) / 5.0
            self.measurement_C[i] = 1
            initial_covariance[i, i] = self.sensor_variance
        self.x = np.zeros(n)
        self.P = initial_covariance
        self.Q = np.pad(self.Q, ((0, n - 10), (0, n - 10)))
        # With a colored-noise state, all configured noise variance belongs to
        # that state. A tiny readout variance avoids a singular conditioning step.
        self.readout_variance = self.sensor_variance if noise_ar1_phi == 0 else 1e-6
        self.innovation = 0.0
        self.normalized_innovation = 0.0
        self.delayed_fpu_grams = 0.0
        self.delayed_fpu_tau_minutes = 150.0

    @lru_cache(maxsize=32)
    def transition(self, minutes: float) -> tuple[np.ndarray, np.ndarray]:
        if not np.isfinite(minutes) or minutes <= 0:
            raise ValueError("Prediction interval must be finite and positive")
        n = len(self.x)
        block = np.zeros((n + 1, n + 1))
        block[:n, :n], block[:n, n] = self.continuous_A, self.continuous_B
        discrete = expm(block * minutes)
        return discrete[:n, :n], discrete[:n, n]

    def predict(self, delivered_units: float, minutes: float) -> None:
        if not np.isfinite(delivered_units) or delivered_units < 0:
            raise ValueError("Confirmed delivery must be finite and nonnegative")
        if self.delayed_fpu_grams > 1e-6:
            rel = self.delayed_fpu_grams * (1.0 - float(np.exp(-minutes / max(30.0, self.delayed_fpu_tau_minutes))))
            self.delayed_fpu_grams = max(0.0, self.delayed_fpu_grams - rel)
            self.x[8] += rel / self.model.scales[8]
        A, B = self.transition(minutes)
        deviation_rate = delivered_units * 60 / minutes - self.model.basal_u_per_h
        self.x = A @ self.x + B * deviation_rate
        self.P = A @ self.P @ A.T + self.Q * minutes
        if self.noise_index is not None:
            # Stationary OU noise: phi is defined per five minutes. This makes
            # its transition and innovation variance consistent at partial steps.
            self.P[self.noise_index, self.noise_index] += self.sensor_variance * (
                1 - self.noise_ar1_phi ** (2 * minutes / 5))
        self.P = (self.P + self.P.T) / 2

    def observe(self, glucose: float, *, max_innovation_sigma: float | None = None) -> bool:
        if not np.isfinite(glucose):
            raise ValueError("CGM observation must be finite")
        C = self.measurement_C
        self.innovation = float(glucose - self.model.glucose_mgdl - C @ self.x)
        variance = float(C @ self.P @ C + self.readout_variance)
        self.normalized_innovation = self.innovation / np.sqrt(variance)
        if max_innovation_sigma is not None and abs(self.normalized_innovation) > max_innovation_sigma:
            return False
        K = self.P @ C / variance
        self.x += K * self.innovation
        residual = np.eye(len(self.x)) - np.outer(K, C)
        self.P = residual @ self.P @ residual.T + np.outer(K, K) * self.readout_variance
        self.P = (self.P + self.P.T) / 2  # Joseph update, symmetric covariance
        return True

    def announce_meal(self, grams: float, *, protein_grams: float = 0.0, fat_grams: float = 0.0) -> None:
        if not np.isfinite(grams) or grams < 0:
            raise ValueError("Announced carbs must be finite and nonnegative")
        if not np.isfinite(protein_grams) or protein_grams < 0 or not np.isfinite(fat_grams) or fat_grams < 0:
            raise ValueError("Announced protein/fat grams must be finite and nonnegative")
        if protein_grams > 0.0 or fat_grams > 0.0:
            alpha_fast = float(np.clip(1.0 / (1.0 + 0.014 * fat_grams + 0.005 * protein_grams), 0.48, 1.0))
            fpu_equiv_g = 0.065 * (4.0 * protein_grams + 9.0 * fat_grams)
            self.x[8] += (alpha_fast * grams) / self.model.scales[8]
            self.delayed_fpu_grams += (1.0 - alpha_fast) * grams + fpu_equiv_g
            self.delayed_fpu_tau_minutes = float(np.clip(110.0 + 1.1 * fat_grams + 0.4 * protein_grams, 110.0, 210.0))
        else:
            self.x[8] += grams / self.model.scales[8]
