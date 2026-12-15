#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Nuplan-Devkit (https://github.com/motional/nuplan-devkit)
# Copyright (c) 2021 Motional. All Rights Reserved.
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Optional

import numpy as np
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel


# Preset noise intensities: standard deviation of the acceleration [m/s^2] and tire steering rate [rad/s] noise.
NOISE_LEVELS = {
    "low": {"accel_std": 0.5, "steer_std": 0.1},
    "medium": {"accel_std": 1.0, "steer_std": 0.2},
    "high": {"accel_std": 1.5, "steer_std": 0.3},
}


class PerturbedKinematicBicycleModel(KinematicBicycleModel):
    """Kinematic bicycle model with configurable noise perturbations on control commands."""

    def __init__(
        self,
        vehicle: VehicleParameters,
        max_steering_angle: float = np.pi / 3,
        accel_time_constant: float = 0.2,
        steering_angle_time_constant: float = 0.05,
        noise_mode: str = "ou",
        noise_seed: int = 42,
        noise_level: str = "high",
        accel_std: Optional[float] = None,
        steer_std: Optional[float] = None,
        accel_mean: float = 0.0,
        steer_mean: float = 0.0,
        ou_accel_theta: float = 2.0,
        ou_steer_theta: float = 2.0,
    ):
        super().__init__(vehicle, max_steering_angle, accel_time_constant, steering_angle_time_constant)

        if noise_level not in NOISE_LEVELS:
            raise ValueError(f"noise_level must be one of {list(NOISE_LEVELS)}, got '{noise_level}'")
        preset = NOISE_LEVELS[noise_level]

        self.noise_mode = noise_mode
        # Explicit std values take precedence over the preset
        self.accel_std = preset["accel_std"] if accel_std is None else accel_std
        self.steer_std = preset["steer_std"] if steer_std is None else steer_std
        self.accel_mean = accel_mean
        self.steer_mean = steer_mean
        self.ou_accel_theta = ou_accel_theta
        self.ou_steer_theta = ou_steer_theta

        self.rng = np.random.RandomState(noise_seed if noise_seed >= 0 else None)
        self.ou_accel_state = accel_mean
        self.ou_steer_state = steer_mean
        self.last_time_us = None

    def _update_ou(self, state: float, theta: float, mu: float, sigma: float, dt: float) -> float:
        drift = theta * (mu - state) * dt
        diffusion = sigma * np.sqrt(dt) * self.rng.normal(0, 1)
        return state + drift + diffusion

    def propagate_state(
        self,
        state: EgoState,
        ideal_dynamic_state: DynamicCarState,
        sampling_time: TimePoint,
    ) -> EgoState:
        accel_cmd = ideal_dynamic_state.rear_axle_acceleration_2d.x
        steering_rate_cmd = ideal_dynamic_state.tire_steering_rate

        if self.noise_mode == "gaussian":
            if self.accel_std > 0:
                accel_cmd += self.rng.normal(self.accel_mean, self.accel_std)
            if self.steer_std > 0:
                steering_rate_cmd += self.rng.normal(self.steer_mean, self.steer_std)

        elif self.noise_mode == "ou":
            if self.last_time_us is not None:
                delta = state.time_point.time_us - self.last_time_us
                if delta < 0 or delta > 1_000_000:
                    self.ou_accel_state = self.accel_mean
                    self.ou_steer_state = self.steer_mean
            self.last_time_us = state.time_point.time_us

            dt = sampling_time.time_s
            if self.accel_std > 0:
                self.ou_accel_state = self._update_ou(
                    self.ou_accel_state, self.ou_accel_theta, self.accel_mean, self.accel_std, dt
                )
                accel_cmd += self.ou_accel_state
            if self.steer_std > 0:
                self.ou_steer_state = self._update_ou(
                    self.ou_steer_state, self.ou_steer_theta, self.steer_mean, self.steer_std, dt
                )
                steering_rate_cmd += self.ou_steer_state

        if self.accel_std > 0 or self.steer_std > 0:
            modified = DynamicCarState.build_from_rear_axle(
                rear_axle_to_center_dist=state.car_footprint.rear_axle_to_center_dist,
                rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_velocity_2d,
                rear_axle_acceleration_2d=StateVector2D(accel_cmd, 0),
                tire_steering_rate=steering_rate_cmd,
            )
            return super().propagate_state(state, modified, sampling_time)

        return super().propagate_state(state, ideal_dynamic_state, sampling_time)
