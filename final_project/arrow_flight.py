"""Rigid-arrow flight and target interpolation used after bowstring release."""

from __future__ import annotations

import numpy as np


def arrow_acceleration(
    velocity: np.ndarray,
    mass: float,
    diameter: float,
    air_density: float,
    drag_coefficient: float,
) -> np.ndarray:
    speed = np.linalg.norm(velocity)
    area = np.pi * diameter**2 / 4.0
    drag = (
        -0.5 * air_density * drag_coefficient * area * speed * velocity
        if speed > 0.0
        else np.zeros(2)
    )
    return drag / mass + np.array([0.0, -9.81])


def simulate_flight(
    release_speed: float,
    aim_angle_degrees: float,
    target_distance: float,
    initial_height: float,
    arrow_mass: float,
    arrow_diameter: float,
    flight_dt: float = 0.001,
    maximum_time: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the rigid arrow trajectory with RK4."""
    angle = np.deg2rad(aim_angle_degrees)
    position = np.array([0.0, initial_height])
    velocity = release_speed * np.array([np.cos(angle), np.sin(angle)])
    times = [0.0]
    positions = [position.copy()]
    velocities = [velocity.copy()]

    def derivative(state: np.ndarray) -> np.ndarray:
        v = state[2:4]
        return np.r_[
            v,
            arrow_acceleration(v, arrow_mass, arrow_diameter, 1.225, 1.0),
        ]

    steps = int(np.ceil(maximum_time / flight_dt))
    state = np.r_[position, velocity]
    for step in range(1, steps + 1):
        k1 = derivative(state)
        k2 = derivative(state + 0.5 * flight_dt * k1)
        k3 = derivative(state + 0.5 * flight_dt * k2)
        k4 = derivative(state + flight_dt * k3)
        state = state + flight_dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        times.append(step * flight_dt)
        positions.append(state[:2].copy())
        velocities.append(state[2:4].copy())
        if state[0] >= target_distance:
            break
    return np.asarray(times), np.asarray(positions), np.asarray(velocities)


def interpolate_at_target(
    positions: np.ndarray,
    values: np.ndarray,
    target_distance: float,
) -> np.ndarray:
    index = int(np.searchsorted(positions[:, 0], target_distance))
    if index == 0 or index >= len(positions):
        raise RuntimeError("arrow did not reach the target distance")
    x0, x1 = positions[index - 1 : index + 1, 0]
    fraction = (target_distance - x0) / (x1 - x0)
    return values[index - 1] + fraction * (values[index] - values[index - 1])


def required_aim_angle(
    release_speed: float,
    target_distance: float,
    initial_height: float,
    target_height: float,
    arrow_mass: float,
    arrow_diameter: float,
) -> float:
    """Find the low-angle trajectory that reaches the target height."""
    lower = 0.0
    upper = 30.0

    def height_error(angle: float) -> float:
        _, positions, _ = simulate_flight(
            release_speed,
            angle,
            target_distance,
            initial_height,
            arrow_mass,
            arrow_diameter,
        )
        height = float(
            interpolate_at_target(positions, positions[:, 1], target_distance)
        )
        return height - target_height

    if height_error(lower) * height_error(upper) > 0.0:
        raise RuntimeError("could not bracket an aim angle for this target")
    for _ in range(40):
        middle = 0.5 * (lower + upper)
        if height_error(middle) > 0.0:
            upper = middle
        else:
            lower = middle
    return 0.5 * (lower + upper)
