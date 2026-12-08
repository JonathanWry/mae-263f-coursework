"""Final convergence and sensitivity studies for the distributed bow model."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from distributed_bow_archery import (
    DistributedBowParameters,
    DistributedBowResult,
    run_distributed_bow,
)


@dataclass(frozen=True)
class SensitivityStudy:
    """Quantities used by the final verification plots and report tables."""

    limb_segments: np.ndarray
    limb_release_speed: np.ndarray
    string_nodes: np.ndarray
    string_release_speed: np.ndarray
    time_step_ms: np.ndarray
    time_release_speed: np.ndarray
    time_numerical_loss: np.ndarray
    damping_scale: np.ndarray
    damping_release_speed: np.ndarray
    damping_work_at_release: np.ndarray
    contact_scale: np.ndarray
    contact_release_speed: np.ndarray
    contact_penetration_mm: np.ndarray
    regularization_scale: np.ndarray
    regularization_release_speed: np.ndarray
    arrow_mass_scale: np.ndarray
    arrow_mass_g: np.ndarray
    arrow_release_speed: np.ndarray
    arrow_efficiency: np.ndarray
    arrow_published_fit_speed: np.ndarray
    arrow_energy_matched_fit_speed: np.ndarray


def _release_index(result: DistributedBowResult) -> int:
    return int(np.argmin(np.abs(result.time - result.release_time)))


def numerical_loss_at_release(result: DistributedBowResult) -> float:
    """Return energy not accounted for after physical damping is included."""
    return float(result.energy_balance_error[_release_index(result)])


def damping_work_at_release(result: DistributedBowResult) -> float:
    """Return the explicitly modeled physical damping work at release."""
    return float(result.damping_work[_release_index(result)])


def run_sensitivity_study(
    parameters: DistributedBowParameters | None = None,
    default_result: DistributedBowResult | None = None,
) -> SensitivityStudy:
    """Run the final spatial, temporal, damping, and penalty studies."""
    parameters = parameters or DistributedBowParameters()
    default_result = default_result or run_distributed_bow(
        parameters,
        compute_flight=False,
        verbose=False,
    )

    def run_variant(**changes: float | int) -> DistributedBowResult:
        variant = replace(
            parameters,
            launch_duration=0.022,
            **changes,
        )
        return run_distributed_bow(
            variant,
            force_draw_points=17,
            compute_flight=False,
            verbose=False,
        )

    coarse_limb = run_variant(limb_segments=8)
    fine_limb = run_variant(limb_segments=12)

    coarse_string = run_variant(string_node_count=11)
    fine_string = run_variant(string_node_count=31)

    coarse_time = run_variant(launch_dt=2.0e-4)
    fine_time = run_variant(launch_dt=5.0e-5)

    half_damping = run_variant(
        limb_damping=0.5 * parameters.limb_damping,
        string_damping=0.5 * parameters.string_damping,
    )
    double_damping = run_variant(
        limb_damping=2.0 * parameters.limb_damping,
        string_damping=2.0 * parameters.string_damping,
    )

    stiff_contact = run_variant(
        contact_stiffness=2.0 * parameters.contact_stiffness,
    )
    weaker_regularization = run_variant(
        string_EI=0.1 * parameters.string_EI,
    )

    half_arrow_mass = run_variant(arrow_mass=0.5 * parameters.arrow_mass)
    three_quarter_arrow_mass = run_variant(
        arrow_mass=0.75 * parameters.arrow_mass
    )
    one_and_half_arrow_mass = run_variant(
        arrow_mass=1.5 * parameters.arrow_mass
    )
    double_arrow_mass = run_variant(arrow_mass=2.0 * parameters.arrow_mass)
    arrow_mass_scale = np.array([0.5, 0.75, 1.0, 1.5, 2.0])
    arrow_mass = parameters.arrow_mass * arrow_mass_scale
    arrow_results = (
        half_arrow_mass,
        three_quarter_arrow_mass,
        default_result,
        one_and_half_arrow_mass,
        double_arrow_mass,
    )

    # Tuijn and Kooi's Greenhorn-bow virtual-mass fit:
    # r W = 0.5 (m + K) v^2, with W=33.2 J, K=9.2 g, and r=1.04.
    published_draw_energy = 33.2
    published_virtual_mass = 9.2e-3
    published_energy_factor = 1.04
    arrow_published_fit_speed = np.sqrt(
        2.0 * published_energy_factor * published_draw_energy
        / (arrow_mass + published_virtual_mass)
    )
    # Compare the mass dependence at the same available draw energy. This
    # rescaling is a model-based comparison, not an additional measurement.
    arrow_energy_matched_fit_speed = arrow_published_fit_speed * np.sqrt(
        default_result.available_energy / published_draw_energy
    )

    return SensitivityStudy(
        limb_segments=np.array([8, parameters.limb_segments, 12]),
        limb_release_speed=np.array(
            [
                coarse_limb.release_speed,
                default_result.release_speed,
                fine_limb.release_speed,
            ]
        ),
        string_nodes=np.array([11, parameters.string_node_count, 31]),
        string_release_speed=np.array(
            [
                coarse_string.release_speed,
                default_result.release_speed,
                fine_string.release_speed,
            ]
        ),
        time_step_ms=np.array([0.20, 0.10, 0.05]),
        time_release_speed=np.array(
            [
                coarse_time.release_speed,
                default_result.release_speed,
                fine_time.release_speed,
            ]
        ),
        time_numerical_loss=np.array(
            [
                numerical_loss_at_release(coarse_time),
                numerical_loss_at_release(default_result),
                numerical_loss_at_release(fine_time),
            ]
        ),
        damping_scale=np.array([0.5, 1.0, 2.0]),
        damping_release_speed=np.array(
            [
                half_damping.release_speed,
                default_result.release_speed,
                double_damping.release_speed,
            ]
        ),
        damping_work_at_release=np.array(
            [
                damping_work_at_release(half_damping),
                damping_work_at_release(default_result),
                damping_work_at_release(double_damping),
            ]
        ),
        contact_scale=np.array([1.0, 2.0]),
        contact_release_speed=np.array(
            [default_result.release_speed, stiff_contact.release_speed]
        ),
        contact_penetration_mm=np.array(
            [
                -1e3 * np.min(default_result.contact_gap),
                -1e3 * np.min(stiff_contact.contact_gap),
            ]
        ),
        regularization_scale=np.array([1.0, 0.1]),
        regularization_release_speed=np.array(
            [default_result.release_speed, weaker_regularization.release_speed]
        ),
        arrow_mass_scale=arrow_mass_scale,
        arrow_mass_g=1.0e3 * arrow_mass,
        arrow_release_speed=np.array(
            [result.release_speed for result in arrow_results]
        ),
        arrow_efficiency=np.array(
            [result.launch_efficiency for result in arrow_results]
        ),
        arrow_published_fit_speed=arrow_published_fit_speed,
        arrow_energy_matched_fit_speed=arrow_energy_matched_fit_speed,
    )
