"""Validate transverse wave speed of the tension-only bowstring model.

A straight string is uniformly prestrained and linearized about that state
using the same tension-only edge Hessian and lumped-mass rule as the launch
simulation.  The lowest transverse eigenfrequency gives a numerical wave
speed, which is compared with c = sqrt(T / mu).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from distributed_bow_archery import (
    DistributedBowParameters,
    tension_only_edge_energy_derivatives,
)


@dataclass(frozen=True)
class WaveSpeedResult:
    node_count: int
    axial_rigidity: float
    prestrain: float
    tension: float
    theory_speed: float
    numerical_speed: float
    relative_error: float
    fundamental_frequency: float


def transverse_wave_speed(
    *,
    node_count: int,
    rest_length: float,
    total_mass: float,
    axial_rigidity: float,
    prestrain: float,
) -> WaveSpeedResult:
    """Return the fundamental-mode wave speed for a prestrained string."""
    if node_count < 3:
        raise ValueError("node_count must be at least 3")
    if prestrain <= 0.0:
        raise ValueError("prestrain must be positive for transverse stiffness")

    edge_count = node_count - 1
    rest_edge_length = rest_length / edge_count
    current_length = rest_length * (1.0 + prestrain)
    x_coordinates = np.linspace(0.0, current_length, node_count)
    nodes = np.column_stack((x_coordinates, np.zeros(node_count)))
    state = nodes.reshape(-1)
    hessian = np.zeros((state.size, state.size))

    for edge_index in range(edge_count):
        local_indices = np.arange(2 * edge_index, 2 * edge_index + 4)
        _, _, local_hessian = tension_only_edge_energy_derivatives(
            state[local_indices], rest_edge_length, axial_rigidity
        )
        hessian[np.ix_(local_indices, local_indices)] += local_hessian

    # Fixed-fixed transverse modes: only interior y coordinates are free.
    transverse_indices = 2 * np.arange(1, node_count - 1) + 1
    transverse_stiffness = hessian[
        np.ix_(transverse_indices, transverse_indices)
    ]

    edge_mass = total_mass / edge_count
    transverse_mass = np.full(node_count - 2, edge_mass)
    inverse_sqrt_mass = np.diag(1.0 / np.sqrt(transverse_mass))
    mass_normalized_stiffness = (
        inverse_sqrt_mass
        @ transverse_stiffness
        @ inverse_sqrt_mass
    )
    eigenvalues = np.linalg.eigvalsh(mass_normalized_stiffness)
    positive = eigenvalues[eigenvalues > 1.0e-10]
    if positive.size == 0:
        raise RuntimeError("no positive transverse mode was found")

    angular_frequency = float(np.sqrt(positive[0]))
    fundamental_frequency = angular_frequency / (2.0 * np.pi)
    numerical_speed = 2.0 * current_length * fundamental_frequency

    tension = axial_rigidity * prestrain
    current_linear_density = total_mass / current_length
    theory_speed = float(np.sqrt(tension / current_linear_density))
    relative_error = abs(numerical_speed / theory_speed - 1.0)
    return WaveSpeedResult(
        node_count=node_count,
        axial_rigidity=axial_rigidity,
        prestrain=prestrain,
        tension=tension,
        theory_speed=theory_speed,
        numerical_speed=numerical_speed,
        relative_error=relative_error,
        fundamental_frequency=fundamental_frequency,
    )


def run_validation(
    parameters: DistributedBowParameters | None = None,
    *,
    prestrain: float = 0.01,
) -> tuple[list[WaveSpeedResult], list[WaveSpeedResult]]:
    """Run rigidity-scaling and mesh-convergence checks."""
    parameters = parameters or DistributedBowParameters()
    rigidity_factors = (0.5, 0.75, 1.0, 1.5, 2.0)
    scaling_results = [
        transverse_wave_speed(
            node_count=parameters.string_node_count,
            rest_length=parameters.string_rest_length,
            total_mass=parameters.string_mass,
            axial_rigidity=factor * parameters.string_EA,
            prestrain=prestrain,
        )
        for factor in rigidity_factors
    ]
    mesh_results = [
        transverse_wave_speed(
            node_count=node_count,
            rest_length=parameters.string_rest_length,
            total_mass=parameters.string_mass,
            axial_rigidity=parameters.string_EA,
            prestrain=prestrain,
        )
        for node_count in (11, 21, 41, 81)
    ]
    return scaling_results, mesh_results


def write_results(
    path: Path,
    scaling_results: list[WaveSpeedResult],
    mesh_results: list[WaveSpeedResult],
) -> None:
    """Write traceable source data for the validation figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "study",
                "node_count",
                "EA_N",
                "prestrain",
                "tension_N",
                "theory_speed_m_per_s",
                "numerical_speed_m_per_s",
                "relative_error",
                "fundamental_frequency_Hz",
            ]
        )
        for study, results in (
            ("rigidity_scaling", scaling_results),
            ("mesh_convergence", mesh_results),
        ):
            for result in results:
                writer.writerow(
                    [
                        study,
                        result.node_count,
                        result.axial_rigidity,
                        result.prestrain,
                        result.tension,
                        result.theory_speed,
                        result.numerical_speed,
                        result.relative_error,
                        result.fundamental_frequency,
                    ]
                )


def plot_validation(
    output_stem: Path,
    scaling_results: list[WaveSpeedResult],
    mesh_results: list[WaveSpeedResult],
    reference_axial_rigidity: float,
) -> None:
    """Plot the proportional law and spatial convergence."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    blue = "#2774AE"
    orange = "#F57C00"
    navy = "#0B1F33"
    gray = "#6B7785"

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.15),
        constrained_layout=True,
    )

    rigidity_ratio = np.array(
        [result.axial_rigidity / reference_axial_rigidity for result in scaling_results]
    )
    reference_speed = next(
        result.numerical_speed
        for result in scaling_results
        if np.isclose(result.axial_rigidity, reference_axial_rigidity)
    )
    squared_speed_ratio = np.array(
        [(result.numerical_speed / reference_speed) ** 2 for result in scaling_results]
    )
    axes[0].plot(
        [0.4, 2.1],
        [0.4, 2.1],
        color=gray,
        lw=1.5,
        ls="--",
        label="Theory: squared speed $\\propto EA_s$",
    )
    axes[0].plot(
        rigidity_ratio,
        squared_speed_ratio,
        "o",
        color=blue,
        ms=6,
        label="DER eigenmode",
    )
    axes[0].set(
        xlabel="Axial-rigidity ratio, $EA_s/EA_{s,0}$ [-]",
        ylabel="Squared speed ratio, $c^2/c_0^2$ [-]",
        xlim=(0.4, 2.1),
        ylim=(0.4, 2.1),
        title="",
    )
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        fontsize=8,
        frameon=False,
    )
    axes[0].grid(alpha=0.22)

    node_counts = np.array([result.node_count for result in mesh_results])
    errors = 100.0 * np.array([result.relative_error for result in mesh_results])
    if np.any(errors <= 0.0):
        raise ValueError("log-scale convergence errors must be positive")
    axes[1].plot(node_counts, errors, "o-", color=orange, lw=2, ms=6)
    default_result = next(
        result for result in mesh_results if result.node_count == 21
    )
    axes[1].text(
        0.52,
        0.90,
        f"default: {default_result.relative_error * 100.0:.3f}%",
        transform=axes[1].transAxes,
        color=navy,
        fontsize=8,
    )
    axes[1].set(
        xlabel="String nodes, $N_s$ [-]",
        ylabel="Wave-speed error, $\\varepsilon_c$ [%]",
        title="Spatial convergence",
        xticks=node_counts,
    )
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.22, which="both")

    for label, axis in zip(("a", "b"), axes):
        axis.text(
            -0.14,
            1.06,
            label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )

    figure.suptitle(
        "Bowstring wave-speed validation at 1% prestrain",
        fontsize=11,
        fontweight="bold",
    )
    figure.canvas.draw()

    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            figure,
            json_out=str(output_stem.with_suffix(".alignment.json")),
            overlay_svg=str(output_stem.with_suffix(".alignment.svg")),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
        )
    except ImportError:
        pass

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("final_report/figures"),
    )
    args = parser.parse_args()
    parameters = DistributedBowParameters()
    scaling_results, mesh_results = run_validation(parameters)

    default_result = next(
        result for result in mesh_results if result.node_count == 21
    )
    normalized_error = max(
        abs(
            (result.numerical_speed / default_result.numerical_speed) ** 2
            - result.axial_rigidity / parameters.string_EA
        )
        for result in scaling_results
    )
    assert normalized_error < 1.0e-10
    assert default_result.relative_error < 2.0e-3
    assert np.all(
        np.diff([result.relative_error for result in mesh_results]) < 0.0
    )

    data_path = args.output_dir / "string_wave_validation.csv"
    figure_stem = args.output_dir / "string_wave_validation"
    write_results(data_path, scaling_results, mesh_results)
    plot_validation(
        figure_stem,
        scaling_results,
        mesh_results,
        parameters.string_EA,
    )

    print("Bowstring wave-speed validation: passed")
    print(
        f"  default theory speed    : {default_result.theory_speed:.6f} m/s"
    )
    print(
        f"  default numerical speed : {default_result.numerical_speed:.6f} m/s"
    )
    print(
        f"  default relative error  : {100.0 * default_result.relative_error:.4f}%"
    )
    print(f"  maximum scaling error   : {normalized_error:.3e}")
    print(f"  source data             : {data_path}")
    print(f"  figure                  : {figure_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
