"""another script for generating focused figures and video inputs for the final presentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from distributed_bow_archery import (  # noqa: E402
    DistributedBowParameters,
    DistributedBowResult,
    distributed_energy_derivatives,
    run_distributed_bow,
)
from validate_distributed_bow import (  # noqa: E402
    straight_cantilever_tip_deflection,
)


BLUE = "#2774AE"
GOLD = "#FFD100"
BROWN = "#8C4A1A"
ORANGE = "#F57C00"
NAVY = "#0B1F33"
GRAY = "#657786"


def configure_plot_style() -> None:
    """Use large, presentation-readable typography and a restrained palette."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _distributed_geometry(
    axis: plt.Axes,
    result: DistributedBowResult,
    index: int,
    *,
    show_arrow: bool = True,
) -> None:
    state = result.states[index]
    details = distributed_energy_derivatives(state, result.parameters)[3]
    upper = details["upper_nodes"]
    lower = details["lower_nodes"]
    string = details["string_nodes"]
    axis.plot(upper[1:, 0], upper[1:, 1], "o-", color=BROWN, lw=3, ms=4)
    axis.plot(lower[1:, 0], lower[1:, 1], "o-", color=BROWN, lw=3, ms=4)
    axis.plot(string[:, 0], string[:, 1], "o-", color=BLUE, lw=2.5, ms=3.5)
    axis.plot(
        [0.0, 0.0],
        [-result.parameters.riser_half_length, result.parameters.riser_half_length],
        color=NAVY,
        lw=8,
        solid_capstyle="round",
    )
    if show_arrow:
        arrow_x = state[result.parameters.arrow_x_index]
        arrow_tip = arrow_x + result.parameters.arrow_length
        axis.plot([arrow_x, arrow_tip], [0.0, 0.0], color=ORANGE, lw=4)
        axis.plot([arrow_tip], [0.0], ">", color=ORANGE, ms=11)
    axis.set_aspect("equal")


def plot_hero(result: DistributedBowResult) -> plt.Figure:
    """Render the full-draw state for the title slide."""
    figure, axis = plt.subplots(figsize=(9.6, 5.4), facecolor="#F7FAFC")
    axis.set_facecolor("#F7FAFC")
    _distributed_geometry(axis, result, 0)
    axis.set_xlim(-0.82, 0.68)
    axis.set_ylim(-0.94, 0.94)
    axis.axis("off")
    figure.tight_layout(pad=0.1)
    return figure


def plot_system_schematic(result: DistributedBowResult) -> plt.Figure:
    """Label the principal bodies and coupling in the full-draw state."""
    figure, axis = plt.subplots(figsize=(10.0, 5.4))
    _distributed_geometry(axis, result, 0)
    axis.set_xlim(-0.85, 0.78)
    axis.set_ylim(-0.95, 0.95)
    axis.axis("off")
    axis.annotate(
        "tension-only massive string",
        xy=(-0.66, 0.47),
        xytext=(-0.12, 0.78),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.8},
        color=BLUE,
        weight="bold",
    )
    axis.annotate(
        "distributed elastic limb",
        xy=(-0.15, 0.52),
        xytext=(0.25, 0.68),
        arrowprops={"arrowstyle": "->", "color": BROWN, "lw": 1.8},
        color=BROWN,
        weight="bold",
    )
    axis.annotate(
        "rigid translating arrow",
        xy=(0.28, 0.0),
        xytext=(0.12, -0.37),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.8},
        color=ORANGE,
        weight="bold",
    )
    axis.annotate(
        "unilateral nock contact",
        xy=(-0.70, 0.0),
        xytext=(-0.32, -0.72),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.8},
        color=NAVY,
        weight="bold",
    )
    figure.tight_layout(pad=0.2)
    return figure


def plot_discretization_and_assembly(
    result: DistributedBowResult,
) -> plt.Figure:
    """Show the solved coordinates, constraints, and energy assembly."""
    figure, (geometry_axis, flow_axis) = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.0),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )
    _distributed_geometry(geometry_axis, result, 0)
    geometry_axis.set_xlim(-0.86, 0.77)
    geometry_axis.set_ylim(-0.96, 0.96)
    geometry_axis.axis("off")
    geometry_axis.set_title("Discrete coordinates and coupling", weight="bold")
    geometry_axis.annotate(
        "fixed riser and root/ghost nodes",
        xy=(0.0, 0.08),
        xytext=(-0.80, 0.82),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.7},
        color=NAVY,
        fontsize=12,
        weight="bold",
    )
    geometry_axis.annotate(
        "string endpoint = limb-tip position",
        xy=(-0.19, 0.70),
        xytext=(-0.84, 0.50),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.7},
        color=BLUE,
        fontsize=12,
        weight="bold",
    )
    geometry_axis.annotate(
        "$q_m=(x_m,0)$ by symmetry",
        xy=(-0.69, 0.0),
        xytext=(-0.54, -0.48),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.7},
        color=BLUE,
        fontsize=12,
        weight="bold",
    )
    geometry_axis.annotate(
        "one rigid-arrow DOF: $x_a$",
        xy=(0.25, 0.0),
        xytext=(-0.02, -0.78),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.7},
        color=ORANGE,
        fontsize=12,
        weight="bold",
    )

    flow_axis.set_xlim(0.0, 1.0)
    flow_axis.set_ylim(0.0, 1.0)
    flow_axis.axis("off")
    flow_axis.set_title("What the solver assembles", weight="bold")
    boxes = [
        (
            0.76,
            "Free coordinate vector",
            "$q=[q_{\\mathrm{limbs}},q_{\\mathrm{string}},x_a]$",
            "#E8F2FA",
        ),
        (
            0.48,
            "Total potential energy",
            "$E=E_{s,b}+E_{b,b}+E_{s,s}+E_{contact}$",
            "#FFF4D6",
        ),
        (
            0.20,
            "Force and Newton matrix",
            "$f_{int}=-\\nabla E,\\quad K=\\nabla^2E$",
            "#F4E8DF",
        ),
    ]
    for center_y, title, equation, color in boxes:
        patch = plt.Rectangle(
            (0.06, center_y - 0.095),
            0.88,
            0.19,
            facecolor=color,
            edgecolor="#B8C4CF",
            lw=1.4,
            transform=flow_axis.transAxes,
        )
        flow_axis.add_patch(patch)
        flow_axis.text(
            0.10,
            center_y + 0.033,
            title,
            transform=flow_axis.transAxes,
            fontsize=13,
            weight="bold",
            color=NAVY,
        )
        flow_axis.text(
            0.10,
            center_y - 0.046,
            equation,
            transform=flow_axis.transAxes,
            fontsize=14,
            color=NAVY,
        )
    flow_axis.annotate(
        "",
        xy=(0.50, 0.585),
        xytext=(0.50, 0.665),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.8},
    )
    flow_axis.annotate(
        "",
        xy=(0.50, 0.305),
        xytext=(0.50, 0.385),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.8},
    )
    figure.tight_layout(w_pad=0.5)
    return figure


def plot_launch_sequence(result: DistributedBowResult) -> plt.Figure:
    """Show four time-resolved states of the coupled launch."""
    times = [0.0, 0.5 * result.release_time, result.release_time, 0.025]
    titles = ["Full draw", "Power stroke", "Final separation", "Bow vibration"]
    figure, axes = plt.subplots(1, 4, figsize=(14.0, 4.2), sharey=True)
    for axis, target_time, title in zip(axes, times, titles):
        index = int(np.argmin(np.abs(result.time - target_time)))
        _distributed_geometry(axis, result, index)
        axis.set_xlim(-0.82, 1.05)
        axis.set_ylim(-0.95, 0.95)
        axis.set_title(title)
        axis.set_xlabel(f"t = {1e3 * result.time[index]:.1f} ms")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.tight_layout(w_pad=0.2)
    return figure


def plot_contact_release(result: DistributedBowResult) -> plt.Figure:
    """Plot the natural contact-force transition and arrow acceleration."""
    figure, speed_axis = plt.subplots(figsize=(10.8, 5.6))
    force_axis = speed_axis.twinx()
    speed_axis.plot(
        result.time * 1e3,
        result.arrow_speed,
        color=BLUE,
        lw=3,
        label="arrow speed",
    )
    force_axis.plot(
        result.time * 1e3,
        result.contact_force,
        color=ORANGE,
        lw=2.5,
        label="nock contact force",
    )
    speed_axis.axvline(
        1e3 * result.release_time,
        color=NAVY,
        ls="--",
        lw=1.8,
        label=f"release at {1e3 * result.release_time:.1f} ms",
    )
    speed_axis.set_xlim(0.0, 23.0)
    speed_axis.set_ylim(bottom=0.0)
    force_axis.set_ylim(bottom=0.0)
    speed_axis.set_xlabel("time [ms]")
    speed_axis.set_ylabel("arrow speed [m/s]", color=BLUE)
    force_axis.set_ylabel("contact force [N]", color=ORANGE)
    speed_axis.grid(alpha=0.22)
    lines1, labels1 = speed_axis.get_legend_handles_labels()
    lines2, labels2 = force_axis.get_legend_handles_labels()
    speed_axis.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    figure.tight_layout()
    return figure


def plot_energy_transfer(result: DistributedBowResult) -> plt.Figure:
    """Plot the launch energy partition through separation."""
    figure, axis = plt.subplots(figsize=(8.7, 5.4))
    milliseconds = result.time * 1e3
    axis.plot(milliseconds, result.limb_energy, lw=2.5, label="limb elastic")
    axis.plot(
        milliseconds,
        result.string_energy,
        lw=2.5,
        color="#7A5195",
        label="string elastic",
    )
    axis.plot(milliseconds, result.kinetic_energy, lw=2.5, label="bow + string kinetic")
    axis.plot(
        milliseconds,
        result.arrow_kinetic_energy,
        lw=3,
        color=ORANGE,
        label="arrow kinetic",
    )
    axis.axvline(1e3 * result.release_time, color=NAVY, ls="--", lw=1.5)
    axis.set_xlim(0.0, 23.0)
    axis.set_xlabel("time [ms]")
    axis.set_ylabel("energy [J]")
    axis.grid(alpha=0.22)
    axis.legend(ncol=2)
    figure.tight_layout()
    return figure


def plot_force_draw(result: DistributedBowResult) -> plt.Figure:
    """Plot static force draw and the published comparison point."""
    figure, axis = plt.subplots(figsize=(8.7, 5.4))
    axis.plot(
        result.equilibria.draw_displacement,
        result.equilibria.draw_force,
        "o-",
        color=BLUE,
        lw=3,
        ms=6,
        label="DER simulation",
    )
    axis.plot(
        [0.429],
        [126.9],
        "s",
        color=ORANGE,
        ms=9,
        label="published Greenhorn endpoint",
    )
    axis.set_xlabel("draw displacement [m]")
    axis.set_ylabel("draw force [N]")
    axis.set_xlim(left=0.0)
    axis.set_ylim(bottom=0.0)
    axis.grid(alpha=0.22)
    axis.legend(loc="upper left")
    figure.tight_layout()
    return figure


def plot_beam_convergence(parameters: DistributedBowParameters) -> plt.Figure:
    """Plot convergence of the DER limb to Euler--Bernoulli beam theory."""
    tip_force = 0.01
    segments = np.array([8, 16, 32])
    theory = tip_force * parameters.limb_length**3 / (3.0 * parameters.limb_EI)
    values = np.array(
        [
            straight_cantilever_tip_deflection(
                segment_count=int(count),
                length=parameters.limb_length,
                bending_rigidity=parameters.limb_EI,
                axial_rigidity=parameters.limb_EA,
                tip_force=tip_force,
            )
            for count in segments
        ]
    )
    errors = 100.0 * np.abs(values / theory - 1.0)
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    axis.plot(segments, errors, "o-", color=BLUE, lw=3, ms=8)
    for count, error in zip(segments, errors):
        axis.annotate(
            f"{error:.2f}%",
            (count, error),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=NAVY,
        )
    axis.set_xlabel("limb edges")
    axis.set_ylabel("tip-deflection error [%]")
    axis.set_xticks(segments)
    axis.set_ylim(0.0, max(errors) * 1.2)
    axis.grid(alpha=0.22)
    figure.tight_layout()
    return figure


def save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("final_presentation/figures"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    parameters = DistributedBowParameters()
    result = run_distributed_bow(parameters, compute_flight=False, verbose=False)

    figures = {
        "hero_full_draw.png": plot_hero(result),
        "system_schematic.png": plot_system_schematic(result),
        "discretization_assembly.png": plot_discretization_and_assembly(result),
        "launch_sequence.png": plot_launch_sequence(result),
        "contact_release.png": plot_contact_release(result),
        "energy_transfer.png": plot_energy_transfer(result),
        "force_draw.png": plot_force_draw(result),
        "beam_convergence.png": plot_beam_convergence(parameters),
    }
    for file_name, figure in figures.items():
        save_figure(figure, args.output_dir / file_name)

    print(f"Presentation assets written to {args.output_dir}")
    print(f"  release speed : {result.release_speed:.3f} m/s")
    print(f"  release time  : {1e3 * result.release_time:.3f} ms")
    print(f"  efficiency    : {100.0 * result.launch_efficiency:.2f}%")


if __name__ == "__main__":
    main()
