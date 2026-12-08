"""script to generate final-report figures and machine-readable sensitivity results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from distributed_bow_archery import (  # noqa: E402
    DistributedBowParameters,
    plot_distributed_result,
    run_distributed_bow,
)
from final_analysis import SensitivityStudy, run_sensitivity_study  # noqa: E402


def plot_sensitivity_study(study: SensitivityStudy) -> plt.Figure:
    """Create the spatial, temporal, and damping verification panels."""
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))

    axes[0, 0].plot(
        study.limb_segments,
        study.limb_release_speed,
        "o-",
        color="tab:blue",
    )
    axes[0, 0].set_xlabel("Limb edges per side, $N_b$ [-]")
    axes[0, 0].set_ylabel("Release speed, $v_r$ [m/s]")
    axes[0, 0].set_title("Limb spatial refinement")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(
        study.string_nodes,
        study.string_release_speed,
        "o-",
        color="tab:green",
    )
    axes[0, 1].set_xlabel("String nodes, $N_s$ [-]")
    axes[0, 1].set_ylabel("Release speed, $v_r$ [m/s]")
    axes[0, 1].set_title("String spatial refinement")
    axes[0, 1].grid(alpha=0.25)

    speed_axis = axes[1, 0]
    loss_axis = speed_axis.twinx()
    speed_axis.plot(
        study.time_step_ms,
        study.time_release_speed,
        "o-",
        color="tab:blue",
        label="release speed",
    )
    loss_axis.plot(
        study.time_step_ms,
        study.time_numerical_loss,
        "s--",
        color="tab:red",
        label="BE loss",
    )
    speed_axis.invert_xaxis()
    speed_axis.set_xlabel("Time step, $\\Delta t$ [ms]")
    speed_axis.set_ylabel("Release speed, $v_r$ [m/s]")
    loss_axis.set_ylabel("Numerical loss, $E_{\\mathrm{BE}}$ [J]")
    speed_axis.set_title("")
    lines1, labels1 = speed_axis.get_legend_handles_labels()
    lines2, labels2 = loss_axis.get_legend_handles_labels()
    speed_axis.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
    )
    speed_axis.grid(alpha=0.25)

    damping_axis = axes[1, 1]
    work_axis = damping_axis.twinx()
    damping_axis.plot(
        study.damping_scale,
        study.damping_release_speed,
        "o-",
        color="tab:blue",
        label="release speed",
    )
    work_axis.plot(
        study.damping_scale,
        study.damping_work_at_release,
        "s--",
        color="tab:orange",
        label="damping work",
    )
    damping_axis.set_xlabel("Damping multiplier, $c/c_0$ [-]")
    damping_axis.set_ylabel("Release speed, $v_r$ [m/s]")
    work_axis.set_ylabel("Damping work, $W_d$ [J]")
    damping_axis.set_title("")
    lines1, labels1 = damping_axis.get_legend_handles_labels()
    lines2, labels2 = work_axis.get_legend_handles_labels()
    damping_axis.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
    )
    damping_axis.grid(alpha=0.25)

    figure.tight_layout(h_pad=3.0)
    return figure


def write_sensitivity_csv(study: SensitivityStudy, output_path: Path) -> None:
    """Write the plotted final sensitivity results in long-form CSV."""
    rows: list[
        tuple[str, str, float, float, str, float, str, str, float, str]
    ] = []
    for count, speed in zip(study.limb_segments, study.limb_release_speed):
        rows.append(
            (
                "limb_mesh", "edges", float(count), float(speed), "", 0.0,
                "", "", 0.0, "",
            )
        )
    for count, speed in zip(study.string_nodes, study.string_release_speed):
        rows.append(
            (
                "string_mesh", "nodes", float(count), float(speed), "", 0.0,
                "", "", 0.0, "",
            )
        )
    for step, speed, loss in zip(
        study.time_step_ms,
        study.time_release_speed,
        study.time_numerical_loss,
    ):
        rows.append(
            (
                "time_step",
                "dt_ms",
                float(step),
                float(speed),
                "numerical_loss_at_release",
                float(loss),
                "J",
                "",
                0.0,
                "",
            )
        )
    for scale, speed, work in zip(
        study.damping_scale,
        study.damping_release_speed,
        study.damping_work_at_release,
    ):
        rows.append(
            (
                "damping",
                "scale",
                float(scale),
                float(speed),
                "physical_damping_work_at_release",
                float(work),
                "J",
                "",
                0.0,
                "",
            )
        )
    for scale, speed, penetration in zip(
        study.contact_scale,
        study.contact_release_speed,
        study.contact_penetration_mm,
    ):
        rows.append(
            (
                "contact",
                "stiffness_scale",
                float(scale),
                float(speed),
                "maximum_penetration",
                float(penetration),
                "mm",
                "",
                0.0,
                "",
            )
        )
    for scale, speed in zip(
        study.regularization_scale,
        study.regularization_release_speed,
    ):
        rows.append(
            (
                "string_regularization",
                "EI_scale",
                float(scale),
                float(speed),
                "",
                0.0,
                "",
                "",
                0.0,
                "",
            )
        )
    for mass, speed, efficiency, published_speed, matched_speed in zip(
        study.arrow_mass_g,
        study.arrow_release_speed,
        study.arrow_efficiency,
        study.arrow_published_fit_speed,
        study.arrow_energy_matched_fit_speed,
    ):
        rows.append(
            (
                "arrow_mass",
                "arrow_mass_g",
                float(mass),
                float(speed),
                "launch_efficiency",
                float(100.0 * efficiency),
                "%",
                "published_virtual_mass_fit_speed",
                float(published_speed),
                "m/s",
            )
        )
        rows.append(
            (
                "arrow_mass",
                "arrow_mass_g",
                float(mass),
                float(speed),
                "launch_efficiency",
                float(100.0 * efficiency),
                "%",
                "energy_matched_virtual_mass_fit_speed",
                float(matched_speed),
                "m/s",
            )
        )

    with output_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "study",
                "parameter",
                "value",
                "release_speed_m_per_s",
                "secondary_metric",
                "secondary_value",
                "secondary_unit",
                "comparison_metric",
                "comparison_value",
                "comparison_unit",
            ]
        )
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("final_report/figures"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parameters = DistributedBowParameters()
    result = run_distributed_bow(parameters, verbose=False)
    study = run_sensitivity_study(parameters, result)

    result_figure = plot_distributed_result(result)
    result_figure.savefig(
        args.output_dir / "coupled_results.pdf",
        bbox_inches="tight",
    )
    plt.close(result_figure)

    sensitivity_figure = plot_sensitivity_study(study)
    sensitivity_figure.savefig(
        args.output_dir / "verification_sensitivity.pdf",
        bbox_inches="tight",
    )
    plt.close(sensitivity_figure)

    write_sensitivity_csv(study, args.output_dir / "sensitivity_results.csv")

    print("Final-report assets generated")
    print(
        "  limb mesh speeds   : "
        + ", ".join(f"{value:.3f}" for value in study.limb_release_speed)
        + " m/s"
    )
    print(
        "  string mesh speeds : "
        + ", ".join(f"{value:.3f}" for value in study.string_release_speed)
        + " m/s"
    )
    print(
        "  damping speeds     : "
        + ", ".join(f"{value:.3f}" for value in study.damping_release_speed)
        + " m/s"
    )
    print(
        "  arrow-mass speeds  : "
        + ", ".join(f"{value:.3f}" for value in study.arrow_release_speed)
        + " m/s"
    )


if __name__ == "__main__":
    main()
