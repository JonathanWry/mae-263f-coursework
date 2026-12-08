# MAE 263F Coursework

Personal coursework repository for UCLA MAE 263F, *Mechanics of Flexible
Structures and Soft Robots*.

## Assignments

- [`homework_1/`](homework_1/): modular one-dimensional
  mass-spring-damper simulator using implicit and explicit Euler integration.
- [`homework_2/`](homework_2/): implicit planar-beam simulator for a beam falling
  in viscous fluid and a point-loaded simply supported beam.
- [`homework_3/`](homework_3/): three-dimensional Discrete Elastic Rod simulator
  for straight and naturally curved clamped-free rods.
- [`homework_4/`](homework_4/): triangle-mesh edges and hinges, shell bending
  energy, and a finite-difference gradient check.
- [`final_project/`](final_project/): soft bowstring and rigid-arrow model that
  predicts release speed, energy transfer, trajectory, and required aim angle.

## Project reports and presentation

- [Proposal](proposal/mechae_263F_proposal.pdf)
- [Midterm progress report](midterm_report/mechae_263f_midterm_report.pdf)
- [Final report](final_report/FinalReport.pdf)
- [Presentation slides](final_report/Presentation.pdf)

The [simulation code](final_project/) is in its own folder. The submission
folder is [`final_report/`](final_report/).

Each assignment directory contains its own source code, run instructions, and
optional validation utilities. Course handouts and lecture files are not
redistributed in this repository.

## Environment

Create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

From the repository root, run the coupled simulation or its animation:

```bash
python3 final_project/distributed_bow_archery.py
python3 final_project/distributed_bow_archery.py --animate
```

Run the model checks with `python3 final_project/validate_distributed_bow.py`.
The slower mesh and parameter sweeps use the same command with `--extended`.
See the [project README](final_project/README.md) for figure generation and
additional run options.
