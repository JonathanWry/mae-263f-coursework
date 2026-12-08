# Bow-string-arrow simulation

The main model is `distributed_bow_archery.py`.

- The rigid riser is fixed.
- Each bow limb is a multi-segment planar DER with distributed mass,
  stretching, bending, and a prescribed unstrung shape.
- The massive string is a tension-only planar chain attached to the two moving
  limb tips. A very small bending term regularizes its slack shape but is not
  used as physical bowstring stiffness.
- The arrow is a rigid translating mass.
- One-sided penalty contact transfers force from the string to the arrow and
  allows separation without prescribing a release position.
- Backward Euler and Newton iteration advance the coupled dynamics.

`arrow_flight.py` contains the rigid-arrow trajectory and target calculation
used after release.
`generate_final_report_assets.py` and
`generate_final_presentation_assets.py` produce the current report and slide
figures; `final_analysis.py` and `validate_string_wave_speed.py` support their
validation checks.

The default case we use is a straight-end approximation calibrated against the
Greenhorn Comet TD 350 measurements reported by Tuijn and Kooi (1992). A full
working-recurve model is intentionally excluded because it would also require
frictionless string--limb contact and a moving string detachment point.

## Run

```bash
python3 final_project/distributed_bow_archery.py
```

Animation:

```bash
python3 final_project/distributed_bow_archery.py --animate
```

Save an MP4 instead of opening a window:

```bash
python3 final_project/distributed_bow_archery.py --no-show \
  --save-animation final_project/distributed_bow_launch.mp4
```

Verification:

```bash
python3 final_project/validate_distributed_bow.py
```

The verification checks the assembled derivatives, zero energy of the natural
limb shape, the tension-only cable law, convergence to Euler--Bernoulli
cantilever theory, force--draw work versus state energy, static residuals,
unilateral contact and release, fixed root clamps, distributed limb rotation,
published bow data, and the configured draw-force and strain constraints. Run
the slower limb/string mesh, time-step, damping, contact-stiffness, and
string-regularization sensitivity checks with:

```bash
python3 final_project/validate_distributed_bow.py --extended
```

Generate the final-report result figure, convergence/sensitivity figure, and
machine-readable CSV from the repository root with:

```bash
MPLBACKEND=Agg python3 final_project/generate_final_report_assets.py
```

Generate the focused final-presentation figures with:

```bash
MPLBACKEND=Agg python3 final_project/generate_final_presentation_assets.py
```

The final sensitivity study separates explicitly modeled damping work from
the numerical loss introduced by backward Euler. Its default results are:

- Limb edges 8/10/12: 48.575/49.273/49.747 m/s.
- String nodes 11/21/31: 49.191/49.273/49.289 m/s.
- Time steps 0.20/0.10/0.05 ms: 48.634/49.273/49.653 m/s.
- Damping scales 0.5/1/2: 49.369/49.273/49.082 m/s.
- Arrow masses 9.05/13.58/18.10/27.15/36.20 g:
  58.114/52.715/49.273/43.163/38.306 m/s. They differ by at most 2.82%
  from the published Greenhorn virtual-mass fit after scaling its draw energy
  from 33.2 J to the simulated 30.795 J. This is a fit-based trend check, not
  a point-by-point comparison with measured arrow speeds.

Default result (10 limb segments and 21 string nodes): 0.207 m brace height,
130.4 N full-draw force, 30.8 J available draw energy, 49.27 m/s release speed,
and 71.35% efficiency. Tuijn and Kooi's matched-weight Greenhorn comparison
reports 126.9 N, 32.16 J, and 70.2% in its Table 5. Its separate Dacron-string
test reports 49.73 m/s in Table 3. The simulated limb tips remain behind the
riser after release.

## Model sources

- B. W. Kooi, "On the mechanics of the bow and arrow," *Journal of
  Engineering Mathematics*, 1981, https://doi.org/10.1007/BF00052515.
- C. Tuijn and B. W. Kooi, "The measurement of arrow velocities in the
  students' laboratory," *European Journal of Physics*, 1992,
  https://www.bio.vu.nl/thb/users/kooi/tuko92.pdf.
- M. Tiermas, "The limb deformation of the compound bow," *Meccanica*, 2017,
  https://doi.org/10.1007/s11012-016-0485-0.
