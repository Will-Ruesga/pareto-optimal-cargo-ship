# Cargo Ship Pareto Optimization (MS Leiden)

This mini-project approximates the **Pareto-optimal** trade-off for the *Cargo Ship* case: balancing
1) the ship’s center of gravity (longitudinal + latitudinal) and 2) the ease of unloading (minimizing blocking), under basic loading constraints.

It implements a genetic algorithm to evolve container loading/unloading plans and plots the resulting Pareto region.

---

## Quick start

1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Provide example data**
   The script expects two NumPy arrays saved as `.npy` files:
   - `destinations10.npy` – integers in `{0, 1, 2}` for destination harbors (Hamburg, Aarhus, Copenhagen).
   - `weights10.npy` – positive container weights (tons), shape `(8, 3, 4)`.

   You can quickly **generate demo data** in a Python shell:
   ```python
   import numpy as np
   bays, tiers, rows = 8, 3, 4

   # destinations: 0=Hamburg, 1=Aarhus, 2=Copenhagen
   np.save('destinations10.npy', np.random.randint(0, 3, size=(bays, tiers, rows)))

   # weights: log-normal-ish distribution, allow a few empty cells (weight 0) if desired
   weights = np.random.lognormal(mean=2.5, sigma=0.5, size=(bays, tiers, rows))
   # Example: make 1–3 random empty slots
   for _ in range(np.random.randint(1, 4)):
       i, j, k = np.random.randint(0, bays), np.random.randint(0, tiers), np.random.randint(0, rows)
       weights[i, j, k] = 0.0
   np.save('weights10.npy', weights)
   ```

4. **Run**
   ```bash
   python cargo_ship_problem.py
   ```
   You’ll see:
   - Console logs with GA progress and fitness values.
   - A Matplotlib scatter plot comparing a **random population** with the **Pareto region** found by the GA.

---

## How it works (short)

- **Objectives**
  - *Longitudinal center of gravity* distance to midship (minimize).
  - *Latitudinal center of gravity* distance to center line (minimize).

- **Constraints**
  - **Unloading**: containers destined for earlier harbors should not be blocked by containers for later harbors (counted as violations).
  - **Loading**: no container placed on top of an empty slot; avoid placing a container that is heavier than the one below by more than `δw` (default `20`). Any violation invalidates a plan.

- **Fitness**
  - If loading constraints are violated ⇒ fitness = `∞` (discard).
  - Otherwise:
    - `unloading_fitness = (unloading_violations / number_of_containers)` (minimize)
    - `grav_fitness = sqrt(longitudinal^2 + latitudinal^2)` (minimize)

- **Genetic algorithm**
  - Population `μ` (default `20`) and offspring `λ` (default `40`), with a **budget** (default `5000` evaluations).
  - Recombination types available (see constants in `genetic_algorithm.py`):
    - `FULL_RECOMBINATION = 0`
    - `SINGLE_RECOMBINATION = 1`
    - `FULL_AXIS_RECOMBINATION = 2`
    - `SINGLE_AXIS_RECOMBINATION = 3` *(default in `cargo_ship_problem.py`)*
  - Non-dominated (Pareto) solutions are identified and plotted after the run.

---

## Tunable parameters

Edit the variables near the bottom of `cargo_ship_problem.py`:

- Ship layout: `bays = 8`, `tiers = 3`, `rows = 4` (fixed by the case but can be experimented with).
- Weight threshold: `delta_w = 20` (heavier-than-below constraint).
- GA settings: `mu_`, `lambda_`, `budget`, `recomb_type`.

---

## Notes & tips

- If you prefer to **not** depend on the example `.npy` data files, replace the `np.load(...)` lines with the commented-out random initializers provided in the script.
- This is a simplified model aimed at demonstrating multi-objective optimization and Pareto front approximation for the case study; it is **not** a full stowage planning system.
- Tested with Python 3.10+.