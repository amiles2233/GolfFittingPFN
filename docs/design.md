# Design

Decisions and modelling assumptions agreed at planning (2026-12-21). Sections marked with a phase
number are filled in when that phase lands.

## Locked decisions

| Topic | Decision |
|---|---|
| Club scope | Driver + irons, one impact model parameterized by head properties, validated at driver and 7-iron. No wedges, no turf interaction. |
| PFN output | Univariate binned predictive per target for a new shot with club B: carry, total, lateral, per-shot SG. E[SG] drives recommendations. |
| SG proxy | Config-driven template holes plus a smooth expected-strokes function of distance and lie. |
| Posterior reference | Two prior tiers (below). |
| Compute | One Mac: M3 Pro, 12 cores, 36 GB. Simulator on CPU, training on MPS. |
| Context | Multi-club capable. Every row carries its club spec. Mostly single-club tasks, about 20% with two clubs. |
| Licensing | Research only. TabPFN is an optional comparison arm behind an extra. |
| Cadence | Stop at every phase gate. |

## Modelling assumptions

These are choices about the inference problem, not physical claims.

1. **The prediction target is the true shot outcome, not the monitor's reading.** Context rows are
   noisy measurements; query targets are noise-free simulator outcomes. Configurable.
2. **Population hyperparameters are fixed and known.** Each task is one golfer, so the PyMC model
   has golfer-level and shot-level latents under a fixed population prior. Learning population
   parameters needs multi-golfer real data.
3. **Single-club contexts do not identify adaptation coefficients.** Club-B predictions are
   prior-driven in those dimensions. Evaluation is stratified by spec distance |B − A| and by
   one-club vs. two-club contexts.
4. **Iron utility is proximity to a target at the golfer's own mean carry with that club.**
   Distance credit is a separate, configurable term.
5. **Standard conditions.** Sea level, no wind, fixed temperature, one ball model with small
   nuisance variation, golfers normalized to right-handed.
6. **PFN calibration is an average-over-the-prior property.** Per-task correctness is tested only
   where a reference posterior exists (Tier S).

## Prior tiers

**Tier S (simplified).** Surrogate flight, smooth impact model, Gaussian shot-to-shot variation,
linear adaptation, one monitor class with known noise. NUTS-tractable. PyMC and one PFN share
exactly this generative model, so their predictive distributions are directly comparable. The
forward functions are written once, backend-agnostic (torch and PyTensor), with an equivalence
test.

**Tier F (full).** The whole simulator. No MCMC reference; the PFN is checked by
simulation-based calibration on held-out prior draws.

## Simulator stages (Phase 1)

golfer → delivery (with club spec and adaptation) → impact → flight → measurement. One module
per stage in `src/golfpfn/sim/`. Tensors are (golfer, shot), float64, SI.

| Stage | Entry point | In → out |
|---|---|---|
| Golfer | `Population.sample(n, generator, handicap=, female=)` | priors → `Golfers` (traits, adaptation coefficients, shot covariance) |
| Club | `load_catalogue()` | `clubs.yaml` → `ClubSpec` per slot; `with_()` makes a candidate, one per golfer if wanted |
| Delivery | `deliver(golfers, club, reference, iron7, n_shots, generator)` | golfer and spec → `Delivery` |
| Impact | `impact(delivery, club, params)` | `Delivery` → `Launch` |
| Flight | `fly(launch, params)` | `Launch` → `Flight` (carry, total, lateral, apex, landing angle) |
| Measurement | `Monitor.measure` | true shot → `Readings(values, mask)` |
| Pipeline | `Simulator.swing`, `Simulator.measure` | composes the above |

**Frame.** x to the target, y left, z up. Public angles and lateral are positive to the right.

**Impact is a rigid-body collision**, not the semi-empirical model first planned. One 3×3 linear
solve per shot gives ball speed loss off centre, the face/path share of start direction, spin and
gear effect from the same few constants. It leaves fewer free coefficients to source.

**Adaptation** acts on the difference between the candidate and the golfer's reference spec for
that slot, so an unchanged club changes nothing.

**Calibration** (`scripts/calibrate_physics.py`). Fitted: three aerodynamic extension terms (PGA
trajectories); a normal and a tangential restitution per head type and a factor on iron head
inertia (men's rows, including R22-01 6-irons); driver strike height per group (its own spin rate,
women's groups included); turf tilt (one PGA run-out). Held out: LPGA trajectories, women's ball
speed and launch with driver and 6-iron, Yang 2024 7-irons, Arccos distances.
`scripts/phase1_gate.py` prints the comparison.

**Iron ball speed.** Yang 2024 averages each golfer's best 2 of 5 shots, so compare it only with
the same selection. R22-01 averages every shot. Before the inertia factor, the model matched R22-01
on average only because the assumed strike scatter was too small: with the measured scatter it was
0.03 to 0.12 low in smash factor for men and up to 0.18 low for women.

**Known gaps after Phase 1**
- Low-handicap 7-irons: smash 1.40 vs 1.44 in Yang 2024 (n = 10), like for like. R22-01 does not
  show this gap.
- Club speed is too high for women above about a 9 handicap: 6-iron 68 vs 57 mph (category 3) and
  68 vs 53 (category 4) in R22-01, and similar with driver. The TrackMan anchors stop at 15 for
  women and 20 for men, and their golfers are faster than R22-01's.
- Drives by men above a 20 handicap run about 25 yd longer than Arccos.
- High-handicap iron launch sits between two sources that disagree: 6-iron 15 deg vs 12 in R22-01,
  7-iron 17.5 vs 18.7 in Yang 2024.
- Turf tilt that fits a tour drive makes well-struck 7-irons stop about 3 yd shorter than Yang 2024.

## Utility, surrogate, task layout (Phase 2)

To be written.

## Token layout and heads (Phase 4)

Tokens are shots. Context token: club spec, monitor class, observed channels, missingness mask.
Query token: candidate club spec. Queries attend to context only. One binned head per target, bin
borders from prior quantiles, trained by NLL. Details when implemented.

## Evaluation (Phase 5)

- Calibration: PIT histograms and central-interval coverage against simulated truth, per target.
- CRPS: PFN and PyMC each against truth, plus the Cramér distance between the two predictive
  CDFs per task on Tier S.
- Regret: K candidate specs per test golfer; true E[SG] by large-N Monte Carlo from true latents
  with its standard error, so near-ties are not counted as errors. Baselines: keep club A,
  population-optimal spec, PyMC pick (Tier S), oracle.
- Shift: train on the base prior; test on shifted population, shifted adaptation coefficients,
  shifted physics, and an unseen noise level.

## Phases

| Phase | Scope | Gate |
|---|---|---|
| 0 | Scaffold | `uv sync` and `pytest` pass |
| 1 | Simulator, assumptions ledger, physics sanity tests | Simulated vs. published table for tour and amateur driver and 7-iron; list of `guess` assumptions |
| 2 | SG utility, flight surrogate, task generator, ingestion schema | Prior predictive plots, generator throughput, surrogate error bound |
| 3 | PyMC reference on Tier S | SBC rank histograms, recovery plots, per-task runtime |
| 4 | PFN on Tier S, then Tier F | Learning curves; NLL vs. no-context and club-A-unchanged baselines |
| 5 | Evaluation suite | One generated report per run |
| 6 | TabPFN license read, feasibility spike | Go or no-go |
