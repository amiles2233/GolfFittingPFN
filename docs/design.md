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
per stage in `src/golfpfn/sim/`. Stage interfaces are documented here when implemented.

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
