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
   Distance credit is a separate, configurable term (`iron_credit` in an experiment, A-141). No
   network trained up to 2026-12-30 has it.
5. **Standard conditions.** Sea level, no wind, fixed temperature, one ball model with small
   nuisance variation, golfers normalized to right-handed.
6. **PFN calibration is an average-over-the-prior property.** Per-task correctness is tested only
   where a reference posterior exists (Tier S).

## Prior tiers

**Tier S (simplified).** Surrogate flight, smooth impact model (no mishits), Gaussian
shot-to-shot variation, linear adaptation, one monitor class with known noise, and a Gaussian
golfer population (A-094; Phase 3, below). NUTS-tractable. PyMC and one PFN share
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

**Golfers: skills first** (`sim/skill.py`). Club speed, contact scatter and control scatter
(face and path) are separate traits, and handicap is a result of them plus the rest of the game.
General ability makes all three worsen together with handicap. At a given handicap they trade off:
a fast 20 handicap tends to be wild, a straight one short. We configure the trait averages by
handicap and the covariance among golfers of equal handicap, and solve for the weights. The first
is fitted to R22-01; the second is a guess (A-081) and a target for the Phase 5 shift tests.
`scripts/calibrate_population.py` fits men's pooled spreads and holds out women's; for direction it
fits both sexes, and holds out everyone's lateral spread in yards. Run it before `calibrate_physics.py`.

**Mishits.** Not a separate mode: they are the tails of the strike distribution. Low on the face
meets the leading edge (thin, then topped); high on an iron's face means the turf came first (fat),
which costs speed after the monitor has read the club. `scripts/calibrate_outcomes.py` fits where
fat starts and what it costs to a study of 5-irons from turf ("Iron strikes and fat shots" below),
and the turf to R22-01's men. R22-01's spread of 6-iron carry and ball speed, and its smash factors, are
holdouts. Run it last, and repeat all three until they settle.

**Calibration** (`scripts/calibrate_physics.py`). Fitted: five aerodynamic extension terms (PGA
trajectories and, since 2026-12-26, the mean carry of 33 Shanghai golfers; three terms and PGA only before); a normal and a tangential restitution per head type and a factor on iron head
inertia (men's rows, including R22-01 6-irons, with TrackMan's tour men striking irons where R22-01's do); driver strike height per group (its own spin rate,
women's groups included). Held out: LPGA trajectories, women's ball
speed and launch with driver and 6-iron, Yang 2024 7-irons, Arccos distances.
`scripts/phase1_gate.py` prints the comparison.

**Iron ball speed.** Yang 2024 averages each golfer's best 2 of 5 shots, so compare it only with
the same selection. R22-01 averages every shot. Before the inertia factor, the model matched R22-01
on average only because the assumed strike scatter was too small: with the measured scatter it was
0.03 to 0.12 low in smash factor for men and up to 0.18 low for women.

**Known gaps after Phase 1**
- Weakest men's 6-irons still vary too little: carry sd 37 vs 48 yd. Lateral sd was 12 vs 18 and is
  now 14 ("Iron spread" below).
- Weakest women's 6-irons, given their measured delivery, launch at 11.2 deg vs 14.3: we top more of
  their low strikes than were seen.
- Good players' 6-iron smash is about 0.03 high.
- Men's drives run 26 vs 19 yd in category 1 and 31 vs 22 in category 4. Other groups are within 8.
- Women's drives are 30-45 yd shorter than Arccos. Arccos and R22-01 disagree by about 40 yd at the
  same handicap, and we follow R22-01.
- Carry varies too much among category 1 men with driver: sd 36 vs 23 yd. One spread of club speed
  and loft serves all handicaps, and it is too wide for good players.
- Driver spin axis varies too much for men (about 1.4 times) and too little for women (0.6).
- Low-handicap 7-irons: smash 1.40 vs 1.44 in Yang 2024 (n = 10), like for like. R22-01 does not
  show this gap. Those golfers also swing faster than ours, so carry is 30-40 yd short of theirs.
- Iron gaps. Impact was fitted to one iron until the Phase 2 gate; it is now fitted to the PGA
  4-iron to 9-iron (A-093, `tests/physics/test_iron_set.py`). From published club speed and attack
  angle, the 4-iron to 9-iron carry gap is 52 yd against 57 (48 before). The rest is in flight: with
  the published launch conditions themselves the long irons carry 4-5 yd short. Carry per degree
  of loft falls with swing speed, about 2 yd at tour 7-iron speed, 1 yd at 80 mph and none at 65
  mph, as the physics says it should (slower swings want more launch). So amateur gaps are
  narrower than tour gaps: 5-7 yd per iron for a scratch man in the prior. No verified amateur
  data cover more than one iron, so the slow end is untested; crossover data would test it.
- High-handicap iron launch sits between two sources that disagree: 6-iron 15 deg vs 12 in R22-01,
  7-iron 17.5 vs 18.7 in Yang 2024.

## Utility, surrogate, task layout (Phase 2)

**Strokes gained.** A shot's value is E(start) - E(finish) - 1, with E the PGA TOUR expected
strokes by distance and lie (Broadie 2012, Table B.1; A-087) and, on the green, his putting model
(A-088). Off the green E is linear between the table's rows and held flat outside 10-600 yd.
Lies are fairway, rough or recovery by distance from the line or the pin; sand never occurs.
- Driver (A-089): a straight hole of length m x (the golfer's average total with club A), m drawn
  per task from {1.45, 1.65, 2.05}. Every candidate plays the same hole, so extra length counts.
- Irons (A-090): an approach from the fairway to a pin at the golfer's average total with the
  club being scored. The start value is taken at club A's average, so length earns nothing;
  `iron_distance_credit: 1` changes that. Only dispersion and the lies it causes count.
- Aim (A-091): the golfer aims so that the scored club's average finish lands on the line.
The averages behind the layout come from `reference_shots` extra true shots per club, which also
give `expected_sg` (Monte Carlo standard error about 0.5/sqrt(64) = 0.06 strokes). Evaluation in
Phase 5 will need many more shots per golfer to rank candidates whose difference is smaller than
that.

**Flight emulator.** `sim/surrogate.py`: an MLP (4 hidden layers of 128, SiLU) from ball speed,
launch angle, spin rate and |spin-axis tilt| to carry, total and their offlines in the launch
direction's frame. Offlines take the sign of the tilt, and azimuth is a rotation, so the network
needs neither. Domain: 15-85 m/s, 1-40 deg, 500-11000 rpm, tilt within 45 deg; about 98% of the
prior's shots fall inside it. The weights in `artifacts/flight_surrogate.pt` record a hash of the
flight physics configs and refuse to load if those change; `scripts/fit_surrogate.py` refits
them in about two minutes. Tilt is now measured about the direction of travel (the monitor
convention), not about the horizontal.

**Tiers.** `configs/tasks/tier_*.yaml`. Tier F: the full simulator, flight by the emulator inside
its domain and the ODE outside it, three monitor classes. Tier S: no mishits (no edge contact, no
fat strikes), the emulator everywhere with its inputs clamped to the domain, the camera monitor
only. Delivery and impact are shared with Tier F. Phase 3 made the Tier S golfers Gaussian (below).

**Tasks.** `tasks/generator.py`, one golfer per task, shards seeded by `make_generator(seed,
shard)`. Club A is the reference for the slot with each spec field perturbed with probability
0.3; candidates are perturbations of club A with probability 0.4 per field (A-092), and the first
query is club A itself. Context: 10-25 measured shots on one monitor; in a fifth of tasks the
last third are with a second club. Rows are spec (8, the club number first since Phase 3),
monitor one-hot (3), readings (14) and
their mask (14), in SI, unstandardized (`tasks/encoding.py`). Queries: each candidate's spec, with
true carry, total, offline, total offline and strokes gained for 16 fresh shots. Runs go to
`runs/<experiment>-seed<seed>/` with a copy of `configs/`, the git SHA and the physics and
emulator hashes.

**Real data.** `ingest/schema.py` defines a Session: one golfer, one monitor, any number of clubs
with partial specs (the rest from the catalogue), shots in SI, mirrored to right-handed. It
encodes to exactly the generator's rows (tested by a round trip). `ingest/csv_mapping.py` reads
any one-header CSV through a mapping file of columns, units, signs and L/R markers.
`ingest/crossover.py` turns many-golfer, many-club data into (context club, query club) pairs whose
targets are measured rather than true.

`ingest/shots_history.py` (added 2026-12-24) reads the "ShotsHistory" practice export, one section
per club, through `configs/ingest/shots_history.yaml`, written from four real exports (A-100). It
skips wedges, hybrids and fairway woods and stops on a label it does not know. A notes file beside
the exports, in git-ignored `data/`, holds what the export cannot say: the monitor class (bays have
different devices; `ball_only` if unknown), club specs, channels not to trust, and partial swings by
shot number. Partial swings stay in the Session, flagged, but `encode`
and `fitting_pairs` leave them out, since the simulator has none; mishits stay in. These are
one golfer's practice sessions with one version of each club, so they can test ingestion, the
monitor model and same-club predictions, not the choice of a club.

## Reference posterior (Phase 3)

**Tier S golfers** (`sim/tier_s.py`, A-094). The full population is a men/women mixture with
skewed handicap maps and a random part of each golfer's shot correlation (98 normals); under NUTS
that gives a bimodal speed prior and many extra latents. Tier S replaces it, per kind of club, with
a 9-dim Gaussian golfer vector (log club speed, attack, path, face, loft, strike toe and height
with the reference club, log contact and face-and-path scatter scales) with the full population's
mean and covariance from 200,000 seeded draws, plus the structured shot correlation and the full
lie-error and adaptation priors. Tier S prior predictive is close to Tier F's (carry medians within
10 yd per club, Tier S slightly shorter). Tier S tasks have no handicap (NaN).

**Club number** (A-095). Context and query rows now start with the club number (1 for the driver,
4-9 for irons). Without it the exact posterior would have to average over which iron is in hand.

**Model** (`models/bayes/tier_s.py`). Latents: golfer vector, lie error, 20 adaptation
coefficients, and every context shot's delivery (k x 7, centred; speed as a log). Likelihood: the
12 camera channels other than carry and lateral (which the camera computes from its own readings),
each channel's per-session offset integrated out analytically. Mean delivery, readings and their
density are written once against `golfpfn.backend` and run on torch and PyTensor; `impact` was
refactored the same way, bit-identical on torch. Tests: torch path = simulator, PyTensor = torch
(1e-11), assembled PyMC density = independent scipy sum of its parts.

**Sampling.** nutpie, numba backend, compiled once per shot count (10-25; about 20 s each) and
reused across tasks with new data. Each task starts from its readings, jittered per chain, because
nutpie fixes initial points at compile time (starting from placeholder data diverged on every
transition). The low-rank mass matrix is needed: lie error tilts every shot's face, so it is
correlated with all shots, and a diagonal mass matrix mixed it more than ten times slower. 4 chains of
500 draws after 500 tuning.

**Predictive.** Posterior draws are rebuilt into golfers and run through the generator's own query
simulation (`Generator.queries`), hole layout included, so the reference predicts exactly the
targets a PFN is trained on.

**Gate** (`scripts/fit_reference.py`, `scripts/phase3_gate.py`; 256 tasks, 14 min with 3 processes
of 4 chains; runs/phase3_sbc-seed20261222/gate.txt and plots/):
- Runtime: sampling median 8 s per task (90% 16 s, max 25 s); predictive 0.08 s.
- Convergence: divergences in 1 task (107; an extreme 67 mph driver with strikes from -34 to +25
  mm; a longer warmup at target acceptance 0.95 cuts them to 28, not to zero). Worst R-hat over all
  ~210 variables per task: median 1.0099, max 1.017; 120 tasks are above 1.01 somewhere. Worst bulk
  ESS 1,141 of 2,000; worst tail ESS 245 (the divergent task), next 794.
- SBC, ranks among 99 thinned draws: no test of 50 (30 latents, 16 golfer averages, 4 expected
  SG) below the Bonferroni threshold; smallest p 0.012. Central-90% coverage 0.89-0.90. Predictive
  PIT of query shots within 0.009 of 0.10 per tenth for every target.
- Recovery: club speed, attack, path, face and loft are recovered to 5-25% of their prior sd;
  strike location and scatter scales to 30-46%; lie error to 80%; adaptation coefficients not at
  all (single club contexts, and second clubs too close to tell).
- Candidate gains: the posterior mean expected-SG gain over club A has sd 0.022 against 0.066 for
  the true gain (which includes reference-shot noise), correlation 0.20. Most of what separates
  candidates is the adaptation coefficients, which the context does not identify. Superseded in
  Phase 5: the 64-shot `expected_sg` used here as the truth is off from each candidate's true value
  by sd 0.05-0.08 strokes, larger than the real differences between candidates, so this
  correlation mostly measures noise. See "Evaluation (Phase 5)".

## The PFN (Phase 4)

**Tokens and attention** (`models/pfn/transformer.py`, `configs/model/pfn_small.yaml`). One token
per context shot (club spec, monitor one-hot, readings, missingness mask) and one per candidate club
(its spec, and its spec minus club A's). Context tokens attend to the real context; a candidate
attends to the context and itself, never to other candidates, so its prediction does not depend on
which others are asked about. No positional encoding: the context is a set. Padded rows are
invisible. Inputs are standardized inside the model with means and sds from a prior sample, so a
checkpoint takes raw SI task tensors. 6 pre-norm layers, d = 256, 8 heads, 4.8M parameters. Tests:
context order and padding do not change the output; candidates are independent.

**Heads** (`models/pfn/bars.py`). One binned distribution per target over a fresh shot with the
candidate: 128 logits, borders at quantiles of 16,384 prior tasks' targets, uniform inner bins and
half-normal outer tails so the support is the whole line. A value the prior puts mass on exactly
(Tier F's topped shots: carry and lateral exactly 0, 1.2% of shots) gets its own logit; densities
are then with respect to Lebesgue measure plus a point mass, the same for every method scored, and
PIT is randomized at the atom. Loss: mean NLL of every query shot's true outcomes.

**Training** (`models/pfn/train.py`, `scripts/train_pfn.py`). Tasks are drawn fresh from the tier's
prior in worker processes, one shard of 64 tasks per step; validation (4,096 tasks) and the prior
sample are separate seeded streams. AdamW 3e-4, 1,000 warm-up steps, cosine to 10%, 30,000 steps.
Tier S trains in 14 min (28 ms per step); Tier F in 60 min, limited by task simulation (9 workers).

**Baselines.** No context: the same network trained with every shot hidden, so it predicts from
the candidate's and club A's specs alone. Club A unchanged: the PFN's own prediction for club A
used for every candidate, which isolates what the network does with a change of club.

**Gate** (`scripts/phase4_gate.py`; runs/phase4_gate/gate.txt and plots). NLL per query shot per
target, held-out tasks, candidates other than club A:

| | Tier S | Tier F |
|---|---|---|
| PFN | 2.857 | 2.921 |
| club A unchanged | 2.886 | 2.946 |
| no context | 3.664 | 3.683 |

- Both curves still fall at 30,000 steps (Tier F's best is its last), so both are undertrained.
- Context is worth about 0.8 nats per target. The gain over club A unchanged is 0.025-0.03 nats,
  most of it in carry and total (0.04-0.05); lateral gains about 0.02 and SG 0.006.
- A two-club context does not help predict other candidates more than a one-club context.
- PIT of query shots is within 0.007 of 0.10 per tenth for every target on both tiers, except
  Tier F carry's and total's top tenth (0.093, 0.094: the predicted upper tail is a little wide).
- Against the exact reference on the 256 Phase 3 tasks: NLL 2.854 (PFN) vs 2.858 (reference, binned
  on the same bins from 99 draws x 64 shots per candidate, which costs it a little). Predicted mean
  carry differs by sd 1.85 yd (mean -0.02), against a posterior sd of the mean carry of about 3 yd.
  Expected SG differs by sd 0.022 per shot, mostly a per-task offset shared by all candidates: the
  gain over club A correlates 0.85 with the reference's. The best candidate agrees in 65% of tasks,
  many of them near ties.

## Evaluation (Phase 5)

**Truth** (`tasks/generator.py`, `Experiment.truth_shots`). Evaluation sets carry each candidate's
expected strokes gained for the golfer, from 4096 shots per candidate drawn from a second generator
seeded from the shard generator's state, so the rest of the task is bitwise the same as without
them. The shots reuse the same random draws for every candidate (common random numbers): each
average is still unbiased, and the standard error of a difference between two candidates drops to
about 0.001 strokes, against a true spread of candidate gains of 0.037 (Tier S) and 0.048 (Tier F).
The truth lays the hole out from these shots' own averages (A-096): the 64 reference shots the
training targets use put each candidate's pin and aim off by its own sampling noise, which moved a
candidate's 64-shot `expected_sg` from its true value by sd 0.05-0.08 strokes.

**Scores** (`eval/scores.py`). CRPS of the binned predictive, exact on a grid where its CDF is
linear (refined in the half-normal tails), and of a sample by sorting. The Cramér distance between
the PFN's predictive and the reference posterior's sample is mean CRPS over the sample minus the
sample's spread; the sample's own noise inflates it by the integrated variance of its ECDF, which
two halves of the posterior draws estimate and which is subtracted. PIT is randomized at an atom.
Tests check each against brute-force integration and a closed-form Gaussian.

**Regret** (`eval/regret.py`). Per task, true expected SG of the best of the four candidates minus
that of the pick. Rules: the PFN (highest predicted mean SG), keep club A, the no-context network
(the best club for the population given only the specs), a random candidate and, on the 256 Phase 3
tasks, the exact reference posterior, with its expected SG from its predictive (the training
targets' 64-shot layout) and from the ideal layout. Differences between rules are paired over
tasks. A task is clear when its best candidate leads the next by more than 2 Monte Carlo SE (82-89%
of tasks).

**Prior shift** (`eval/shift.py`, `configs/shifts/`). The simulator is run on a temporary copy of
the configs with a few edits; the PFN is not retrained. Shifts: golfers 8 handicap strokes weaker;
every adaptation coefficient's mean up one prior sd; every adaptation sd doubled; face restitution
0.02 lower; every monitor error doubled. The sizes are judgment calls.

**Gate** (`scripts/phase5_gate.py`; one report per set in runs/phase5_gate/<set>/report.md, summary
in runs/phase5_gate/gate.txt). The 100,000-step checkpoints (`phase4_tier_*-long`), 4096 held-out
tasks per set. Regret in strokes per shot (SE about 0.0005); "captured" is the PFN's share of the
best available gain over club A.

| Set | Regret PFN | keep club A | best for population | captured | 80% coverage carry / SG |
|---|---|---|---|---|---|
| S base | 0.0125 | 0.0237 | 0.0154 | 47% | 0.801 / 0.804 |
| F base | 0.0150 | 0.0283 | 0.0187 | 47% | 0.807 / 0.800 |
| F weaker golfers | 0.0166 | 0.0312 | 0.0203 | 47% | 0.801 / 0.798 |
| F adaptation offset | 0.0167 | 0.0399 | 0.0239 | 58% | 0.792 / 0.798 |
| F adaptation wide | 0.0373 | 0.0476 | 0.0420 | 21% | 0.771 / 0.794 |
| F lower restitution | 0.0149 | 0.0280 | 0.0185 | 47% | 0.816 / 0.802 |
| F noisy monitors | 0.0149 | 0.0283 | 0.0187 | 47% | 0.844 / 0.806 |

Tier S's shifts move the same way (runs/phase5_gate/gate.txt).

- Calibration holds on the base prior: 50/80/95% coverage within 0.008 of nominal for every target,
  and 80% coverage within 0.015 in every stratum (club kind, context size, one or two clubs,
  monitor, sex), except Tier F golfers under handicap 5 (0.81-0.83: intervals a little wide) and
  over 25 (lateral 0.79).
- The PFN beats the best-for-population pick by 0.0029 (S) and 0.0037 (F) strokes per shot, paired
  SE 0.0005. For drivers the specs alone gain nothing over keeping club A; the session gives the
  PFN 34% of the available gain. For irons the specs give 41-45% and the session adds 5-9 points.
- Against the exact posterior (256 tasks): regret 0.0138 (PFN), 0.0127 (reference posterior),
  0.0121 (reference, ideal layout); the reference is ahead by 0.0011 (paired SE 0.0009). Even exact
  inference captures under half the available gain: the session does not identify how the golfer
  adapts to a new club. Cramér distance to the reference predictive, noise-corrected: carry 0.05 yd
  for the PFN, 0.23 for club A unchanged, 16.9 for no context.
- Shifts: wider adaptation than the prior allows is the one that hurts, doubling regret and
  dropping carry coverage to 0.77, because the gains it creates are in the part the session cannot
  see. Noisier monitors widen the PFN's intervals (it reads monitor error as shot scatter) without
  changing its picks. Weaker golfers and lower restitution leave calibration and regret near base.
- The predicted gain over club A is shrunk: sd 0.021-0.024 against a true 0.037-0.048, correlation
  0.49-0.52. That is what a posterior mean should do when most of the gain is unidentified.

## TabPFN comparison (Phase 6)

**Question.** Given the same simulator, does the purpose-built PFN do better than a general tabular
foundation model, TabPFN, that learns from the simulator's sessions in context? Licenses:
`docs/tabpfn_license.md`. TabPFN is optional (`tabpfn` and `tabpfn-client` dependency groups, which
conflict and use separate environments); `tests/test_optional_deps.py` checks golfpfn never imports
it.

**Encoding** (`scripts/phase6_tabpfn.py`). TabPFN predicts one target from a row of features, so a
session is summarized by hand: club A's spec; the mean and sd of each monitor channel over the club
A shots; the shot count; the monitor; the second club's spec change and channel means when there is
one; and the candidate's spec change against club A (68 columns, NaN where absent). A single
session gives TabPFN nothing to learn from (its rows share one spec), so its training table is
simulated sessions from the tier's prior, one row per session (a random candidate and one of its
query shots as the target), from `configs/experiments/phase6_tabpfn_{s,f}.yaml` (300,032 sessions
per tier; a run with n rows uses the first n). One regressor per target, 8 estimators. Its full
output (bin borders and logits) converts exactly into `Bars` (mean within 2e-5, NLL within 2e-6 for
v2; mean within 1 mm and matching medians for the API's v4), so it is scored exactly as the PFN is,
on the same held-out Phase 5 tasks: CRPS, NLL, coverage, and regret of the candidate with the
highest predicted mean SG. NLL is comparable on Tier S only (Tier F's topped shots are a point mass
the PFN models and TabPFN does not).

**Models.** TabPFN-v2 and TabPFN-3.5 locally on MPS (weights in the user's cache, never in the
repository); TabPFN-4 through Prior Labs' API (API-only at release, 2026-12-02), which uploads the
tables and charges tokens per prediction (free server quotes, checked before every run; 10,000
sessions cost about 14,000-18,000 tokens per target, 100,000 about 71,000-84,000, 300,000 about
424,000-456,000). TabPFN-3.5 at 100,000 sessions ran out of GPU memory and was dropped once TabPFN-4
was available.

**Gate** (`scripts/phase6_gate.py`, runs/phase6_gate/gate.txt). Share of the best gain over club A;
gap = regret minus the PFN's, strokes per shot, paired SE. TabPFN-4 on all 4096 Phase 5 tasks per
tier (where the PFN's regret, 0.0125 and 0.0150, reproduces Phase 5); the screening runs of v2 and
3.5 on the first 1024 (PFN 44% / 46% there). The PFN's checkpoints are `best.pt` of the 100,000-step
runs, saved at step 97,000 (S) and 96,000 (F); every step is a new shard of 64 simulated sessions, so
the PFN had seen 6.21M (S) and 6.14M (F) sessions, 62 times TabPFN-4's largest table.

| Model | Sessions | Tasks | Share S / F | Gap S | Gap F | CRPS carry S / F (yd) |
|---|---|---|---|---|---|---|
| PFN (`phase4_tier_*-long/best.pt`) | 6.2M / 6.1M in training | 4096 | 47% / 47% | | | 6.78 / 8.82 |
| TabPFN-4 | 100,000 | 4096 | 43% / 41% | +0.0009 (0.0003) | +0.0018 (0.0005) | 6.76 / 8.79 |
| TabPFN-4 | 10,000 | 4096 | 31% / 36% | +0.0039 (0.0005) | +0.0031 (0.0005) | 6.80 / 8.85 |
| TabPFN-3.5 | 10,000 | 1024 | 24% / 26% | +0.0046 (0.0009) | +0.0053 (0.0013) | 6.92 / 8.91 |
| TabPFN-v2 | 10,000 | 1024 | 18% / 19% | +0.0060 (0.0010) | +0.0073 (0.0014) | 6.95 / 9.06 |
| Specs only (no-context network) | | 4096 | 35% / 34% | +0.0029 (0.0004) | +0.0037 (0.0005) | 25.26 / 25.11 |

- Shot predictions are a tie: TabPFN-4 is within 0.5% of the PFN's CRPS (slightly better with
  100,000 sessions) and its coverage is nominal. Earlier versions are within 2-3%; v2 is slightly
  overconfident (80% coverage 0.77).
- Club choice separates them. TabPFN improves with each version and with more sessions, and with
  100,000 sessions TabPFN-4 passes the specs-only rule, but the PFN still leads by 0.0009 (S, 3 SE)
  and 0.0018 (F, 3.6 SE) strokes per shot. Whether more sessions would close it is open: the
  300,000-session rung (4.6M tokens) was not run.
- The deficit is mostly data, not generality: ten times the sessions took TabPFN-4 from 31-36% to
  41-43%. The encoding also handicaps it: one candidate and one shot per session, where the PFN
  trains on all four candidates with 16 shots each, and hand-picked summaries where the PFN reads
  every swing. Tokens spent on Phase 6: about 1.9M, all simulated data.

**Decision.** Go as a comparison arm: TabPFN is a strong, independent check that the PFN's
inference is sound, on Tier F too, where no exact reference exists. No-go as a replacement. Even
at equal accuracy the PFN has learned the simulator once, in its weights, and answers from a
golfer's swings alone in one local forward pass; TabPFN-4 has to re-read its uploaded 100,000-session
table for every request, unless it is cached (tokens, uploads, API terms and a hosted model that can change), and TabPFN-3.5's
license is non-commercial and forbids using its outputs to train a competing model. The value is in
the simulator, the framing and the evaluation; the custom network is how that value is delivered
cheaply.

## Session size (after Phase 6)

**Question.** Phase 5 found that even exact inference captures under half of the available gain
from a 10-25 shot session with club A. How does that share grow with the session, and which
design buys it fastest? `scripts/session_size.py` with `configs/experiments/session_size.yaml`
(code in `src/golfpfn/eval/session_size.py`).

**Setup.** The 256 Phase 5 reference golfers (Tier S), each rebuilt exactly from its true latent
vector, with its own candidates and the Phase 5 truth (A-096). Only the session changes: every
golfer hits every design, so designs are compared golfer by golfer (paired differences). The
exact Tier S posterior (as Phase 3: 4 chains, 500 tune, 500 draws, low-rank mass matrix) is
fitted to each session and picks by the Phase 5 "ideal layout" rule. Designs:
- `A<n>`: n shots with club A;
- `A10+cand<n>`: 10 with club A, then n with each of the 3 other candidates;
- `A25+probe25`: 25 with club A, then 25 with a probe club that is not a candidate: club A with
  every perturbed field moved by twice its candidate-change sd and the flex one step (A-097).

The plain-average baseline picks from the same sessions (regenerated from their seeds) by each
club's own average strokes gained, the shots scored where they finished, with no monitor error
(generous to it) and the layout rule of the truth.

| Design | Shots | Share of best gain | Picks the best | Regret minus A25 (SE) | Plain average | Clean fits |
|---|---|---|---|---|---|---|
| Phase 3 sessions (check) | 10-25 | 47% | 47% | -0.0006 (0.0008) | | 256 |
| A10 | 10 | 45% | 46% | -0.0002 (0.0007) | | 256 |
| A25 | 25 | 45% | 48% | 0 | | 256 |
| A50 | 50 | 48% | 48% | -0.0007 (0.0008) | | 68 |
| A100 | 100 | 49% | 49% | -0.0011 (0.0006) | | 29 |
| A25+probe25 | 50 | 72% | 61% | -0.0062 (0.0014) | | 66 |
| A10+cand5 | 25 | 70% | 62% | -0.0058 (0.0013) | 20% | 256 |
| A10+cand10 | 40 | 77% | 65% | -0.0073 (0.0015) | 24% | 146 |
| A10+cand20 | 70 | 76% | 64% | -0.0072 (0.0015) | 40% | 42 |

Keep club A: regret 0.0228, the whole best available gain. "Clean fits": no divergences and R-hat
below 1.05 on every variable. Posterior minus plain average, same sessions: -0.0114 (0.0020),
-0.0119 (0.0018), -0.0081 (0.0015) for 5, 10 and 20 shots per candidate.

**Findings.**
1. *Club A alone levels off near half the gain.* A10 and A25 tie (both fits clean); A100 is
   0.0011 (0.0006) better than A25. More swings with one club pin down the golfer's swing, not
   how it changes with the club, which is where the candidates differ (the adaptation
   coefficients, unidentified from one club; Phase 3).
2. *Hitting the candidates is what helps.* The same 25 swings split 10 with club A and 5 with each
   candidate capture 70% against 45% (clean fits, 4.5 SE). The share levels off at about 77% by
   10 per candidate; 20 adds nothing measurable.
3. *One strongly different club does nearly as much.* 25 swings with the probe capture 72%: the
   model carries what the probe shows about the golfer's response to changes over to the
   candidates. The probe changes every field at once, by twice a candidate change; whether a probe
   that changes one field (loft alone) does as well is not tested.
4. *The model needs far fewer swings than averaging.* The plain average of 5 swings per club
   captures 20%, worse than the model from club A alone. On 96 of the golfers with equal swings per
   club it captures 26%, 56% and 88% at 10, 100 and 1,000 swings per club, so matching the model's
   25-swing session takes it somewhere between 100 and 1,000 swings per club.

**Sampler health.** The reference posterior mixes well up to about 25 shots and degrades beyond:
at 50 shots and more, most tasks have some variable with R-hat above 1.05 and a quarter to a half
have divergences (A100: 115 tasks with R-hat above 1.2). Findings 1 (A10 against A25), 2 (5 per
candidate) and 4 rest on designs where every fit is clean. Where fits are not all clean, the
share on clean and other tasks agrees within noise (A50 46% / 48%, probe 76% / 71%, 10 per
candidate 73% / 80%, 20 per candidate 81% / 75%), except A100, whose 29 clean tasks are too few
(24% / 51%). Long sessions would need a longer warm-up or a centred parametrisation of the shot
latents before the longer rows count as exact.

**Limits.** Tier S golfers and the exact posterior, not the PFN, which has only been trained on
10-25 shot sessions with at most two clubs. Golfers neither tire nor warm up over 100 swings
(A-097). The answer is about session design, not yet a swing count per question ("how many swings
to tell a 0.5 deg loft change apart"): the candidates are those of the prior, mostly one or two
fields changed at once. All results are on simulated golfers.

## Multi-club sessions and driver options (Phase 7)

**Why.** The session-size study found that the gain comes from swings with clubs other than club
A, but the Phase 4 PFN had only seen 10-25 shots with club A and, in a fifth of sessions, a second
club about one candidate change away. Phase 7 retrains it on the session designs that work, adds
the two driver adjustments fitters actually make, and fixes the reference sampler for longer
sessions. The aero gaps from the flight cross-check (long-iron carry A-014, iron descent angle
A-016; `docs/flight_crosscheck.md`) are left as known limits until real data
says whether they move a pick: a smooth carry bias mostly cancels in the differences between nearly
identical clubs, and fixing descent would put the roll calibration at risk.

**Driver options (A-098).** Two new club-spec fields, perturbed for driver candidates only:
- `face_address`: the face angle at address as soled (hosel setting, closed-faced head), sd 1.5
  deg. It reaches impact by a per-golfer share `face_passthrough` ~ N(0.5, 0.3): 0 re-squares
  the face, 1 swings as before.
- `cg_toe`: the CG's heel-toe position (draw-biased heads, sliding weights), sd 4 mm. It acts
  through the existing gear effect (strike minus CG) and a per-golfer face rotation
  `face_per_cg_toe` ~ N(0.05, 0.1) deg/mm.
Both priors are own-judgment guesses. They run through the club spec, delivery, the encoding (now
10 spec fields), ingestion (`ClubRecord`) and the Tier S model. Tests: on a flat face a 4 mm heel
CG gives exactly the impact of a 4 mm toe strike; with bulge, heel CG draws and toe CG fades,
symmetrically.

**Session designs (A-099).** An experiment's `sessions` mix draws one design per task:

| Design | Weight | Shots |
|---|---|---|
| `single`: club A only | 0.3 | A 10-25 |
| `second`: a candidate-sized second club (the Phase 4 kind) | 0.1 | A 10-25, a third of them with the second club |
| `probe`: a club far from A in every field (each moved by twice its candidate sd, random sign; flex one step) | 0.2 | A 10-25, probe 5-15 |
| `candidates`: a few swings with each candidate | 0.4 | A 5-15, each candidate 3-10 |

Sessions run to 45 shots. Experiments without `sessions` keep the old mix. Tasks record their
design (`TaskBatch.session`), and reports give calibration and regret by design.

**Sampler.** With 500 warm-up steps, sessions past about 25 shots mixed badly. On 8 long tasks
(70-shot candidate sessions and 90-100 shots with club A), a warm-up of 1,500 fixed every 70-shot
session (R-hat 1.01-1.02, from up to 1.57 with a stuck chain); a tighter low-rank eigenvalue cutoff
helped less. Sessions of 90+ shots with one club can still mix badly; Phase 7 has none. On the 256
Phase 7 reference tasks (14-44 shots): no divergences, R-hat below 1.05 on every task. Configs pass
nutpie options through `reference: sampler:`.

**Runs.** One overnight run from commit `9b45bde`: evaluation sets
(`configs/experiments/phase7_tier_{s,f}.yaml`, 4,096 tasks each, plus the `adaptation_wide` shift),
PFNs trained for 100,000 steps (`phase7_tier_{s,f}_train.yaml`; best checkpoints at steps 99,000
and 97,000, validation NLL 2.8407 and 2.9002; Tier S 1.2 h, Tier F 4.4 h), a Tier S no-context
baseline (30,000 steps), the exact posterior on 256 Tier S tasks (`phase7_reference.yaml`, 1.1 h with
3 workers) and the gate: `scripts/phase5_gate.py --prefix phase7 --pfn "phase7_tier_{tier}_train"
--baseline "phase7_tier_{tier}_train-nocontext" --reference runs/phase7_reference-seed20261231
--reference-tasks runs/phase7_reference-seed20261231`, reports in `runs/phase7_gate/`. Only the
`adaptation_wide` shift was generated.

**Results.** Share of the best available gain (changed candidates; regret SE about 0.0003-0.0005
on the 4,096-task sets):

| | Phase 5 PFN | Phase 7 PFN |
|---|---|---|
| Tier S | 47% | 59% |
| Tier F | 47% | 52% |
| Tier S, adaptation twice as variable | 25% | 46% |
| Tier F, adaptation twice as variable | 21% | 33% |

The Phase 7 sets mix in multi-club sessions, so these rows differ in session as well as network.
Like for like, club A only:

| Design | Tier S | Tier F |
|---|---|---|
| Club A only | 49% | 44% |
| Second club | 54% | 39% |
| Probe | 60% | 50% |
| Each candidate | 67% | 61% |

Against the exact posterior (256 Tier S tasks):

| Design (tasks) | PFN | Exact posterior |
|---|---|---|
| All (256) | 65% | 67% |
| Club A only (71) | 42% | 41% |
| Second club (25) | 78% | 79% |
| Probe (60) | 71% | 81% |
| Each candidate (100) | 71% | 70% |

Paired, the reference's regret minus the PFN's is -0.0005 (0.0008); they pick the same candidate in
66% of tasks. Cramér distance to the reference (noise-corrected): carry 0.09 yd, SG 0.0004 strokes.
Calibration is unchanged: 80% intervals hold 0.79-0.81 of shots in every design on both tiers.
Drivers stay the smaller prize: best available gain 0.012 strokes per shot against 0.033 for
irons; the PFN captures 41% (Tier S) and 42% (Tier F) of it.

**Findings.**
1. *The PFN uses the other clubs.* Each-candidate sessions capture 67% (Tier S) and 61% (Tier F)
   against 49% and 44% from club A alone, in the order the session-size study predicts. The levels
   sit below that study's 70-77% because these sessions are shorter (3-10 per candidate, probe
   5-15).
2. *It does so as well as exact inference,* overall and on multi-club sessions. The one possible
   gap is the probe, 10 points on 60 tasks, within noise but worth watching: the probe is the most
   unusual input the network sees.
3. *Multi-club training makes it more robust to the adaptation prior.* Under twice-as-variable
   adaptation the share almost doubles on Tier S (25% to 46%) and rises from 21% to 33% on Tier F:
   swings with other clubs show how this golfer adapts instead of leaving it to the prior.
4. *Single-club sessions did not suffer.* Club A only gives 49% (Tier S) and 44% (Tier F), against
   47% for the Phase 4 network on 10-25 shot sessions.

**Limits.** All on simulated golfers. The second-club design adds little: on Tier F its regret
(0.0157) matches club A alone (0.0151), since its second club is barely different from club A. The driver adjustments are wide guesses; real crossover sessions at two hosel settings
would test them. Four Phase 5 shifts (adaptation offset, lower restitution, noisier monitors,
weaker golfers) were not rerun.

## Same-club check on real sessions (after Phase 7)

**Question.** Does the PFN predict a real golfer's held-out shots better than that golfer's own
average, and are its intervals honest? `scripts/real_same_club.py` with
`configs/experiments/real_same_club.yaml` (`eval/real.py`; A-101). Data: one golfer's three practice
sessions, 64 full shots in six club-sessions (driver, 5-, 6- and 8-iron; 5 to 20 shots each), on
unknown monitors read as `ball_only`. Irons have their approximate loft, lie and length (published
chart seen only in a search summary, plus the golfer's adjustments); the driver is the catalogue's. Network: `phase7_tier_f_train`.
Each shot is predicted from the others with that club that day, and from random sets of five.
Baselines: a Student t from the context shots' mean and sd ("own average"), and the simulator's prior
for the club ("no swings"). The same check on 200 simulated golfers says what to expect.

**Results** (each shot from all the others; CRPS in yards; gain is the baseline's CRPS minus the
PFN's, with a paired SE over shots).

| | Carry | Lateral |
|---|---|---|
| CRPS: PFN / own average / no swings | 13.8 / 14.8 / 17.2 | 11.3 / 11.1 / 16.6 |
| Gain on own average | +1.0 (0.5) | -0.2 (0.5) |
| Gain on no swings | +3.4 (1.4) | +5.3 (1.3) |
| 80% coverage, PFN (simulated golfers, 5th to 95th percentile) | 0.70 (0.72 to 0.88) | 0.69 (0.69 to 0.86) |
| Bias, PFN (simulated) | -3.7 yd (-2.1 to 6.6) | -0.5 yd |

1. *The network uses the swings:* clearly better than the prior on both outcomes.
2. *Against the golfer's own average it is slightly better on carry (under 2 SE) and level on
   lateral.* Little more was possible: on simulated golfers, where its prior is right, the gain
   averages 0.8 yd on carry and 0.1 on lateral. Same-club prediction barely needs a prior; the
   network's case rests on changing the club, which this cannot test.
3. *Its intervals are too narrow on these exports, and it predicts carry short.* Most of that is
   the flight model. With carry and lateral recomputed by our flight from each shot's measured
   launch, the bias goes (+0.1 yd) and coverage is 0.77 / 0.77, inside the simulated range. The
   export's carry is longer than ours, most with the driver (12 yd) and long irons (5-iron 9 yd,
   6-iron 6, 8-iron 2), the direction of A-014. The export's carry is probably modelled too, so this
   shows a disagreement, not which side is right.
4. Catalogue iron specs in place of the approximate ones, predicting from five swings, leaving out two swings that may have been partial, or rebuilding
   club speed from the assumed smash factor does not change the reading.

**Limits.** One golfer, 64 shots, and SEs that treat shots as independent. Practice, not a fitting.
The driver's specs, the iron shafts and the source of the iron chart are still to be confirmed.

## Public data (after Phase 7)

**Question.** What do public launch-monitor data say about our golfers, our flight and the PFN?
`scripts/public_data.py` (`population`, `flight`, `same-club`) with
`configs/experiments/public_data.yaml`; A-103 to A-105. The files are in git-ignored `data/public/`
(sources `xiang-2026-tdcs-data`, `blackmore-2021-trackman`, `blummer-2025-r50`,
`jung-2025-caddieset`). None has a golfer hitting two known versions of a club, so none tests advice.
Nothing was refitted.

**Our golfers against 49 real ones** (TrackMan 4, handicap 0-16; simulated / real).

| | Women 0-2 | 3-8 | 9-16 | Men 0-2 | 3-8 | 9-16 |
|---|---|---|---|---|---|---|
| Golfers | 6 | 9 | 6 | 9 | 10 | 9 |
| Driver carry, yd | 174 / 202 | 147 / 195 | 121 / 183 | 225 / 258 | 204 / 241 | 183 / 216 |
| Driver club speed, mph | 87 / 89 | 80 / 89 | 73 / 85 | 104 / 109 | 98 / 104 | 92 / 96 |
| Driver attack angle, deg | -1.0 / 1.9 | -1.7 / 2.0 | -2.0 / 2.8 | -1.0 / -0.1 | -1.2 / 1.6 | -1.5 / 3.4 |
| Driver spin, rpm | 2774 / 2341 | 2837 / 2314 | 2893 / 2343 | 2823 / 2224 | 2993 / 2343 | 3176 / 2536 |
| 7-iron carry, yd | 126 / 142 | 110 / 140 | 88 / 134 | 160 / 165 | 147 / 162 | 132 / 152 |
| 5-iron to 9-iron carry gap, yd | 19 / 44 | 16 / 35 | 11 / 32 | 26 / 47 | 21 / 45 | 20 / 42 |

1. *Ours are short in every group with driver, 5-iron and 7-iron,* by most among weaker women. Flight
   explains 4 to 10 yd of the 28 to 62 yd driver gap: given the real golfers' mean launch it carries
   that much less than TrackMan says. Club speed is the largest part. Ours also hit down more and add
   spin, but moving mean attack, launch and spin to theirs as well adds no carry on average: with all
   of those matched, drives are still 17 to 20 yd short (tuning golfers). Beyond flight, that remainder is not
   explained; our spread of strikes, against "valid" shots only, is one suspect.
2. *Our iron gaps are about half the real ones.* This is the slow end that "Known gaps after Phase
   1" calls untested. Flight again gives part (about 4 yd short with the 5-iron, 4 long with the
   9-iron); our 5-iron also launches about 2 deg low. Their lofts are not stated, so some of it could
   be their sets.
3. *Limits.* Coached golfers and professionals, 6 to 10 per cell, and only valid shots. They swing
   faster than R22-01's at the same handicap, so this is a third source for "Do our golfers hit it
   far enough?", not a verdict. Within-golfer carry spread is close to ours.

**Holdout.** The table above uses all 49 golfers and was made before the split. From here on 16 of
them are held out (`configs/experiments/shanghai_split.yaml`, drawn once by
`scripts/shanghai_split.py`; A-106): 2 to 3 per sex and handicap band, all of a golfer's clubs
together. `public_data.py population` uses the other 33 unless given `--golfers holdout`, which is for
judging a finished change, once. Any calibration to these data must read only the 33. The
after-stimulation shots are the same people, so they are no second holdout. CaddieSet and the
owner's sessions stay tests only.

**Our flight against measured launches** (ours minus the monitor's carry, median yd).

| | Shots | Gap |
|---|---|---|
| TrackMan, premium ball, computed carry | 7,438 | -9.2 |
| TrackMan, premium ball, followed to landing | 418 | -1.2 |
| Garmin R50, computed carry, at logged density, four sessions | 785 | -6.1 to -9.1 |

4. *Monitors that compute carry give 6 to 9 yd more than we do; where the radar saw the ball land, we
   agree within about a yard.* At equal launch the two TrackMan sets differ by 5 yd, so part of the
   contrast is that followed shots were slower. Their weather and place are unknown: cold or wind
   could hide a real shortfall. Reason to look, not to refit A-012 or A-014.
5. *Our shots curve about 10% less than theirs* (lateral slope 0.87 to 0.91). Range balls ("Medium")
   behave differently and should be left out of any fit.

**The PFN on CaddieSet's golfers** (12 golfer-clubs, 842 shots, 7 golfers; PFN / own average / no
swings, CRPS in yd).

| | Carry | Gain on own average | 80% cover | Bias |
|---|---|---|---|---|
| Drivers, from 5 swings | 13.7 / 13.8 / 22.1 | +0.07 (0.07) | 0.66 | -3.6 |
| Drivers, from 15 | 12.8 / 12.6 / 22.1 | -0.14 (0.05) | 0.72 | -2.6 |
| Irons, from 5 | 7.5 / 7.0 / 12.2 | -0.56 (0.05) | 0.84 | -7.3 |
| Irons, from 15 | 7.9 / 6.4 / 12.2 | -1.47 (0.08) | 0.89 | -10.5 |

6. *It uses the swings, but does not beat the golfer's own average.* On simulated golfers it does, by
   0.3 to 0.5 yd.
7. *With irons it predicts short, and more so the more swings it sees.* All five iron groups show it;
   simulated irons do not. Shown only carry and lateral it stays within 5 yd of the golfer's mean;
   adding the ball readings together pulls it short, no single one does. A loft 4 deg off changes
   nothing. Cause not found. The launch angles are ours (A-105), but hiding them leaves the bias.
8. *Driver intervals are too narrow,* as on the first real golfer (0.70).

**One kind of club per session.** The network measures every club against the first shot's, and only
trained on sessions of one slot. Given 7-iron shots first it predicts drives of about 50 yd or less, on
simulated golfers too. `recommend.py` leaves other slots out, so advice is not affected; any new use
must do the same. (This and the hidden-readings test in 7 were one-off checks, scripts not kept.)

## Advice: expected gain, chance of helping, or keep the club (after Phase 7)

*Since 2026-12-27 the tool gives odds on a scale instead of change or keep: see "Advice as a scale".*

**Why.** Naming a best club every time hides that most changes barely matter and some hurt. On the
Phase 7 Tier F set, taking the highest prediction changes 78% of golfers' clubs, and 27% of those
changes make them worse.

**What.** `recommend.py` turns the PFN's difference in mean strokes gained between a candidate and
the current club into a distribution of the true gain: a Student t centred on a multiple of the
prediction, with a scale that depends on the kind of club, the candidate's distance from the current
club, whether it was hit, and the prediction's size. No retraining. Advice is to change only if the
expected gain is at least 0.01 strokes a shot and the chance of any gain at least 65%
(`configs/utility/recommendation.yaml`, A-102). The thresholds were chosen by judgment, but after
seeing gains by predicted size on all 4,096 golfers, so the first test below is not fully blind to
them; the fresh golfers in finding 4 are.
`scripts/fit_advice.py` fits it on 2,048 simulated golfers and tests on the other 2,048
(`artifacts/advice.json`, tied to the network by hash); `scripts/recommend.py` runs it on a real
session.

**Results** on the held-out golfers (base prior; in brackets the same golfers with adaptation twice as
variable, which the calibration never saw).

| Rule | Advises a change | Share of best gain | Gain per change | Changes that hurt |
|---|---|---|---|---|
| Highest prediction (before) | 78% (78%) | 52% (34%) | 0.019 (0.021) | 27% (32%) |
| Advice | 36% (37%) | 45% (31%) | 0.035 (0.040) | 20% (25%) |

1. *Fewer changes, most of the gain.* Half as many changes keep 45 of the 52 points, and each is
   worth nearly twice as much. Of all golfers, 7% are advised into a worse club, against 21%.
2. *The chances are honest under the prior.* Stated 57%, 72%, 84% and 93% came true 60%, 75%, 86% and
   90% of the time. Where 65% or more was stated, the two agree within 4 points for drivers, irons,
   hit and unhit candidates and every handicap band.
3. *They depend on the adaptation prior.* With adaptation twice as variable, stated 72%, 85% and 94%
   came true 68%, 80% and 90% of the time, and the 80% ranges held 59% of true gains, not 80%: the
   chances degrade a little, the ranges a lot. Only real club changes can settle which prior is right.
4. *It holds on fresh golfers and most shifts.* The saved calibration and rule, unchanged, on 2,048 new
   golfers per row (`configs/experiments/advice_fresh.yaml`); "stated / helped" is over candidates given
   a chance of 65% or more:

| Golfers | Stated / helped | Inside the 80% range | Share of best gain: before / advice | Changes that hurt: before / advice |
|---|---|---|---|---|
| Base prior | 76% / 78% | 78% | 50% / 42% | 27% / 18% |
| Handicaps 8 strokes higher | 77% / 77% | 75% | 49% / 43% | 30% / 20% |
| Monitor errors doubled | 77% / 77% | 78% | 49% / 43% | 28% / 20% |
| Less ball speed (restitution -0.02) | 76% / 77% | 78% | 50% / 41% | 27% / 19% |
| Adaptation means one sd higher | 77% / 82% | 68% | 59% / 48% | 26% / 18% |
| Adaptation twice as variable | 78% / 72% | 58% | 31% / 29% | 33% / 26% |

No real shot was used to train the network or to fit the calibration. All of these golfers come from
the same simulator, so none of this tests whether the simulator is right.

## Iron spread (after Phase 7)

**The gap.** Weaker golfers' irons flew too straight: 6-iron lateral sd 12 yd against 18 in R22-01 for
the weakest men, 6 against 9 for the weakest women. The report's weakest men with a 6-iron are only
about 10 golfers (Tables 1 and 2). Replaying the study at its own size still put 18 yd beyond 99% of
simulated studies, so chance does not explain the gap, but the target is only known roughly.

**Cause.** Their irons started too close to the target line (start direction sd 4.3 deg against 5.2 men,
6.3 women). One setting for how golfers differ in face angle served driver and irons, and driver start
lines, already too spread, held it down.

**Change.** That setting is now separate for driver (0.7 deg) and irons (1.6). The direction fit uses
women as well as men and weights each group by its number of golfers. Four model variants, each
fitted to men or to both sexes, were compared on lateral spread, which none was fitted to; this one
had the lowest misfit (11.8 against 20.8 before; a separate growth rate for irons did not help).
Lateral spread chose between the variants, so it is no longer a fully blind holdout.

| Lateral sd, yd (before / now / R22-01) | Cat. 1 | Cat. 2 | Cat. 3 | Cat. 4 (weakest) |
|---|---|---|---|---|
| 6-iron, men | 12.6 / 13.6 / 11.8 | 12.9 / 14.0 / 13.4 | 12.6 / 14.0 / 14.3 | 12.2 / 14.1 / 18.2 |
| 6-iron, women | 8.8 / 9.4 / 8.6 | 7.9 / 8.5 / 9.5 | 6.9 / 7.5 / 6.5 | 6.1 / 6.9 / 9.1 |
| Driver, men | 21.2 / 19.6 / 17.8 | 20.8 / 20.2 / 17.8 | 20.4 / 21.0 / 19.3 | 19.7 / 21.2 / 19.2 |
| Driver, women | 13.8 / 12.9 / 11.9 | 12.4 / 12.1 / 11.2 | 11.5 / 11.7 / 9.3 | 10.3 / 11.0 / 12.5 |

**What is left.** The weakest men are now inside the test's 25% band, and 18.2 yd sits at the 96th
percentile of replayed studies. The rest of their gap goes with ball speed and carry, which still vary
too little (and their published club speed is higher than our smooth curve). Good men's irons are now
15% too wide, up from 6%.

**The PFN was not retrained.** On 2,048 fresh Tier F golfers from the corrected prior the Phase 7
network does as well as before: picks capture 50% of the best gain (50% before), advice 43% (42%),
changes that hurt 18% (18%), 80% intervals hold 81.2% of carries and 79.6% of laterals (81.0%, 79.9%).
For irons at handicaps of 20 and up, laterals fall from 79.5% to 77.9%. Published results above use
the earlier prior.

## Next retrain: checklist

Logged 2026-12-26. All nine steps are done (2026-12-27); results are in "Phase 8 results" below. The new network
was the default from that day to 2026-12-30, when simulator v2's replaced it. In order, since each step changed what the next was fitted to.

1. *Golfers.* Distances are short and iron gaps about half the real ones ("Public data"; "Do our golfers hit
   it far enough?" below). Scored 2026-12-26: distance does not measurably hurt advice, so it should not hold up
   the retrain. *Club speed: done,* 2026-12-26 ("Speed spread" below), reading only the 33 tuning golfers and
   checked on Arccos. *Driver delivery: done,* same day ("Driver delivery" below). *Judged* on
   the 16 held out, same day: every mark passed ("The one look at the holdout" below). *This step is done.*
2. *Iron gaps and flight.* Checked 2026-12-26 ("Why are our iron gaps narrow?" below). They hardly change the
   advice, since irons get no credit for distance, but they do bias predicted carry. *Flight: done,* same day
   ("Flight refit" there); the emulator and calibrated constants are refitted, the PFN is not. *Fat shots: done,*
   same day ("Iron strikes and fat shots" below). *Not widened:* the prior on mean iron strike height. The study
   gives the spread of strikes over all golfers together, which ours already matches, and not how much of it is
   between golfers.
3. *Monitors. Done:* "What the network is told" below, including a separate offset for computed carry.
4. *Unknown specs. Done:* same section. An unknown spec is now unknown, not the catalogue's.
5. *Club effects no spec explains. Done, with guessed sizes* (A-114), except an iron's sweet-spot height, which is measured (A-116): same section.
6. *Code and layout. Done.* Networks from Phases 4 to 7 still run: `models/pfn/layout1.py` rebuilds their
   inputs. Task shards saved before Phase 8 do not load, so generate them again. The old experiment configs now
   name the tier `tier_f_classes`, which is what `tier_f` was. The emulator gives peak height too (99%
   within 0.12 yd).
7. *Before the run. Done.* Marks: `configs/experiments/phase8_marks.yaml`, judged by `scripts/phase8_gate.py`.
   Rehearsed twice on networks given 4% of the training (4,000 steps). The first held only 65% of carries on
   ball speed with carry alone, because training always gave a launch angle; with launch angle sometimes
   missing, the second holds 80%, and 77 to 82% over all three unseen mixes and three outcomes. That mix prompted
   the fix, so it is a weaker test now. Choice on the Phase 7 tasks was 39% of the best gain against Phase 7's
   49%, so that mark was still open; the full run passed it (51%).
8. *Train. Done:* Tier F 5.4 h, Tier S 1.2 h (100,000 steps each), and a no-context baseline for each.
9. *After. Done.* The Phase 8 gate, the Tier S gate against a new reference posterior, the advice calibration
   (`fit_advice.py configs/experiments/phase8_advice.yaml --write`), then
   CaddieSet and the owner's sessions, which stay tests only. Phase 6's tables are already out of date.

*Proposed to leave out,* so that results can be explained: day-to-day swing changes (A-077), needed only
to compare clubs hit on different days; sessions that mix kinds of club; ball choice; on-course play.

### What the network is told (Phase 8)

A context row is a shot: the club that hit it, 15 readings, and each reading's state (`tasks/encoding.py`).

- *Readings.* A state per reading (missing, measured, estimated, origin unknown) replaces the monitor label, and
  peak height joins the other 14. Each simulated session draws a device, its errors, its gaps and what is known
  about it (`sim/readings.py`, A-110 to A-113). Estimates are computed from the device's own noisy readings, so
  the network can learn that they add nothing.
- *Specs.* Each club carries its specs, and their changes from the current club, each with a flag for known.
  The two can differ: nobody weighs a head, but a fitter who adds 4 g knows the change exactly (A-115).
- *Same head or another.* A flag says whether a club is the current one adjusted. Any other head can play
  differently in ways no spec shows (A-114).
- *Club number.* Says which club of the session a shot or a question is about; equal specs no longer mean the same
  club.

*How large the unexplained differences are matters.* Choosing on specs alone, with the golfer known perfectly, gets
100% of the best gain without them, 92% at the sizes first guessed and 79% at twice that (896 simulated golfers).
Measured iron heads then showed the guess for the height of the sweet spot was half what it should be (A-116). With
the measured size, specs alone get 81% for irons (76 to 85%; 703 simulated golfers), against 92% (89 to 94%) before.
Drivers keep the guesses. The conforming driver head list was no help: it names models, lofts and markings only.
So on real clubs the network's share of the best gain has a ceiling nobody has measured.

*For real sessions.* A session names its monitor, or states how readings were made, or neither: then they are of
unknown origin. A spec left out of a club record is unknown. A candidate that is the current club adjusted
should say so (`slot: 8i, like: 8 IRON, changes: {length: 0.0127}`), because if the current club's length is not
known, a new length alone says little; the advice then warns. The Garmin R50 file, from a device held out of
training, loads through `configs/ingest/garmin_r50.yaml`.

*Left out.* Offsets that differ by club within a session, which the lab comparison found: a session here is one
kind of club, but heads of different shape could still be read differently.

### Phase 8 results

Trained overnight 2026-12-26 to 27 from commit `e3dc219`; the marks were committed before any training. All simulated
unless said.

**Gate** (`scripts/phase8_gate.py`, runs/phase8_gate/report.md): 52 of 52 marks passed, and the three on advice
calibration as well.

| Evaluation set | 80% interval holds, carry / lateral / SG | Share of best gain |
|---|---|---|
| New prior, all devices | 0.81 / 0.81 / 0.81 | 41% |
| Mixes of readings never trained on | 0.81 / 0.80 / 0.81 | 34% |
| Phase 7's kind of session | 0.81 / 0.80 / 0.80 | 51% (Phase 7 network 49%) |

By device the intervals hold 0.79 to 0.82. The 2-point lead over Phase 7 is within noise (95% interval -0.6 to
+4.4 points): no worse, not better. The 41% is not comparable with it, since those sessions have unknown specs, gaps
in the readings and heads that differ in ways no spec shows.

**Against the exact posterior** (Tier S, 256 tasks, runs/phase8_reference-seed20270125). The network captures 62% of
the best gain and exact inference 64%; paired, exact inference's regret is lower by 0.0006 strokes (SE 0.0011), and
they pick the same club in 67% of tasks. Cramér distance (noise-corrected): carry 0.11 yd, SG 0.0007 strokes; it was
0.09 and 0.0004 in Phase 7. By session design the shares are 60% against 55% (club A only), 57 and 55 (second club),
62 and 63 (probe), 64 and 74 (each candidate). The last (104 tasks, regret 0.0094 against 0.0069, SE
about 0.0015 each) is worth watching: Phase 7 had 71 and 70 there, on different tasks. On the 4,096-task set the
network gets 68% in that design, as Phase 7 did (67%). The Phase 7 worry about probes did not recur. Sampler: no
divergences, smallest effective sample size 746, R-hat median 1.011 and worst 1.023, so most tasks miss the strict 1.01 limit, as long sessions did in Phase 7.

**Installed** 2026-12-27, on the owner's go-ahead: `recommend.py`, `artifacts/advice.json`, `real_same_club.yaml` and
`public_data.yaml` use `phase8_tier_f_train`. The sections above, up to "Iron spread", describe the Phase 7 network.
To go back, restore those files from git; the old network's file is kept in `runs/`.

**Advice calibration** (4,096 fresh golfers). Where the advice says at least 65% likely to help, it
says 74% on average and 75% are helped (same head adjusted 75% and 77%; another head 72% and 70%). The chosen rule
(gain 0.01, chance 65%; before "Advice on few shots") advises a change to 30% of golfers and captures 35% of the best gain; 19% of its changes
hurt, 14% by more than 0.01 strokes. *Weak point:* if golfers adapt to clubs twice as variably as assumed, the
80% intervals for the gain hold only 63%, though the stated chances still hold (74% and 73%).

**Real shots,** the same club throughout, so these do not test advice. CRPS in yards, Phase 7 network then Phase 8.

| | Carry | Golfer's own average | Lateral | Golfer's own average |
|---|---|---|---|---|
| Owner's sessions, 64 shots, from all other shots | 13.8 to 13.6 | 14.8 | 11.3 to 11.1 | 11.1 |
| CaddieSet, 925 shots, from 5 swings | 12.2 to 12.0 | 12.0 | 9.3 to 9.3 | 9.4 |
| CaddieSet, from 15 swings | 11.4 to 11.2 | 11.0 | 8.9 to 9.0 | 8.6 |

Small gains on carry. With 15 swings the golfer's own average still wins on CaddieSet. Carry on its irons is then
4 yd short, from 10. The owner's 80% intervals still hold only 69% of shots on both outcomes; with
our flight's carry, 80% and 77%, so most of that is the export's carry disagreeing with our flight, as before.

## CatBoost and TabPFN-4 comparison (after Phase 8)

**Question.** Is a custom network needed, or would boosted trees on a summary of the session do? Both learn the
simulator once and then answer from one golfer's session. Rules: `configs/experiments/boosting_marks.yaml`,
written before any CatBoost model was trained; code: `scripts/boosting.py`; report: runs/boosting/report.md. CatBoost
is optional (`boosting` group). All golfers are simulated, so this says nothing about whether the simulator is right.

**Encoding** (`tasks/summary.py`). One row per candidate: club A, the candidate's change, the mean and sd of every
reading for each club's own shots, their differences from club A's, any second or probe club, and all shots together.
Phase 6's encoding pooled every club but club A and kept the first one's change, which is wrong for the 38% of
Phase 8 sessions that hit each candidate; it must not be reused on them.

**Models.** *100k rows:* one candidate and one shot per session, as Phase 6 gave TabPFN. *1M sessions:* every candidate,
labels averaged over the 16 shots the network also learns from; one model predicts the gain over club A, and each
outcome's 25 quantiles come from a mean, a spread and a shape model. Settings and tree counts were chosen on 4,096
tuning golfers. The network is scored on the same 25 quantiles.

**Result** on 8,192 fresh golfers from the new prior. In brackets, 95% interval of the difference from the network.

| | Share of best gain | CRPS carry / lateral (yd) / SG | 80% interval holds |
|---|---|---|---|
| Network (6.4M sessions) | 39.6% | 9.95 / 7.52 / 0.228 | 81 / 81 / 80% |
| CatBoost, 6.4M sessions (choice only) | 37.9% (-3.7 to +0.2 points) | | |
| CatBoost, 1M sessions | 35.9% (-5.7 to -1.7) | 10.06 / 7.56 / 0.235 | 80 / 80 / 80% |
| CatBoost, 100k rows | 18.2% (-24.3 to -18.6) | 10.40 / 7.78 / 0.237 | 77 / 78 / 79% |
| Specs only (no-context network) | 22.6% (-19.8 to -14.3) | | |

0. *At the network's own 6.4M sessions the choice gap is unresolved.* CatBoost gets 37.9%, 1.7 points behind, and the
   interval includes zero but also reaches past the 3-point tie limit. This arm was added after the others were scored
   (same marks and test golfers; rules in the marks file before training). It got 3,000 trees and used all of them, and
   its tuning error was still falling slowly (0.0563; the network's is 0.0556), so it may have a little left. On unseen
   monitors 31.6% (-5.5 to +0.4), on Phase 7's sessions 49.4% (-4.9 to +1.4), both unresolved. Fitting took 65 minutes
   and simulating the other 5.4M sessions 39. The points below are for 1M sessions.
1. *The network is ahead,* by the rules: on choice, on carry (1.1%, just past the 1% limit) and on SG (3.1%). Lateral is
   a tie. Most of the SG gap is in irons. It is CatBoost's, not the summary's: TabPFN-4 ties on the same rows (below).
2. *But not by much.* CatBoost gets 91% of the network's gain. By session design the gap is widest with a probe club (31%
   against 40%) and absent with club A only (29% each).
3. *The gap mixes model and data.* The network saw 6.4 times the sessions. A network fully trained on 256,000
   (`phase8_trial2`) gets 28%, less than CatBoost on 1M, and CatBoost's error in predicted gain was still falling from
   100,000 to 300,000 to 1M sessions (0.0599, 0.0589, 0.0577; the network's is 0.0556; tuning golfers; one-off check,
   script not kept). The 6.4M run confirms it: about half of the 3.7-point gap at 1M was data.
4. *CatBoost breaks on readings it was not trained on.* On the held-out mixes its 80% intervals hold 76% of carries and
   70% of laterals. Nearly all of that is one mix, ball speed and carry alone: 53% of laterals, CRPS 13.9 yd against
   9.5 from specs alone and 9.3 for the network, which holds 79%. It is confidently wrong there. On choice the
   difference is unresolved (31% against 34%, -5.9 to 0.0). Both models were trained on the same prior.
5. *On Phase 7's kind of session:* 46.5% against 51.0% (-7.7 to -1.5), carry and lateral ties.

**TabPFN-4** (hosted; run 2026-12-27, rules added to the marks file before the run). One run at one table size, no
tuning: 100,000 rows, the same ones CatBoost gets. "Gain labels" predict a candidate's strokes gained minus club A's,
each averaged over 16 shots, and are what its choice is judged on. 8,192 fresh golfers, then the 4,096 on unseen monitors:

| | Share of best gain | Minus network (95%) | CRPS carry / lateral / SG | Unseen monitors: share, CRPS |
|---|---|---|---|---|
| Network (6.4M sessions) | 39.6% | | 9.95 / 7.52 / 0.228 | 34%, 10.53 / 8.38 / 0.232 |
| TabPFN-4, 100k rows | 36.5% | -3.2 (-5.3 to -1.1) | 9.94 / 7.53 / 0.230 | 32%, 10.31 / 8.41 / 0.233 |
| CatBoost, 1M sessions | 35.9% | -3.7 (-5.7 to -1.7) | 10.06 / 7.56 / 0.235 | 31%, 11.21 / 9.87 / 0.239 |
| CatBoost, same 100k rows | 27.6% | -12.0 (-14.5 to -9.6) | 10.40 / 7.78 / 0.237 | 25%, 11.05 / 9.49 / 0.240 |

1. *Choice: the network is ahead by about 3 points.* TabPFN-4 ties CatBoost on 1M sessions (+0.6, -1.0 to +2.1) with a
   tenth of the sessions, and beats it by 9 points on the same rows.
2. *Shot predictions: a tie with the network* on all three outcomes, with 80% intervals holding 79 to 80%.
3. *Unseen monitors do not break it.* Its intervals hold 80%, and on ball speed and carry alone, where CatBoost's hold
   53% of laterals, its hold 82%. On choice it and the network are unresolved (-4.8 to +0.9).
4. *Labels matter.* Choosing from its predicted shots, as Phase 6 did, gets 32.0%.
5. *Not tested:* larger tables, and the network on TabPFN-4's data size.
6. *Cost.* 161,892 tokens a model for 49,152 rows (647,568 in all), 40 to 48 s each. One golfer with four clubs is
   quoted at 93,008 tokens a model, nearly all of it for the table.

**Simple hierarchical Bayesian models** (`models/bayes/hierarchical.py`, `scripts/hierarchical.py`; run 2026-12-28, each
entry in the marks file written before its model). What one would build without a simulator or a network: each golfer has
an average and a scatter for every quantity, a linear response to each spec change, both partly pooled toward the
typical golfer, and a quirk for each club its specs do not explain. Drivers and irons are apart. The population is fitted
by marginal likelihood on CatBoost's 1M sessions, so it learns from the simulator's labels as the others do; a golfer's
posterior is then a formula, and its predicted shots are scored on the template holes. It is not the Phase 3 reference,
which knows the simulator's equations. *Two readings:* carry and lateral. *All readings:* every channel, jointly, so ball
speed informs a missing carry; added after the first was scored, because the other models see them all. Both use 1M
sessions; *6.4M sessions* is the second again on as many as the network trained on. *Types of golfer* repairs what item 8
found and is the version to quote. Rows without a count are 1M.

| | Share of best gain | Minus network (95%) | CRPS carry / lateral / SG | 80% interval holds |
|---|---|---|---|---|
| All readings, new prior | 33.6% | -6.0 (-8.8 to -3.2) | 10.57 / 7.79 / 0.233 | 83 / 79 / 81% |
| All readings, 6.4M sessions, new prior | 32.8% | -6.8 (-9.7 to -4.1) | 10.57 / 7.78 / 0.233 | 83 / 79 / 81% |
| Types of golfer, 6.4M sessions, new prior | 34.4% | -5.2 (-7.7 to -2.7) | 10.30 / 7.75 / 0.232 | 83 / 80 / 81% |
| Types of golfer, 6.4M sessions, unseen monitors | 29.6% | -4.5 (-8.9 to -0.5) | 10.67 / 8.58 / 0.235 | 81 / 79 / 81% |
| Types of golfer, 6.4M sessions, Phase 7's sessions | 49.1% | -1.9 (-5.3 to +1.4) | 9.69 / 7.14 / 0.227 | 83 / 81 / 81% |
| All readings, unseen monitors | 26.7% | -7.4 (-11.9 to -3.5) | 10.90 / 8.60 / 0.235 | 82 / 79 / 81% |
| All readings, Phase 7's sessions | 42.8% | -8.2 (-12.2 to -4.5) | 9.82 / 7.16 / 0.228 | 85 / 81 / 81% |
| Two readings, new prior | 28.7% | -10.9 (-13.5 to -8.4) | 13.21 / 8.14 / 0.243 | 83 / 81 / 81% |
| Two readings, unseen monitors | 24.8% | -9.3 (-13.8 to -5.3) | 12.17 / 8.71 / 0.241 | 82 / 80 / 81% |
| Two readings, Phase 7's sessions | 37.7% | -13.3 (-17.3 to -9.6) | 9.85 / 7.21 / 0.231 | 86 / 83 / 82% |

1. *The network is ahead of both,* on choice everywhere and on every outcome but lateral on Phase 7's sessions (a tie).
   Both beat specs alone on the new prior (all readings: +11.0, +8.1 to +14.0). With all readings the model is unresolved
   against CatBoost on the same 1M sessions (-2.3, -4.9 to +0.4) and just behind TabPFN-4 (-2.8, -5.5 to 0.0).
2. *The other readings are worth 4.9 points* (+2.7 to +7.1) on the new prior, and most of the carry error: 11.2 yd in the
   fifth of sessions with no carry reading, against 23.7 with two readings. On unseen monitors the choice gain is
   unresolved (+1.9, -0.5 to +4.5).
3. *Its intervals mostly hold.* On ball speed and carry alone, where CatBoost's hold 53% of laterals, they hold 82%. The
   weakest large mix is 73% of laterals (939 golfers with six readings). Carry is a little too wide on the new prior.
4. *The gap is in irons* (34% against 41%); with drivers it is 33% against 34%. Looked at after scoring, so a lead, not a
   finding.
5. *Fit.* Tuning golfers: 31.6% with all readings, 29.8% with two; shots shaped like the simulated ones and normal shots
   choose equally well with all readings, and shaped ones predict SG better. A first fit with all readings had not
   settled; refitting in a basis where golfers' levels are uncorrelated lowered the training loss by 0.3 to 0.5 nats
   a session and left the tuning CRPS where it was (within 0.01 yd), so more steps are unlikely to change these results. A
   fit takes 11 minutes, or 5 with two readings. A reading that barely moves from shot to shot is one the device fills
   in, and is ignored. Tests cover recovery of a known population and honest intervals under it.
6. *Random draws* of the predicted shots move a share by up to a point on 4,096 golfers.
7. *More sessions do not help.* The all-readings model on 6.4M sessions, with steps in proportion (25,600; 70 minutes),
   against itself on 1M: -0.8 points (-2.1 to +0.4) on the new prior, 0.0 (-1.6 to +1.5) on unseen monitors and -2.8
   (-5.0 to -0.9) on Phase 7's sessions, with every CRPS within 0.1%. It fits the tuning golfers better by 0.04 to 0.05
   nats a session, so it learned the population slightly better and gained nothing by it: its assumptions are the limit,
   not data. Why Phase 7's sessions got worse was not looked into. On equal data CatBoost is ahead (+5.2, +2.5 to +7.8).
   Sessions and steps grew together, so their effects are not separated.
8. *Where it misses* (looked at after scoring, on training-run sessions and the tuning golfers; nothing was refitted).
   Straight-line spec effects are not the cost: neither curved terms nor CatBoost explains over 1% of the error in a
   candidate's average carry or lateral relative to club A, on sessions the fit never saw. Nor is averaging the swings:
   adding each club's median, skew and extremes explains at most about 2 points more of any error checked. What is left:
   CatBoost explains about 20% of the error in a golfer's own average carry, and 9% (driver) to 19% (irons) of it in
   lateral, from the same averages; errors in the averages have heavy tails (kurtosis 6 to 9, against 3); and iron gains
   are overstated (truth on prediction has slope 0.47, 0.24 to 0.67 by club; network 0.97), while driver gains are not
   (0.96).
9. *Why iron gains were overstated.* One fat shot lowers a club's average carry and raises its scatter at once. Splitting
   each club's shots in half puts the correlation of those two sampling errors at -0.64 for iron carry (-0.39 for
   drivers, 0 for lateral); the model took it as zero, as it is for normal shots, and read the pair as a quirk of the
   club. Freeing the scatter's own noise did nothing; giving the model that correlation took the slope from 0.47 to 0.90
   and the tuning share from 31.6% to 35.0% (+3.4, -0.1 to +6.8).
10. *Types of golfer* adds a mixture of two such models, fitted after the one they are split from. Two types gave 36.8% on
   the tuning golfers and four 35.0%, both with lower CRPS than one; these differences are within chance (+1.8, -1.0 to
   +4.8 for two against one). It fits in 34 minutes and draws 512 sessions a step for 8,000 steps, so it does not see
   every session.
11. *Scored once,* it is better than hierarchical_all on Phase 7's sessions (+6.3, +2.3 to +10.2) and on every outcome's
   CRPS, but its gain on the new prior, which decides, could be chance (+0.8, -1.7 to +3.3; +2.9, -0.2 to +5.8 on unseen
   monitors). On the new prior it is behind CatBoost on the same 6.4M sessions (-3.5, -5.8 to -1.2) and unresolved against
   TabPFN-4 (-2.0, -4.5 to +0.4). Drivers 33%, irons 35%. On ball speed and carry alone it holds 82% of laterals, and 74%
   on its weakest large mix. By the marks file, no further version follows.
12. *Not tested:* types whose weights depend on the clubs, and golfers with their own rate of mishits.

**Decision.** Keep the network. It chooses a little better than TabPFN-4 on 100,000 rows, its lead over CatBoost on
equal data could be chance, and it answers locally from the golfer's session
alone; TabPFN-4 needs its 100,000-row table, an account and a hosted model with every request. Calibration on unlisted
monitors is a reason to prefer it to CatBoost, not to TabPFN-4. A simple hierarchical model
on every reading is 5 points behind at its best, so it does not replace the network. Three quite different
learners within 4 points say most
of the value is in the simulator and the summaries, not the transformer. Compare any new network with both.

## Averages in place of shots (after Phase 8)

**Question.** Fitting reports, launch monitor screens, videos and other online tools give averages. The network reads
shots. How should it take an average? Decided by the owner 2026-12-27: one network, fed swings made up from the
average, not a second network.

**How.** `averages.py` turns a club's average into swings with exactly that average (A-117). The prediction is averaged
over 16 sets of them. `ingest/typed.py` reads numbers typed in golfers' units, as averages, shots or a mix;
`scripts/recommend.py` takes such a file. Advice from averages has its own calibration, `artifacts/advice_averages.json`,
and `advise` refuses the wrong one. Shots without ball speed are now left out and an average without it is refused,
because the network never trained without ball speed and is badly wrong there.

**Why not enter the average as one shot.** On 8,192 fresh golfers (one-off runs, scripts not kept): every shot captures
40% of the best gain, the average as one shot 19%, specs with no shots 23%, and made-up swings from averages alone 36%.
Letting readings move together left the choice unchanged and moved the share of carries inside the 80% range from 74% to 79%.

**Calibration** (`fit_advice.py` with `phase8_advice_averages.yaml`; fitted on 16,384 golfers, tested on 4,096 others). Where
the tool says at least 65% likely to help, it says 74% on average and 77% are helped. A rule that changes clubs from there
(A-102) moves 23% of golfers and captures 27% of the best gain; from full shots it is 25% and 32%. With adaptation twice as
variable it is 74% stated and 72% helped, and the 80% intervals hold 62%. These are after "Advice as a scale".

**Real shots** (`scripts/fit_patterns.py`, runs/patterns-seed20270162). Half of a club's shots predict the other half, on 14
CaddieSet clubs: CRPS for carry 10.9 yd from the shots, 11.5 from their average; the 80% range holds 77% and 63%. So on real golfers
distance ranges from averages are too narrow. The tool does not print them.

**A longer average is mostly luck.** For simulated golfers who hit two drivers with different heads (3 to 25 shots a club), when the second averaged
5 to 10 yd longer its true carry was 0.7 yd longer on average, and it helped 54% of them (309 cases). At 10 yd or more: 3.4 yd
and 58% (296). This rests on our prior for how much heads differ (A-114), which is a guess.

**Two faults found on real files.**
1. *Two heads with the same stated specs counted as one club,* so a rival driver of the same loft got no gain and no chance.
   Fixed: a candidate is a club of the session only by name, or as the same adjustment of the same head.
2. *The network cannot tell long drives apart.* Its top carry bin runs from 267 to 372 yd, so drives truly averaging 276 yd
   are predicted at 320 (52 simulated golfers above 172 mph ball speed). Below 155 mph there is no bias. The advice is not affected: strokes are
   predicted separately, and for the 100 golfers above 165 mph, where it said 65% or more, 71% stated was 70% helped (37 clubs). Give the top of the range more bins
   at the next retrain, along with averages and carry-only sessions.

## Advice on few shots (after Phase 8)

**Fault.** The chances were too far from even when few shots were hit, above all with the current club alone. The network's
predicted gains are too large there (true gain is 0.7 of the prediction at 5 shots, 1.0 on whole sessions), and the
calibration did not count shots with the current club or let the size of a prediction shrink. It was fitted on whole sessions only.

**Change.** In `recommend.py`, the multiple applied to a prediction now grows with the shots hit with the current club, the
candidate and other clubs, and the scale also sees the current club's shots. `fit_advice.py` fits on whole sessions and on
the same ones cut short (A-119). The network is unchanged. The form was chosen among eight on the held-out half
and on `boosting_tune`; counting only the current club's shots left 72% stated against 66% right at 5 shots.

**Test** on 2,048 golfers used for none of that (`phase8_advice_fresh`, one-off run). "Said" and "right" are over strong calls, a
chance of at least 65% that the candidate helps, or that it does not.

| Shots known | Before: said, right | After: said, right | Changes advised: before, after | Of them helped: before, after |
|---|---|---|---|---|
| Current club only, 5 | 74%, 64% | 71%, 69% | 26%, 10% | 67%, 76% |
| Current club only, 8 | 73%, 67% | 71%, 72% | 21%, 11% | 75%, 78% |
| Current club only, 16 | 73%, 69% | 72%, 71% | 19%, 14% | 75%, 79% |
| Every club, 5 each | 74%, 71% | 74%, 76% | 37%, 27% | 72%, 77% |
| Every club, 8 each | 74%, 73% | 74%, 75% | 31%, 25% | 76%, 78% |
| Whole session | 74%, 74% | 75%, 74% | 28%, 28% | 77%, 79% |

From averages, 5 shots with the current club only: 73%, 67% before and 71%, 71% after. The cost is fewer changes advised on short
sessions. With adaptation twice as variable the chances are still too high in places (cut sessions: 72% stated, 71% helped from shots,
72% and 66% from averages). The next section refits all of this; its numbers replace these.

## Advice as a scale (after Phase 8)

**Why.** Change or keep gave a 55% club and a 21% club the same answer. Decided by the owner 2026-12-27: give a scale.

**What.** `recommend.py` puts each candidate on five steps by its chance of helping (`configs/utility/advice_scale.yaml`, A-120) and
splits the odds into helps, about the same and hurts, with 0.01 strokes a shot as the line. A neutral club is "probably little
difference" or "could go either way", which are different answers. `Rule` stays only to score what following the odds is worth.

**No current club.** In a club test nobody owns any of the clubs, but the network must be told which is the golfer's own, and it leans
toward that one: in a five-driver test each club beat the other four when called current. Part of that is the prior (golfers are
settled in with their own club). A typed file without `current` now has every pair asked both ways (`compare`), and clubs are
numbered in a fixed order so listing them differently changes nothing. See "Club tests, head to head" for how the two answers are joined.

**Overconfidence between heads of one loft.** On 18,000 golfers already seen, chances were too far from even, both ways, when two
different heads share a loft. Two changes, chosen among several forms on those golfers: a prediction now earns less trust the less is
known to differ between the clubs (and never flips sign), and the scale of the error has products of its inputs. `fit_advice.py`
now fits on its own 16,384 golfers (`configs/experiments/advice_fit.yaml`; generate them first).

**Test** on 8,192 golfers used for nothing before (`advice_test.yaml`, one-off run). Cells are average stated / truly helped.

| Whole sessions, from shots | Under 35%: before | After | 65% and up: before | After |
|---|---|---|---|---|
| All candidates | 25 / 25 | 25 / 22 | 74 / 74 | 74 / 77 |
| Other head, same loft | 28 / 32 | 26 / 26 | 72 / 69 | 73 / 75 |
| drivers, hit | 26 / 26 | 26 / 17 (137) | 73 / 65 | 74 / 67 (95) |
| drivers, not hit | 28 / 33 | 26 / 30 (166) | 69 / 70 | 71 / 71 (52) |
| irons, hit | 26 / 33 | 26 / 26 (173) | 73 / 72 | 74 / 83 (109) |
| irons, not hit | 30 / 37 | 26 / 30 (186) | 71 / 67 | 73 / 76 (70) |

In brackets, the number of cases after. Such calls between heads of one loft fell from 1,593 to 988. The log score rose by 0.040 (2 SE 0.004); on
sessions cut short by 0.044, from averages by 0.042.

| Step | Share | Helps | Helps by the margin | About the same | Hurts by the margin |
|---|---|---|---|---|---|
| Likely helps | 3% | 86 / 86 | 78 / 79 | 12 / 11 | 10 / 10 |
| Leans toward helping | 10% | 71 / 74 | 56 / 61 | 26 / 23 | 19 / 16 |
| Neutral | 69% | 49 / 49 | 30 / 29 | 37 / 39 | 32 / 32 |
| Leans toward hurting | 14% | 29 / 26 | 20 / 17 | 23 / 22 | 58 / 61 |
| Likely hurts | 5% | 13 / 13 | 10 / 9 | 11 / 12 | 79 / 79 |

1. *The driver fault was smaller than it looked.* The first look said 13% where 24% were helped for drivers of one loft that the golfer had
   hit; on fresh golfers the old odds for those said 26% and 26% were helped. The fault was real for irons and for clubs not hit.
2. *It is now a little too cautious.* Leaning calls are right about 3 points more often than stated. It shows most when nothing is known to differ
   but the results do: for other-head drivers with raw predictions below -0.02, 29% stated, 22% helped (76 cases, which include
   golfers it was fitted on). Trusting large predictions more did not cure it.
3. *Asking both ways* on 3,272 pairs the golfer had hit: Brier score 0.2128 against 0.2150 one way, and by step 13 / 11, 29 / 20, 49 / 49, 71 / 74,
   87 / 88. For heads of one loft there was no gain in accuracy (0.2289 against 0.2286); what it buys is an answer that does not depend on a
   label. Asked one way, each club of a pair beats the other in 14% of pairs, before and after the refit.
4. *The adaptation prior still matters.* With it twice as variable (4,096 golfers), likely hurts says 13% and 19% are helped, likely helps 87% and 81%.

All of this is on simulated golfers.

## Replaying a fitting club by club (after Phase 8)

**What.** `scripts/replay.py` takes a typed session and, after each club, shows for every club, hit or not: how much farther it carries than
the first one, with an 80% range, and the odds (`replay.py`, A-121). In a fitting the first club is the golfer's own and the odds are that
another helps, is about the same or hurts. In a club test they are that either club is better or neither is (next section). It writes a
chart and the same numbers as text to `runs/replay/`. Gaps, not distances, because the network's distances run short on real golfers.

**Carry ranges.** `scripts/fit_gaps.py` calibrates the predicted gap in average carry as the advice calibrates the gain, for shots
and for averages (`artifacts/carry_gap.json`, `carry_gap_averages.json`). Truth is now the average of 4,096 paired shots (`TaskBatch.true_carry`);
averages of the 64 reference shots are too noisy, with an error of 2 to 4 yd in a gap. Fitted on 16,384 golfers, tested on 8,192 others:

| Whole sessions, from shots | 80% range, median | True gap inside it | Typical miss | Of the shown averages |
|---|---|---|---|---|
| All candidates | ±3.9 yd | 79% | 2.7 yd | |
| Drivers | ±4.6 | 79% | 3.2 | |
| Irons | ±3.4 | 79% | 2.4 | |
| Only the current club hit | ±4.0 | 79% | 2.9 | |
| Candidate hit | ±3.7 | 79% | 2.5 | 7.8 |
| Drives in the network's top bin | ±5.9 | 70% | 5.1 | 9.1 |
| All, adaptation twice as variable | ±3.9 | 62% | 4.6 | 8.1 where hit (ours 4.0) |

1. *Hitting a club narrows its gap little:* ±4.0 yd before and ±3.7 after, over all candidates. What the shots mostly teach is the golfer.
2. *Shown averages mislead.* Where both clubs were hit, the difference between the averages on the screen misses the true gap by 7.8 yd, ours by 2.5.
   This leans on the prior for how much clubs differ, and on simulated golfers. For the ranges on real ones see the next section.
3. *From averages* the ranges are ±4.0 yd and hold 79%; with adaptation twice as variable about 62%.
4. *Drives past about 265 yd* are too poorly told apart; the tool warns.

## Club tests, head to head (after Phase 8)

**Why.** Most videos have no baseline: two clubs, neither of them the golfer's own. "Which is better" needs none; only "should he change"
does. But the network takes one club as the golfer's own, and its calibration was fitted to golfers who have one.

**What.** `compare` puts two clubs head to head: A better, about the same, B better, by the usual 0.01 strokes. Its calibrations
(`ClubTests`; `artifacts/club_tests.json`, `club_tests_averages.json`) are fitted to simulated club tests (`tasks/club_tests.py`, A-122): the
golfer's own club is hidden and one of the others is called club A.

- *Both hit:* it is asked both ways and half the difference is calibrated, so swapping the clubs mirrors the answer exactly.
- *One hit:* it can be asked one way only. The network then favors the club called current by 0.004 strokes and 1.4 yd with drivers, 0.007 and
  0.5 yd with irons, on average. That is taken off, by kind of club, head and share of unknown specs.

**Test.** Fitted on 26,660 tests from 6,665 golfers, tested on 6,135 others (`club_tests_check.yaml`). Whole sessions, from shots:

| | Leaning calls: said / right | Gain in its 80% range | Carry gap in its 80% range | Range, median |
|---|---|---|---|---|
| Both hit: own-club calibration, one way | 76 / 78 | 75% | 77% | ±4.9 yd |
| Both hit: now | 76 / 77 | 79% | 80% | ±5.3 |
| Second not hit: own-club calibration | 75 / 73 | 73% | 73% | ±5.1 |
| Second not hit: now | 73 / 74 | 80% | 80% | ±6.2 |
| Both hit, adaptation twice as variable | 77 / 76 | 62% | 65% | ±5.5 |
| Second not hit, adaptation twice as variable | 74 / 69 | 61% | 61% | ±6.2 |

1. *The ranges were the fault, not the odds.* With two clubs to adapt to there is more to be unsure of. From averages the ranges now hold 79 to 81%.
2. *With both hit,* our typical miss on the true gap is 3.5 yd, that of the averages on the screen 8.7. This leans on the prior for how much clubs
   differ.
3. *Fast drivers are still off.* In the network's top bin (past about 265 yd) the carry range holds 56 to 77% (about 90 tests a cell), and a
   club not yet hit is put too short. The tool warns.
4. *If golfers adapted twice as variably as assumed,* the ranges would hold about 60 to 65%. This is a what-if, not a finding: the real golfers in
   the videos fit the prior as it is about 3 times better.
5. *It speaks of the golfer hitting,* not of a viewer who owns one of the clubs.

**On real golfers.** The table is on simulated golfers. In the five video comparisons with every shot, from three golfers, four of the gaps in average
carry fell in the 80% range predicted before the second club was hit, and the fifth was no more than ordinary shot noise. That is some support for
the carry ranges, and little: about 30 to 50 golfers would settle it. The odds are still checked on simulated golfers only. See "Do the carry
ranges hold on these golfers?" in `docs/video_screening.md`.

**Three or more clubs** (2026-12-29). With three or more clubs hit, `compare` also says where each stands: its chance of being the best and of
being the worst (by strokes, by however little), and what it is expected to gain on the average of the clubs hit. The network is not asked
anything new. `standings` joins the calibrated head-to-heads: the spreads of all the differences between the clubs fix how their values vary
together, and 100,000 seeded draws count how often each comes out first and last. The joint shape, a Student t with one shared tail, is our
choice (A-140). The clubs are listed by expected gain: a club can be the likeliest best and the likeliest worst at once. Clubs nobody hit are left out. So is the whole block when two of the clubs are the same one.

`scripts/check_best_club.py` tests it on simulated golfers who hit three clubs, none of them their own. Nothing was fitted to them. Whole
sessions, 5,800 golfers a row:

| | Favorite: said / truly the best | Longest average carry: truly the best |
|---|---|---|
| Phase 8 network, shots | 53 / 54 | 38% |
| Phase 8 network, averages | 51 / 52 | 38% |
| Phase 8 network, adaptation twice as variable | 55 / 53 | 41% |
| v2 network, shots, on its own prior | 57 / 59 | 36% |

What a choice is worth, Phase 8 network, from shots (the 4,719 golfers whose monitor gives carry), against the average of the three clubs:

| Club taken | True gain per 100 shots | Truly the best / worst | Middle 80% of golfers |
|---|---|---|---|
| At random | 0 | 33 / 33% | -5.0 to +4.9 |
| Longest average carry | +0.6 | 38 / 29% | -4.2 to +5.5 |
| The favorite (highest chance of being the best) | +2.1 | 54 / 19% | -2.1 to +7.6 |
| The highest expected gain | +2.2 | 54 / 18% | -1.9 to +7.6 |
| The truly best | +4.0 | 100 / 0% | +0.6 to +8.9 |

1. *The numbers mean what they say.* On shots, chances of being best or worst hold to within about 3 points in every tenth, and the expected
   gain to within 0.4 strokes per 100. From averages, chances of being the best under 10% (6% stated) come true about 9% of the time. With
   adaptation twice as variable, chances of 70 to 80% are about 6 points too high.
2. *Clubs hit 3 to 10 times each rarely settle it,* and the favorite is truly the best about half the time. It still pays: the favorite beats
   the average of the three for 71% of golfers. At under 45% stated it gains 0.5 per 100 shots; at over 70%, 6.8.
3. *Drivers gain little:* 0.8 per 100 drives, against 0.5 for the longest carry; with adaptation twice as variable the two are level.
4. *It judges strokes.* Irons earn nothing for distance, so the longest iron is the best no more often than chance, and part of the irons' gain
   over taking the longest (3.1 against 0.6) is that choice of score.

## Future work

**How much session does a fitting need: what is left.** "Session size" answers it for the exact
Tier S posterior, and Phase 7 shows the PFN reaches the same shares on multi-club sessions. Still
open: the PFN on the session-size study's longer designs; probes that change one field; a swing
count per spec change (0.5 deg of loft, one flex step); sessions of 90+ shots with one club for the
sampler; and a check on real crossover data.

**Can a language model pick the club?** (logged 2026-12-23, not run.) Give a general LLM the same
held-out Phase 5 sessions as text (context shots, club specs, candidates) and score its picks as
every other rule is scored: regret and share of the best gain, paired with the PFN's. Reference
points on Tier S / Tier F: specs only 35% / 34%, PFN 47% / 47%, keep club A 0%. Decide before
running: the model and version, the prompt, whether it may write and run code (report the two
cases separately), and the number of tasks. Until it is run, "an LLM cannot do this" is an
argument, not a result.

**What does one golfer's prediction cost?** (logged 2026-12-23, partly run 2026-12-27.) One session with four clubs,
median of 200 on this Mac's CPU: 2.1 ms for the Phase 8 network (90th percentile 2.2, first call 18) and 2.0 ms for CatBoost
with its summary. TabPFN-4 is quoted at 93,008 tokens a model, 23,252 with a cached table; its time for one golfer is
not measured. The original plan: Time a single session with
four candidates on the PFN (local) and on TabPFN-4 through the API with its 10,000- and
100,000-session tables: median and 90th percentile over repeated calls, first call reported
separately, network time included for the API, tokens per request alongside. Phase 6 recorded only
batch totals (`tabpfn_seconds` in each run's `metrics.json`), which do not give a per-golfer time.

**Do our golfers hit it far enough?** (logged 2026-12-26; club speed settled the same day, see "Speed spread" below.)
Simulated distances fall short of some published ones, women's most of all, and the network learns from
these golfers. From `scripts/phase1_gate.py` on 2026-12-26 (simulated / published, yd; neither source was
fitted):

| Check | Handicap: distance |
|---|---|
| Driver total, women, Arccos | 2.5: 191 / 220, 7.5: 169 / 206, 12.5: 150 / 195, 17.5: 135 / 178 |
| Driver total, men, Arccos | 2.5: 241 / 244, 7.5: 222 / 234, 12.5: 206 / 223, 17.5: 193 / 212, 22.5: 182 / 199 |
| 7-iron carry, men, best 2 of 5, Yang 2024 | 4.3: 155 / 189, 29.1: 116 / 158 |

*It may not be all ours.* The simulator follows R22-01, which disagrees with Arccos by about 40 yd for women
at the same handicap. The sources also count differently: R22-01 every monitored shot, mishits included;
Arccos on-course totals; Yang 10 golfers a group. Given LPGA launch conditions the flight model carries
within 2 yd of published, so club speed by handicap and strike are the first suspects, not flight.

*To do:*
- find more sources of club speed and distance by handicap and sex, and open the Arccos report itself (we have
  a reprint). For 7-irons, start with Shot Scope and Arccos: seen only in search summaries, which disagree on
  whether Shot Scope's figures are carry or total;
- compare like with like: carry or total, every shot or good ones, on course or on a monitor;
- decide which source sets club speed by handicap and sex, or widen the prior to cover both, and say why. Then
  refit in the usual order (population, physics, outcomes);
- check whether it matters for advice: score the current network on golfers with the higher club speeds, as a
  prior shift.

*Done when:* each remaining gap is either inside a stated tolerance or put down to a named difference
between sources, for women as well as men.

*Speed spread* (2026-12-26, A-108). A third source was already in the repo: TrackMan's Combine averages. The
three disagree, most of all about women, so golfers now follow their average and the disagreement widens the
spread. Driver club speed, mph, at handicaps 0 / 10 / 20:

| | R22-01 (used before) | TrackMan | Shanghai, 33 tuning | Now | Added sd, log |
|---|---|---|---|---|---|
| Men | 104 / 94 / 87 | 108 / 97 / 90 | 110 / 99 / 91 | 107 / 97 / 90 | 0.027 |
| Women | 87 / 75 / 66 | 91 / 83 / 77 | 90 / 87 / 84 | 89 / 81 / 75 | 0.078 |

Within a source, golfers of equal handicap still differ by 0.096. Leaving out Shanghai's zero-handicap golfers, mostly
professionals whose true handicap may be better, moves its level by less than 0.3 mph. Mishits, turf and
scatter are still fitted to R22-01, now with golfers at R22-01's own speeds (`Population.of_source`), so no
other constant moved and the emulator stands.

Driving distance on Arccos, never fitted (before / now / Arccos, yd): men 2.5: 239 / 248 / 244, 7.5: 221 / 229 / 234,
12.5: 206 / 213 / 223, 17.5: 192 / 199 / 212, 22.5: 179 / 185 / 199; women 2.5: 191 / 201 / 220, 7.5: 169 / 185 / 206,
12.5: 152 / 172 / 195, 17.5: 138 / 161 / 178. The test's band is back to 20 yd for men and now covers women, at 27.

*What is left.* On the 33 tuning golfers club speed is within about 4 mph, except women at handicaps 9-16, still 5 to 8
slow. Drives carry 13 to 43 yd short: most of these golfers hit up on the ball, with 450 to 750 rpm less spin and a
better smash factor. That is delivery and strike, not speed.

*The current network on these golfers* (4,096, paired with the scores under "Bounce fix"; not retrained): advice
captures 41% of the best gain (40% after the bounce fix, 42% on the simulator it was trained on), 20% of changes
hurt (19%, 19%), 80% intervals hold 79.2% of carries. Women 41% (38%, 41%) with 20% hurting (18%, 17%); drivers are
the weak spot, where a stated 74% chance of helping comes true 70% of the time.

*Does it matter for advice? Not measurably* (2026-12-26). `scripts/longer_golfers.py` scores
`phase7_tier_f_train` and its saved advice calibration, both unchanged, on 4,096 golfers from the current prior and
on the same draws under three shifts (`configs/experiments/longer_golfers.yaml`, `configs/shifts/`), set from
the 33 Shanghai tuning golfers. The holdout was not used.

| | Current prior | Faster (their club speed) | Faster, and their mean delivery | Longest (speed raised until drives carry as far) |
|---|---|---|---|---|
| Driver carry, men / women, yd | 178 / 102 | 191 / 143 | 190 / 145 | 206 / 159 |
| Share of best gain, highest prediction | 50% | 52% (+2 ± 1) | 53% (+3 ± 1) | 53% (+3 ± 1) |
| Share of best gain, advice | 42% | 45% (+3 ± 1) | 43% (+1 ± 1) | 45% (+3 ± 1) |
| Changes that hurt | 19% | 19% | 19% | 19% |
| 80% carry intervals, lowest group | 80.3% | 80.0% | 79.8% | 79.8% |
| Men's driver carry, bias, yd | +2.1 | +4.8 | +6.8 | +10.3 |
| True gain inside its 80% range | 77% | 75% | 74% | 74% |

1. No group (sex, handicap band, driver, irons) loses share beyond its error. Changes are paired, +/- one SE.
2. What does degrade: men's drives are predicted 5 to 10 yd long, and advice is a little too sure with drivers
   (stated 74-75%, helped 70%).
3. It does not explain the misses on real golfers. Here irons are unbiased and driver intervals hold; on
   CaddieSet irons came out 7 to 10 yd short and driver intervals held 66 to 72%.
4. *The iron gaps are a separate question.* These shifts widen the 5-iron to 9-iron gap by only 3 to 10 yd of the
   19 to 24 missing. See "Why are our iron gaps narrow?" below.
5. *Limits.* A share that holds up is not proof that a network trained on such golfers would do no better. Women
   past handicap 16 are extrapolated.

*Why are our iron gaps narrow?* (2026-12-26; the 33 tuning golfers only, one-off checks, scripts not kept.) From
5-iron to 9-iron we give 20 yd and they give 41. Swapping their mean readings for ours one at a time (Shapley
average over the order) splits the missing 22 yd:

| Part | yd | What it is |
|---|---|---|
| Flight model | 8.7 | Given their own launch, our 5-iron lands 4 short and our 9-iron 5 long |
| Smash factor | 6.3 | Their 5-iron keeps more ball speed (men 1.44, women 1.43); with the 9-iron we agree |
| Spread of our shots | 3.9 | Poor shots cost our 5-iron 6 yd of average carry, our 9-iron 2 |
| Launch angle | 2.8 | Our 5-iron launches low |
| Club speed, spin | 0.0 | Speed makes ours short with every iron alike |

1. *The flight error has a pattern: short at low spin, long at high spin.* Same direction in the PGA table (5-iron
   -5, 9-iron +1), the LPGA table (-8, +3), Shanghai (-4, +5), the R50 (-12 at the lowest spin, +2 at the highest) and
   the 413 driver shots a TrackMan followed to landing (-5 below 2,500 rpm, +2 above 5,500).
2. *Freeing two more constants removes about half of it.* Refitting cd_0 and cl_0 as well as the three extension
   terms, to the PGA rows and the tuning golfers, takes the Shanghai part from 8.7 to 4.8 yd. LPGA carry, held out,
   improves from 4.5 to 3.9 yd rms; the R50 improves; PGA stays at 4.4; shots followed to landing go from about
   2 yd short to 2 long. Closing it fully puts the PGA 8-iron to wedge 6 to 11 yd short, so no version of this formula
   fits both. cd_0 and cl_0 would then no longer be the values printed in us6186002-aero (A-010).
3. *Smash, launch and spread point to contact.* Our irons are struck about 7 mm below centre on average, which
   costs the 5-iron 0.04 of smash and the 9-iron 0.03. Not stronger lofts: those would launch lower, and theirs
   launch higher. But R22-01 measured low strikes, its origin is unstated, and Shanghai kept only valid shots, so
   which is right for ordinary golfers is open.
4. *It hardly matters for the advice as scored.* `iron_distance_credit` is 0, so an iron is judged by its misses
   around its own average, not by how far it goes. The network and advice, unchanged, on 1,536 iron golfers, paired:

| | Current | Flight error closed | And centred strikes, faster swings |
|---|---|---|---|
| 5-iron to 9-iron gap, men / women, yd (real 44 / 37) | 23 / 16 | 28 / 19 | 33 / 27 |
| 8-iron carry lost per degree of loft, yd | 0.6 | 1.0 | 1.5 |
| Share of best gain, highest prediction | 55% | 56% (+1 ± 0) | 52% (-3 ± 1) |
| Share of best gain, advice | 50% | 50% (+0 ± 1) | 49% (-1 ± 1) |
| Changes that hurt | 19% | 19% (+0 ± 1) | 22% (+2 ± 1) |
| 80% carry intervals | 80.6% | 76.5% | 77.7% |

5. *It does matter for predicted carry,* and would for advice if distance were credited: what a degree of loft is
   worth more than doubles. About half of the gap is still open in the last column.
6. *Fat shots matter much more.* Raising strikes 8 mm without moving `fat_height` (a guess, 8 mm) makes 15% of
   7-irons fat instead of 3%, and the highest prediction falls to 41% of the best gain, with 27% of changes
   hurting. How often golfers hit it fat deserves a source before iron gaps do. (Found: "Iron strikes and fat
   shots" below.)

*Flight refit* (2026-12-26). Two offsets for a modern ball, cd_0_ext and cl_0_ext, join the three extension terms
(A-107), so the constants printed in the patent stay as printed. Fitted to the PGA rows and to
`configs/benchmarks/shanghai_tune.yaml` (33 tuning golfers, by sex and club, `scripts/shanghai_benchmark.py`).
Then `calibrate_physics.py` and `calibrate_outcomes.py` (settled after one round; only the turf and the fat-shot
cost moved, slightly; `calibrate_population.py` does not depend on flight) and the emulator (99% of carries within
0.4 yd). Ours minus published or measured carry, yd:

| | Role | Before | After |
|---|---|---|---|
| PGA table, rms | fit | 4.3 | 4.5 |
| 5-iron to 9-iron gap from their own launch, 33 golfers | fit | -9 men, -8 women | -6 men, -5 women |
| LPGA table, rms | held out | 4.5 | 3.9 |
| TrackMan drives followed to landing, premium ball, median | held out | -1.2 | +0.9 |
| TrackMan drives, computed carry, median | held out | -9.2 | -7.1 |
| Garmin R50 at logged density, medians by session | held out | -6.1 to -9.1 | -4.4 to -6.6 |

Simulated golfers' own 5-iron to 9-iron gap widens by only 1 to 3 yd; contact and launch are the rest. The
current PFN, trained on the old flight, still advises as well on the new one (4,096 golfers, paired: advice
captures 44% of the best gain against 42%, 18% of changes hurt against 19%), with 80% carry intervals at 79.1%
against 80.8%. Results above this paragraph, and the shifts in `longer_golfers.yaml`, used the old flight.

*Bounce fix* (2026-12-26). Our turf tilt grew with the landing angle from the ground. Penner measures it from the
vertical (p. 934), so steep shots met too much tilt and shallow ones too little; the formula had been
written from memory. Found by another session comparing open-source simulators, and checked against the
paper. The old fit hid it with constants far from his: a power of 2.3 and rolling friction of 1.31. Corrected, the
fit lands near his (17.1 deg against 15.4, power 0.82 against 1) and his rolling friction of 0.131 is kept as
printed. A ball that has stopped bouncing is now also left alone while others in its batch bounce. Run against
published, rms yd:

| | Role | Before | After |
|---|---|---|---|
| R22-01 men, driver and 6-iron | fit | 4.7 | 2.8 |
| R22-01 women, driver and 6-iron | held out | 3.6 | 3.5 |
| PGA TOUR average line, landing at 32-45 deg | held out | 6.9 | 4.7 |
| USGA 2019 test, landing at 12-36 deg | held out | 19.2 | 13.7 |

Still short of the USGA test on landings below 24 deg (41 yd against 60 at 16 deg), which only low, slow drives make,
and the tour men's average 6-iron runs 7 yd against 14 (2 before). The dimple project's turf formula, refitted the
same way, does worse (men 6.4, tour line 12.2).

Men's simulated drives moved away from Arccos's on-course totals (17.5 handicap: 196 to 192 yd against 212) and
toward R22-01's (190), so that test's band went from 20 to 25 yd. Emulator total distance: 99% within 0.6 yd.

The network learned the old bounce, and on the corrected one its advice captures 40% of the best gain (44% before
the fix, 42% on the simulator it was trained on), with 19% of changes hurting (18%, 19%). The loss is in irons
(49% to 45%), and carry forecasts are unaffected. The retrain should recover it.


*Iron strikes and fat shots* (2026-12-26, A-084). A source now says how often irons are hit fat:
`corke-2021-mishits`, 96 golfers and 1,127 5-irons from natural turf with motion capture. About a third of shots
met the turf at or before the ball, more among good players, and shallow contact cost almost nothing. Ours were
fat 0.5 to 6% of the time and lost 16% of speed per mm. Now the loss starts at first contact and grows as depth
to the power 1.5.

| 5-irons by handicap | Under 6 | 6-12 | Over 12 |
|---|---|---|---|
| Fat, simulated / study | 33.5 / 33.6% | 30.5 / 30.6% | 26.5 / 24.8% |
| Thin, simulated / study | 1.5 / 2.6% | 6.8 / 6.2% | 15.0 / 14.9% |

Two numbers, the heights where fat and thin begin, are fitted to these six shares; the spread of strikes by
handicap is not. Not fitted, and agreeing:

- fat and thin begin 14 mm apart on our face, about 13 mm in the study's charts;
- a thin strike loses speed as in the study, within about 2%;
- R22-01's 6-iron smash factors, within 0.01 at every handicap and both sexes.

What disagrees is R22-01's spread of 6-iron carry, once used to fit the cost of a fat shot and now a holdout. Good
men spread too much (29 yd against 23) and the weakest too little (33 against 48; 37 before). A steeper cost only
trades one for the other. The test on the weakest men went from 30% to 35%. The study removed tops, shanks and
outliers and has few weak golfers, so it says least about them.

*A loose end in the physics fit, closed.* TrackMan's tour men had a strike height of their own, which the
simulator never used. Once turf costs speed, that let the fit make irons too lively (ball speed 3 mph and spin 5
to 11% high for the simulator's tour men), which a test caught. They now share R22-01's height, and the height
of turf contact moves with the fitted origin of those heights (now 11 mm above the sweet spot, a guess).

*What it changes.* The 5-iron to 9-iron gap hardly moves: women 23/21/19 yd, men 32/26/25, against 44/35/34 and
49/45/39. The network, unchanged, on 4,096 golfers, paired (points from the simulator it was trained on, ± se):

| | Trained on | Speed spread | And strikes |
|---|---|---|---|
| Share of best gain, advice | 42% | 41% (-1 ± 1) | 41% (-1 ± 1) |
| Changes that hurt | 19% | 20% (+1 ± 1) | 22% (+3 ± 1) |
| Changes that hurt, irons | 18% | 19% (+1 ± 1) | 21% (+4 ± 1) |
| 80% iron carry intervals | 80.5% | 79.0% | 77.6% |
| Confident changes: stated / helped | 77 / 78% | 77 / 76% | 77 / 75% |

So the retrain matters a little more for irons. Not settled: how the spread of strikes divides between golfers
and shots, and whether sole and bounce save fat shots (A-086), which now touches a third of iron shots.

*Driver delivery* (2026-12-26, A-109). Why do the 33 tuning golfers drive it 14 to 42 yd farther? Given their
club speed, attack angle and launch, with centred strikes, our impact model returns their ball speed over club
speed within 0.02 and, in four of six groups, their spin within 120 rpm. So the difference is in delivery, not
impact. Their attack angle averages +2 deg; ours was -1 to -2, which is TrackMan's Combine users alone. R22-01,
already in the repo, has amateur men at +0.4 to +0.9 in three categories of four. A search found no other source
that gives it by handicap.

*Changed,* as for club speed:

| Less TrackMan's, same handicap | R22-01 | TrackMan | Shanghai | Average (now) | Sd, added to the spread |
|---|---|---|---|---|---|
| Men, deg | +1.9 | 0 | +3.0 | +1.6 | 1.5 |
| Women, deg | +2.1 | 0 | +3.9 | +2.0 | 1.9 |

*And a guess replaced.* We had golfers deliver 0.6 deg more loft per degree they hit up. Across the 33, launch
hardly rises with attack angle and spin falls, which through our impact model means 0.18 +/- 0.12. It matters
for fitting, since it sets which golfers have too much loft and spin.

*Not fitted, and better:* mean driver spin is within about 130 rpm of the three sources' average at handicaps 2.5
to 12.5, both sexes; men's pooled spread of launch angle is closer to R22-01's in all four categories and of spin
in three. *Not better:* golfers' mean spins differ more than among the 33 (sd 890 rpm against 605 for men).

*Distance hardly moves* (0 to 2 yd): in our flight, less spin and more ball speed roughly cancel at these launch
conditions. Carry against the 33, simulated / real: women 187/200, 168/195, 149/190; men 237/258, 215/244,
195/209. What is left:

- the averaging itself: they swing faster (women over 3 handicap, men 3-8) and strike it better than the other
  two sources' golfers, up to 24 and 10 yd;
- 10 to 22 yd that mean launch does not explain: flight up to 8 yd short, and misses. Theirs are 5 "valid"
  shots, ours are every shot;
- Arccos, women: still 16 to 21 yd short. Men: 3 long to 14 short.

Two test limits moved: smash factor for R22-01's men, 0.03 to 0.035 (their spin is higher than their own attack
angle, loft and strike height give in our model), and a new test of launch and spin spread is set at 30%, since
women's spin spread is a quarter short.

*The network,* unchanged, on the same 4,096 golfers: advice captures 41% of the best gain (41% before this step, 42%
where it was trained), 22% of changes hurt (22%, 19%). With drivers, changes it is 74% sure of help 69% of the
time (70%, 73%), and mean carry is predicted 2.7 yd long (2.1, 1.6). 80% carry intervals hold 78%.

*The one look at the holdout* (2026-12-26, `scripts/holdout_check.py`; marks committed first, in e50527a). Golfers
as they were after the flight and bounce fixes, against now, on the 16 Shanghai golfers never tuned on. Each real
golfer's 5-shot average is scored against 500 simulated golfers of the same sex and handicap. Every mark passed:

| | Driver, before | Driver, now | Irons, before | Irons, now |
|---|---|---|---|---|
| CRPS, ratio to before (90% interval) | 1 | 0.76 (0.73-0.80) | 1 | 0.87 (0.84-0.92) |
| Worst single ratio | | 0.99, launch | | 1.00, attack |
| Real golfers inside the 80% interval, mean of six quantities | 64% | 88% | 81% | 92% |
| Club speed, mean gap, mph | -6.5 | -2.5 | -5.0 | -1.7 |
| Attack angle, deg | -3.0 | -1.2 | +0.9 | +0.9 |
| Spin, rpm | +662 | +531 | -772 | -527 |
| Carry, yd | -39 | -27 | -20 | -13 |

The gains match those on the 33 tuning golfers (0.78 and 0.89), so there is no sign of overfitting to them. It
does not show the golfers are right: they are still short, driver smash is 0.03 low with 56% inside its interval,
iron launch is 2 deg low, and 88 to 92% inside 80% intervals means our golfers now differ somewhat too much,
which is the price of averaging sources that disagree. Same study, so it says nothing of other populations. **The
holdout is spent:** later golfer changes need new real golfers to be judged on.

**What do real launch monitors report?** (logged 2026-12-26; Part 1 surveyed, see `docs/monitors.md`; Part 2 built the same day, "What the network is told" above; not yet trained.) The network should read any
monitor as a partial view of the same swing, but it has trained on three mixes of readings (camera 14,
radar 12, ball-only 8), all three written from judgment (A-060 to A-063).

*Why it matters.* A one-off check hid readings from `phase7_tier_f_train` on the 4,096 Phase 7 Tier F
golfers, leaving the monitor label as it was (script not kept; ranges are over the three classes, and
the 80% intervals are for carry with candidates other than club A):

| Readings | 80% carry intervals hold | Share of best gain |
|---|---|---|
| As trained | 81% | 50-54% |
| No spin rate or axis | 65-73% | 46-49% |
| No carry or lateral | 67-69% | 47-51% |
| Ball speed and carry only | 31-37% | 13-17% |

Club choice mostly survives one missing group of readings. The intervals do not: they should widen,
and instead they hold too few shots.

*Part 1, survey.* For each common device (start with TrackMan, GCQuad, SkyTrak, Square and Rapsodo),
record from its manual or a real export, never from memory: which fields it reports, by model, mode
and paid add-on; whether each is measured, calculated or assumed; its units, sign convention and
reference point (for example, whether path and face are to the target line); and any published error.
Each source goes in `docs/sources.md`. The result replaces the three classes with sourced device
profiles in `configs/monitors/`.

*What real files show so far* (2026-12-26; TrackMan is `blackmore-2021-trackman`, R50 is
`blummer-2025-r50`). Share of shots with each reading, against the class each would be read as:

| | TrackMan | Our `radar` | R50 | Our `camera` |
|---|---|---|---|---|
| Ball speed, launch, direction, spin | 100% | all | 98-100% | all |
| Spin axis | 91% | all | 100% | all |
| Club speed | 94% | all | 91% | all |
| Attack angle, path | 86% | all | 89% | all |
| Face angle | 89% | all | 92% | all |
| Dynamic loft | 89% | all | no column | all |
| Strike location | 23% | never | no column | all |
| Total, apex | 100% | no slot | 100% | no slot |
| Descent angle | 100% | no slot | no column | no slot |

- Readings go missing shot by shot, several at once (6% of TrackMan shots lack all club data and spin
  axis). In training a class reports the same readings on every shot.
- `radar` takes carry as measured, but most of the TrackMan shots were followed for under a fifth of
  their carry ("Public data"). Indoors its carry is computed too.

*What the survey found* (`docs/monitors.md`; TrackMan, GCQuad, SkyTrak, Square, Rapsodo, Garmin R50):
- What is reported depends on the setup as much as the device: ball type, club stickers, indoors or out.
- Some readings are estimates that repeat others. Square marks face angle and dynamic loft as estimated,
  and spin too with a normal ball. Training treats every reading as its own measurement.
- Consumer club readings are noisier than any of our classes assume (Rapsodo path and attack, about 1.3 deg).

*Part 2, randomness.* Train on those profiles plus random subsets of readings and a spread of error
sizes, so a device nobody listed is still familiar ground. The questions were:
- how the monitor label works for an unlisted device (an "unknown" label, or no label at all);
- which extra fields to give a slot in the same retrain; a field with no slot cannot be read, and adding one
  later means retraining.

*Decided* (2026-12-26, agreed by the owner; built the same day):
- drop the monitor label. Give each reading a state instead: missing, measured, estimated, or present but
  origin unknown. An unlisted device then needs no label of its own.
- add apex only. Total and descent angle are nearly fixed by the launch (90 to 99% and 88 to 97% of
  variance; total is 75% in one 78-shot file), and smash factor is a ratio of two slots we have. Apex is
  mostly fixed too, but helps when spin is missing.
- simulate estimates as estimates, computed from the other noisy readings, not from the true swing.
- drop readings in groups, shot by shot and for whole sessions, and draw error sizes from a range that covers
  consumer devices and the lab comparison in `docs/monitors.md`, with offsets that can differ by club. Club
  readings today are assumed several times too precise.
- teach the loader about zeros that mean missing, and summary rows (Square writes both).

*Done when:* on mixes of readings held out of training, 80% intervals hold about 80% of shots, club
choice on the current mixes is no worse, and a real export from an unlisted device loads through a
column mapping with no code change. Combine it with the retrain already due for the iron spread.

**Can an open tabular model be taught golf?** (logged 2026-12-26, not started.) Phase 6 gave TabPFN its golf
in the prompt, a table of simulated sessions with every request. Fine-tuning would put it in the
weights instead. Candidate: TabICLv2 (https://github.com/soda-inria/tabicl; code and weights BSD-3-Clause,
regression, fine-tuning and pre-training code public). Fallback: Mitra-v2 (arXiv 2609.04540; its abstract
says Apache-2.0, repository not checked). An optional comparison arm, like TabPFN: core code never imports it.

In order, each step only if the one before justifies it:
1. *Baseline.* Retrain the PFN with the launch monitor work above, and regenerate the evaluation sets and
   session tables. Phase 6's tables predate the driver options, multi-club sessions and the iron spread.
2. *TabICLv2 as released,* on the Phase 6 encoding (one row per simulated session), run locally.
3. *Fine-tuned on that table* with TabICL's own regressor fine-tuning. Against step 2, this measures what
   golf in the weights adds; try smaller tables at prediction time too, since not having to send
   100,000 sessions is the main attraction.
4. *Continued pre-training on swing-level tables,* one golfer per table and one swing per row. Only if step 3
   comes close to the PFN, or a second golf question could share the model.

Score every step as Phase 6 did (CRPS, coverage, regret paired with the PFN's), and decide before step 2
what counts as close.

Known obstacles, mostly for step 4:
- TabICL does not use column names and rescales each table, so a spec that never varies in a session loses its
  value (a 9 deg and a 19 deg loft look the same). The PFN has fixed slots in real units.
- The candidate's row has specs but no readings, and TabICL fills missing numbers with the column mean.
  "Measured?" columns would be needed.
- It was pre-trained on 300 or more rows and its authors have not tested fewer; sessions have 10 to 45.
- Mixed precedent: continued pre-training on chosen synthetic tables beat TabPFN-2.5 on 29 of 35
  engineering datasets (arXiv 2603.04692). TabPFN-Wide (arXiv 2510.06162) kept its general performance,
  but the same recipe did not improve TabICL (the 2025 paper's model, on very wide data).

**On-course club choice.** (logged 2026-12-23, idea only.) Extend the simulator so the same golfer
can be asked "which club from here?", not just "which spec?". The framing carries over from the
monitors: an on-course tracker is one more device that reports a subset of the variables (the club
and where the ball finished, with no delivery or launch), so range sessions and rounds could inform
the same golfer. In order of difficulty:
- the whole bag: contexts and queries across club slots, so 8-iron shots inform the 7-iron. The
  golfer model already ties the irons together; the task generator only asks about variants of the
  club in hand. Wedges are out of scope today (no turf interaction).
- wind, elevation and temperature: known physics, fixed at standard conditions today.
- lie: rough, slope, turf contact. Little data; every shot is from a clean lie today.
- pressure and fatigue: left out, since they would be guesses.

Choosing the club and the aim is a separate step on top of the predictive distributions: lay each
club's spread over the hole and take the lowest expected score. It needs real hole geometry in
place of the template holes (GolfKit's API is one source; read its terms and OpenStreetMap's ODbL
first).

Two problems specific to on-course data: the aim is not recorded, so a miss and a planned line look
the same; and the club is chosen because of the distance, lie and wind, so a golfer's shots with
one club are a selected sample. Both need to be modelled, not cleaned away.

First step, before any of the above: the exact simulator, the bag and wind on a handful of holes,
and count how often the best club differs from the one picked by average carry alone. If it rarely
does, stop there. An export of one golfer's rounds and range sessions would be the first real check.

**Ball choice.** (logged 2026-12-26, idea only.) Let the ball vary as the club does, so the same golfer
can be asked about another ball. Today every shot uses one ball (A-004, A-005). Restitution,
tangential restitution, drag and lift would vary by ball, with sourced ranges, and the ball would
become a field of the context shots and the query. First use: range ball against the ball the golfer
plays, which probably differ more than two premium balls and could bias a fitting.

What prompted it: a one-golfer summary of Kirkland Signature against Titleist Pro V1 on GSPro (an
image of averages dated 2026-12-25, origin not checked, so not a source for any parameter; 70 shots
kept: driver 14 and 10, 7-iron 5 and 21, 60-degree wedge 9 and 11). A one-off check against our
simulator, script not kept:
- *Its carry probably says nothing about ball flight.* Flying each ball's average launch through our
  one-ball model gives nearly the same carry error for both (Kirkland / Pro V1: driver -5.0 / -6.0 yd,
  7-iron +3.3 / +3.3, wedge +3.4 / +3.4), as expected if GSPro flies both alike. Drag and lift need
  measured flight, such as outdoor radar.
- *Most gaps are within swing variation.* The summary gives no spreads, so these standard errors use
  the shot-to-shot sd of simulated men at handicaps 0 and 5. Pro V1 minus Kirkland, driver: smash
  +0.017 (1.9 to 2.4 SE), offline -10.4 yd (2.0 to 2.4), launch -1.1 deg (1.6 to 2.1), spin -119 rpm
  (0.7 to 0.9). 7-iron: every gap under 1 SE; a spin gap above roughly 300 to 400 rpm is unlikely.

A test that could inform the prior: shot-level rows with club delivery, balls alternated at random,
and one outlier rule for both (this one dropped 4 of 25 Pro V1 7-irons and none of 5 Kirklands). A
200 rpm 7-iron spin gap needs about 35 to 55 shots per ball (2.8 SE, about 80% power).

**Blog post: what is a missing value?** (logged 2026-12-28, idea only.) How different approaches treat missing
data, for a general reader, with the launch monitor as the running example: a partial view of a hidden swing.
Four answers:
- *a hole to patch:* impute, then model;
- *a value in its own right:* CatBoost, which can split on "missing";
- *an unknown like any other:* hierarchical Bayes and multiple imputation, which average over it;
- *the same, with the averaging learned in advance:* PFNs, trained on simulated sessions with gaps.

*Point to make.* The divide is between a gap as a problem with the table and the table as a partial view of
something hidden. It is not in the encoding: our network and TabPFN (installed code, up to v3.5) both use a
placeholder and a flag, as ordinary regression has for decades.

*Example.* Ball speed and carry alone, held out of training: 80% intervals for lateral hold 53% of shots for
CatBoost, 79% for the network, 82% for TabPFN-4 and the hierarchical model ("CatBoost and TabPFN-4 comparison").

*Say plainly.* That is one mix, on simulated golfers, and CatBoost and TabPFN-4 saw session summaries, not shots.
On choice, CatBoost on equal data is not clearly behind. A PFN inherits its prior's story about gaps: ours says
they do not depend on how the shot was hit (A-113, a guess). Outside claims need sources opened first.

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
| 7 | Multi-club sessions, driver face angle and CG options, retrain | Phase 5 gate by session design; PFN against the exact posterior |
| 8 | Any launch monitor, unknown specs, unexplained club differences, retrain on the corrected prior | Marks fixed before training (`configs/experiments/phase8_marks.yaml`); PFN against the exact posterior |
