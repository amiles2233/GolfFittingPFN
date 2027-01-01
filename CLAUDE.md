# golfpfn

Research prototype: a prior-data fitted network (PFN, TabPFN family) for golf club fitting.

## Goal

Fitting is a small-data problem (10–25 swings per golfer). We encode golf physics and swing
biomechanics as a generative causal prior, simulate synthetic fitting sessions, and train a
transformer to do amortized Bayesian inference: given a golfer's swings with club A, predict the
outcome distribution (carry, total, lateral, per-shot strokes-gained proxy) for candidate club B.
Phase 1 of the project uses no real data.

The owner is an experienced data scientist (PyMC, PyTorch, causal inference). Skip basics; be
rigorous about assumptions.

## Ground rules

1. **Every physics or biomechanics assumption is recorded in `docs/assumptions.md`** with a source
   id and a confidence level: `well-established`, `plausible`, or `guess`.
2. **Never invent citations.** A source is `VERIFIED` in `docs/sources.md` only after it has been
   opened and the locator (URL, page, table) recorded. Otherwise it is `TODO-verify`. Judgment
   calls with no source use the id `own-judgment` and confidence `guess`.
3. **No hardcoded priors or physical constants in code.** They live in `configs/` as parameters
   with `dist`, `unit`, `source_id`, `confidence`. Tests fail on an unsourced distribution or an
   unregistered source id.
4. **Physics gets sanity tests** against published tour and amateur numbers, with the tolerance
   band and its source stated in the test.
5. **Reproducible.** No global RNG. Pass a `torch.Generator` from `golfpfn.rng.make_generator`.
   A run is determined by one experiment config plus a seed, and stores its config snapshot,
   seeds and git SHA under `runs/`.
6. **Real-data ingestion stays clean.** Everything external enters through the canonical schema
   in `golfpfn.ingest`. Do not guess vendor CSV columns; use a column-mapping config built from a
   real export.
7. **Stop at each phase gate**, report results and open questions, and wait for go-ahead.

## Conventions

- Python 3.12, uv-managed (not the system Anaconda). `uv sync`, `uv run pytest`,
  `uv run ruff check`.
- SI units internally (m, s, kg, rad, rad/s). Convert at the edges with `golfpfn.units`.
- Simulator: batched PyTorch on CPU, float64. Training: MPS, float32. MPS training is not
  bit-reproducible; task generation is.
- All golfers are normalized to right-handed. Positive lateral is right of target.
- Config: plain YAML validated by pydantic. No Hydra.
- Simulator stages are pure functions of tensors, one module per stage in `src/golfpfn/sim/`.
- One commit per phase gate. Remote: github.com/amiles2233/GolfFittingPFN (public), origin over SSH.
- TabPFN is an optional comparison arm. Core code never imports it. Read
  `docs/tabpfn_license.md` before adding it as a dependency.

## Where things are

- `docs/design.md`: locked decisions, modelling assumptions, tier definitions, phase plan.
- `docs/assumptions.md`, `docs/sources.md`: the assumption ledger and bibliography.
- `docs/monitors.md`: what real launch monitors report, and how their exports write it.
- `docs/simulator_research.md`, `docs/simulator_evidence.md`, `docs/simulator_ranking.md`,
  `docs/simulator_v2_design.md`, `docs/simulator_v2_results.md`: simulator v2, from the brief to the
  results. `docs/overnight_log.md` is the log of the run that built it.
- `docs/next_steps.md`: what to try next, and why.
- `configs/`: priors, physics, monitors, utility, model, experiments.
- `src/golfpfn/`: `sim/`, `utility/`, `tasks/`, `models/`, `eval/`, `ingest/`.

## Status

Phases 1 (simulator), 2 (strokes gained, flight emulator, task generator, ingestion schema), 3
(PyMC reference posterior on Tier S), 4 (the PFN on Tier S and Tier F), 5 (evaluation), 6
(TabPFN comparison) and 7 (multi-club sessions, driver face angle and CG options, PFN retrained)
are complete. The prior has since been corrected for iron spread ("Iron spread" in
`docs/design.md`); the flight model has been refitted and the
bounce model corrected ("Flight refit" there); club speed now averages three sources ("Speed spread" there); fat
iron shots now follow a study on turf ("Iron strikes and fat shots" there); driver attack angle averages three
sources ("Driver delivery" there); the
Phase 7 PFN predates all six. Phase 8 (any launch monitor, unknown specs, unexplained club
differences: "What the network is told" there) is trained on the corrected prior and passed every mark
("Phase 8 results" there); it was the default until 2026-12-30. See the phase table and "Known gaps" there too.
Simulator v2 (2026-12-28, `docs/simulator_v2_design.md`): the impact model, the response to club
changes, heads by release year and what changes within a session were rebuilt from sourced evidence, and
`tier_f` is now that simulator; what it was is `tier_f_phase8`. Networks trained on it take a club's
release year and each shot's place in the session (`models/pfn/layout2.py` keeps Phase 8's running).
The v2 network (`runs/v2_tier_f_train`, calibrations in `artifacts/v2_tier_f_train/`) beat or matched
the Phase 8 network on every simulated set and on real carry, but missed four marks of
`configs/experiments/v2_marks.yaml` (`docs/simulator_v2_results.md`, "Verdict"). It was the default from
2026-12-30 ("The switch to v2" there) to 2026-12-31; `--model phase8_tier_f_train/best.pt` uses the one before.
Configs without a prefix (`patterns.yaml`, `carry_gap.yaml`, `real_same_club.yaml`...) still belong to the Phase 8 network; v2's and v3's start with `v2_`, `v3_`.
Sealed test on 122 golfers from videos, scored once on 2026-12-31 (`docs/video_results.md`, `scripts/score_videos.py`): the 80% carry ranges are too wide (v2 held 111 of 119), not too narrow. Never tune to it.
A new network replaces the one in use by a head to head, not by pass marks (owner, 2026-12-31; `docs/head_to_head.md`, `configs/experiments/head_to_head.yaml`,
`scripts/h2h_sets.sh` then `scripts/head_to_head.py NEW --old OLD`; a later network needs new seeds). v5's bar is the new ability plus no harm, shown (`configs/experiments/h2h_v5.yaml`). v4 beat v2 by it and is the default since 2026-12-31 (`DEFAULT_MODEL` in `golfpfn.recommend`; `--model v2_tier_f_train/best.pt` uses v2).
What to do next, in order: `docs/next_steps.md`. How often golfers hit a disaster, and fitters who delete such shots: `docs/bad_shots.md`.
`scripts/report.py` makes the one-page report from a request file, comparison first (`docs/report.md`; `scripts/fit_report.py configs/experiments/v4_report.yaml --write`, needed after changing the network).
The tool shows two average carries per club, all shots and bad ones taken out (`golfpfn.carry`, A-143; `scripts/fit_carry.py <carry_gap config> --write` and the `_averages` one, needed after changing the network).
v5 (`docs/v5_training.md`; trained 2027-01-01) passed its bar in simulation, failed it on real drivers, and is NOT installed (`--model v5_tier_f_train/best.pt` uses it): v4 plus sessions whose bad shots were deleted (`tasks/dropped.py`, tier `tier_f_dropped`, input layout 4) and a
flag that says so, with the number per club (`dropped:` in a typed session or export request). `scripts/v5_sets.sh`, `scripts/v5_tonight.sh`; marks in `configs/experiments/v5_marks.yaml`.
On sessions with several clubs hit, the Tier S network falls short of exact inference because it is trained too briefly (`docs/several_clubs.md`; `scripts/several_clubs.py`, marks in
`configs/experiments/several_clubs_marks.yaml`); a flat training loss does not mean the club picks have stopped improving.
v4 (2026-12-31, `docs/v4_training.md`) trained on v3's simulator with the better recipe (`gain_loss`, twice the steps) and the iron credit: it picks better than v3 and missed 3 of 69 marks; the default now, by the head to head. `scripts/v4_tonight.sh` runs the whole training; marks in `configs/experiments/v4_marks.yaml` (`v2_gate.py --marks`).
Irons can earn strokes for distance (`iron_credit: true` in an experiment, A-141): on for v4 and all its evaluation and calibration sets, off for every network before it.
Simulator v3 (2026-12-30, `docs/simulator_v3_results.md`) corrected v2's scatter, restitution and driver history, and `tier_f` is now v3's.
Its network (`runs/v3_tier_f_train`, all calibrations in `artifacts/v3_tier_f_train/`) beats Phase 8's in simulation but not v2's, expects too
many disastrous drives, and missed marks, so it is not installed. `scripts/v3_tonight.sh` then `scripts/v3_after.sh` run the whole
training, calibration and checks; `v2_gate.py`, `v2_breakdown.py` take `--marks configs/experiments/v3_marks.yaml`;
`scripts/compare_networks.py` scores the three networks on both simulators.
`scripts/fit_coverage.py <training experiment> --write` measures what training sessions look like, for
the check that warns of sessions outside them (`golfpfn.coverage`; needed after changing the training tier).
`scripts/rank_assumptions.py` ranked the assumptions by effect before the rebuild. A network other
than the Phase 8 one keeps its calibrations in `artifacts/<its run's name>/`, where the fitting scripts
put them and `recommend.py --model` finds them.
`scripts/calibrate_population.py --write`, `scripts/calibrate_physics.py --write`, then
`scripts/calibrate_outcomes.py --write`, repeated until they settle, refit the calibrated
constants; then `scripts/calibrate_estimates.py --write` for how devices estimate readings. After any change to `configs/physics/{aero,ball,environment,ground}.yaml`, rerun
`scripts/fit_surrogate.py` (the emulator refuses to load otherwise). `scripts/generate_tasks.py`
writes task shards to `runs/`; `scripts/fit_reference.py` fits the Tier S reference to an
experiment's tasks; `scripts/train_pfn.py` trains a PFN from an experiment's `training` section
(`--no-context` for the baseline, `--checkpoint-every` to keep checkpoints);
`scripts/generate_tasks.py --shift <name>` writes evaluation sets under a prior shift from
`configs/shifts/`; `scripts/phase1_gate.py` to `scripts/phase6_gate.py` print the gate tables (`phase5_gate.py --prefix phase7` for Phase 7;
`phase8_gate.py` judges Phase 8 against `configs/experiments/phase8_marks.yaml`, and
`v2_gate.py` the simulator v2 network against `configs/experiments/v2_marks.yaml`)
(Phase 5 writes one report per evaluation set to `runs/phase5_gate/`). `scripts/session_size.py` runs the session-size study
(the exact Tier S posterior on each session design; about 6 h with 3 workers; see "Session size" in
`docs/design.md`). `scripts/real_same_club.py` checks the PFN on the real practice sessions in
git-ignored `data/` (see "Same-club check" in `docs/design.md`). `scripts/public_data.py` checks the simulator,
flight and PFN against public data in `data/public/` (see "Public data" there). `scripts/fit_advice.py --write`
refits the advice calibration (`artifacts/advice.json`; needed after changing the network);
`scripts/recommend.py` gives advice on a real session, or on averages typed into a file ("Averages in place of shots" there; for short sessions see "Advice on few shots"; its five-step scale, and club tests with no `current` club, see "Advice as a scale"). `fit_advice.py` needs `scripts/generate_tasks.py configs/experiments/advice_fit.yaml` first; `scripts/replay.py` charts a typed session club by club ("Replaying a fitting club by club" there), with carry ranges from `scripts/fit_gaps.py configs/experiments/carry_gap.yaml --write` and `carry_gap_averages.yaml --write`, needed after changing the network, as is `scripts/fit_club_tests.py` with `configs/experiments/club_tests.yaml --write` and `club_tests_averages.yaml --write` for typed sessions without a `current` club ("Club tests, head to head" there);
`scripts/check_best_club.py` then checks where each of three clubs is said to stand (it fits nothing);
after changing the network also run `scripts/fit_advice.py configs/experiments/phase8_advice_averages.yaml --write`, and after changing the
prior `scripts/fit_patterns.py configs/experiments/patterns.yaml --write` before it. `scripts/phase6_tabpfn.py`
runs TabPFN locally (`uv run --group tabpfn`) or through Prior Labs' API
(`UV_PROJECT_ENVIRONMENT=.venv-tabpfn-client uv run --group tabpfn-client`; spends tokens, uploads
the tables, quotes first); its Prior Labs API key is read from a git-ignored `.env`. `scripts/boosting.py`
(`uv run --group boosting`) compares CatBoost and TabPFN-4 with the Phase 8 network ("CatBoost and TabPFN-4 comparison" there; its `tabpfn` step spends API tokens; `scripts/hierarchical.py` fits the simple hierarchical Bayesian models scored beside them); Phase 6's
TabPFN encoding is wrong for Phase 8 sessions, so use `golfpfn.tasks.summary` for any table model.
