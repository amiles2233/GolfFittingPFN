# golfpfn

A prior-data fitted network for golf club fitting. Research prototype.

Given 10–25 swings with one club, predict the same golfer's shot distribution with a different
club spec. The model is a transformer trained on synthetic fitting sessions drawn from a causal
simulator of golfer, club, impact, ball flight and launch-monitor noise.

## Results

**Every result here is on simulated golfers,** except the small checks under "One real golfer" and "Real golfers changing clubs".
Sessions and their true outcomes come from this repository's own simulator. The results show that the network
does Bayesian inference correctly under that simulator, not that its recommendations are right for
real players. Details and every number's source: `docs/design.md`, sections Phase 3 to Phase 7.

**Setup of the test.** Each held-out session is 10–25 shots with club A and four candidate clubs
(one of them club A). The truth for each candidate is the golfer's expected strokes gained over
4,096 simulated shots. Two priors: Tier S, simple enough for an exact posterior, and Tier F, the full
simulator. 4,096 held-out sessions per tier.

**Calibration.** The predicted distributions are honest: 50%, 80% and 95% intervals contain the
true outcome within 0.008 of those rates, for carry, total, lateral, total lateral and per-shot
strokes gained, on both tiers. In every subgroup (driver or irons, context size, one or two clubs,
monitor type, sex) 80% coverage is within 0.015, except Tier F golfers under handicap 5 (0.81–0.83)
and lateral for handicaps over 25 (0.79).

**Against the exact posterior** (Tier S, 256 sessions; PyMC/NUTS, itself checked by
simulation-based calibration). The network is close to exact inference: the Cramér distance between
its carry prediction and the exact posterior's is 0.05 yd, and its club picks cost 0.0011 strokes per
shot more than the exact posterior's (SE 0.0009). Exact inference itself captures under half of the
available gain, because a session with one club says little about how the golfer adapts to another.

**Picking a club.** Share of the best available gain over keeping club A, and regret in strokes per
shot (SE about 0.0005):

| Rule | Tier S | Tier F |
|---|---|---|
| PFN | 47% (0.0125) | 47% (0.0150) |
| Best club for the population, from the specs alone | 35% (0.0154) | 34% (0.0187) |
| Keep club A | 0% (0.0237) | 0% (0.0283) |

**Against TabPFN** (a general tabular foundation model given the same simulator's sessions as a
table; `docs/design.md`, Phase 6). Share of the best gain; gap = TabPFN's regret minus the PFN's,
strokes per shot, paired over sessions (SE). The PFN learned from 6.2M (Tier S) and 6.1M (Tier F)
simulated sessions in training; TabPFN is given its sessions at prediction time.

| Model | Sessions given | Sessions scored | Share S / F | Gap S | Gap F |
|---|---|---|---|---|---|
| PFN | (6.2M / 6.1M in training) | 4,096 | 47% / 47% | | |
| TabPFN-4 (API) | 100,000 | 4,096 | 43% / 41% | 0.0009 (0.0003) | 0.0018 (0.0005) |
| TabPFN-4 (API) | 10,000 | 4,096 | 31% / 36% | 0.0039 (0.0005) | 0.0031 (0.0005) |
| TabPFN-3.5 | 10,000 | 1,024 | 24% / 26% | 0.0046 (0.0009) | 0.0053 (0.0013) |
| TabPFN-v2 | 10,000 | 1,024 | 18% / 19% | 0.0060 (0.0010) | 0.0073 (0.0014) |

On predicting the shots themselves the two tie (CRPS within 0.5% for TabPFN-4). On picking the club
the PFN leads; TabPFN closes most of the gap as it is given more sessions.

**Multi-club sessions** (Phase 7; `docs/design.md`). Retrained on sessions that include swings with
a probe club or with each candidate, the PFN captures 67% (Tier S) and 61% (Tier F) of the best gain
when the golfer hits each candidate a few times, against 49% and 44% from club A alone, and matches
the exact posterior on those sessions (71% against 70%). If golfers adapt twice as variably as
assumed, its overall share is 46% (Tier S) and 33% (Tier F), up from 25% and 21%. Driver candidates
can now differ in face angle at address and CG heel-toe position (draw bias).

**Advice** (`docs/design.md`, "Advice"). Instead of always naming a best club, `scripts/recommend.py`
gives each candidate's expected gain and its chance of helping, and says to keep the current club
unless a change is worth making. On held-out simulated golfers (Tier F) it advises a change for 36%
instead of 78% and keeps 45% of the best gain instead of 52%; 20% of its changes hurt instead of
27%. Its stated chances come true within a few points, as long as golfers adapt to new clubs as the
simulator assumes. The tool now gives those odds on a five-step scale, from likely hurts through neutral to
likely helps, instead of change or keep (`docs/design.md`, "Advice as a scale"). `scripts/replay.py` charts how those
odds and the expected carry gaps change as each club of a fitting is hit. Where no club is the golfer's own, as in a
club test, clubs are put head to head instead ("Club tests, head to head" there).

**Phase 8** (the default network until 2026-12-30; `docs/design.md`, "Phase 8 results"). Retrained on corrected golfers, ball flight and
bounce, to read any launch monitor, unknown specs and heads that differ in ways no spec shows. It passed every mark
fixed before training. It captures 41% of the best gain on those harder sessions, and 51% on Phase 7's kind, where the
Phase 7 network gets 49%. On simplified sessions it is again close to exact inference (62% against 64%). The numbers
above and below are the earlier networks'.

**The current network is v4**, since 2026-12-31 (`docs/head_to_head.md`). Against simulator v2's network on new simulated golfers it gets
45% of the best gain against 41%, and 53% against 48% where every candidate was hit; real shots show no clear difference. It also gives irons a
little credit for distance.

**Simulator v2** (the network before; `docs/simulator_v2_results.md`). Impact, the response to club changes, heads by release year and changes
within a session were rebuilt from published evidence, and the network retrained; it can be told a club's year. It beats the Phase 8
network in simulation (55% of the best gain against 48%) and slightly on real shots, and missed four of its marks. Of ten tests of an old club against a new
one, five gaps fell in its range, against three. A further correction, v3, was no better and is not used
(`docs/simulator_v3_results.md`). What comes next: `docs/next_steps.md`.

**One real golfer** (`docs/design.md`, "Same-club check on real sessions"). On 64 practice shots by one
golfer, each predicted from the others with the same club that day, the PFN is slightly better than
the golfer's own average and spread on carry (CRPS 13.8 against 14.8 yd; paired SE 0.5) and level on
lateral. Its 80% intervals held 69-70% of shots. Most of that shortfall comes from the launch monitors'
carry being longer than our flight model's: with carry recomputed by our flight, they hold 77%.
This says nothing about choosing between clubs, since no club was hit in two versions.

**Real golfers changing clubs** (`docs/video_screening.md`, "Do the carry ranges hold on these golfers?"). In five club comparisons
by three golfers, read from public videos that show every shot, the tool saw the first club's shots and predicted the change in
average carry. Four of five fell in its 80% range. They fit the assumed spread in how golfers adapt about 3 times better than one twice as
wide. That is encouraging and far from settled, and it tests carry, not strokes.
It does not hold for clubs of different generations: of ten tests of an old club against a new one, only three gaps fell in the range, and
seven were longer than predicted by more than 5 yd. That network was not told a club's age and assumed heads with the same specs were nearly alike.
A larger set, 119 comparisons chosen by rule and scored once (`docs/video_results.md`), says the ranges of the network now in use are too wide if anything: they
held 93% of the gaps, not 80%. But its guesses, made before the second club was hit, were hardly better than saying "no difference" (off by 8.3 against 8.4 yd).

**Limits.**
- Almost no real data: on changing clubs, fifteen comparisons and a larger set of mostly strong players, for carry alone. The simulator's assumptions (`docs/assumptions.md`) are sourced where possible, but
  many are judgment calls, and how golfers adapt to a new club has almost no published data.
- Recommendations are sensitive to that adaptation prior: if golfers adapt twice as variably as
  assumed (Tier F), the PFN's share of the best gain falls from 47% to 21%.
- The stakes are small: candidates differ from club A by a degree or two of loft and a few grams,
  and the best available gain over club A averages 0.024 (Tier S) and 0.028 (Tier F) strokes per
  shot.
- Known physics gaps against published data, among them long irons carrying 4–5 yd short of tour
  numbers and drives rolling too far (`docs/design.md`, "Known gaps").
- Scope: driver and irons only; one ball, no wind, sea level; right-handed (left-handers mirrored).

## Setup

```bash
uv sync
```

```bash
uv run pytest
```

## Layout

| Path | Contents |
|---|---|
| `configs/` | Priors and physical constants, each with a source id and confidence level |
| `docs/design.md` | Decisions, modelling assumptions, phase plan |
| `docs/assumptions.md` | Assumption ledger |
| `docs/sources.md` | Bibliography with verification status |
| `src/golfpfn/` | Simulator, task generator, models, evaluation, ingestion |

## Status

Phases 1 (simulator), 2 (strokes gained, flight emulator, task generator, ingestion schema), 3
(PyMC reference posterior on Tier S), 4 (the PFN), 5 (evaluation) and 6 (comparison with TabPFN,
an optional dependency), 7 (multi-club sessions, driver options) and 8 (any launch monitor, unknown specs,
retrained PFN) are done. Results and open questions are in `docs/design.md`.

```bash
uv run python scripts/phase1_gate.py
```

prints simulated against published launch numbers, and the assumptions rated `guess`.

```bash
uv run python scripts/phase2_gate.py
```

prints the flight emulator's error bound and task throughput, and writes prior predictive plots
to `runs/phase2_gate/plots/`.

```bash
uv run python scripts/generate_tasks.py configs/experiments/phase2_smoke.yaml --workers 8
```

writes task shards for an experiment to `runs/`.

```bash
uv run python scripts/fit_reference.py configs/experiments/phase3_sbc.yaml --workers 3
uv run python scripts/phase3_gate.py runs/phase3_sbc-seed20261222
```

fit the Tier S reference posterior to 256 tasks (about 15 minutes) and print its runtime,
convergence, simulation-based calibration and recovery, with plots in the run's `plots/`.

```bash
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_s.yaml
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_s.yaml --no-context --steps 10000
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_f.yaml
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_f.yaml --no-context --steps 10000
uv run python scripts/phase4_gate.py
```

train the PFN and its no-context baseline on each tier (Tier S about 15 minutes on MPS, Tier F
about an hour) and compare them with the club-A-unchanged baseline and, on Tier S, the Phase 3
reference posterior. Results go to `runs/phase4_gate/`.

```bash
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_s.yaml --steps 100000 --checkpoint-every 10000 --name phase4_tier_s-long
uv run python scripts/train_pfn.py configs/experiments/phase4_tier_f.yaml --steps 100000 --checkpoint-every 10000 --name phase4_tier_f-long
uv run python scripts/generate_tasks.py configs/experiments/phase5_reference.yaml
uv run python scripts/generate_tasks.py configs/experiments/phase5_tier_s.yaml
uv run python scripts/generate_tasks.py configs/experiments/phase5_tier_s.yaml --shift adaptation_wide
uv run python scripts/phase5_gate.py
```

train the longer PFNs Phase 5 evaluates (about 50 minutes and 3.3 hours), generate the evaluation
sets (each with every candidate's true expected strokes gained; repeat for Tier F and for each
shift in `configs/shifts/`) and write one report per set, with calibration, CRPS, recommendation
regret and, on Tier S, the comparison with the exact reference posterior, to `runs/phase5_gate/`.

```bash
uv run python scripts/generate_tasks.py configs/experiments/phase6_tabpfn_s.yaml
uv run --group tabpfn python scripts/phase6_tabpfn.py --weights v2
UV_PROJECT_ENVIRONMENT=.venv-tabpfn-client uv run --group tabpfn-client python scripts/phase6_tabpfn.py --weights v4 --train-rows 100000 --test-tasks 4096
uv run python scripts/phase6_gate.py
```

simulate TabPFN's training sessions (repeat for Tier F), run TabPFN locally or through Prior Labs'
API (which uploads the tables and spends tokens; it needs a Prior Labs API key as `TABPFN_TOKEN` in
a git-ignored `.env`, and quotes the cost before starting) and tabulate the comparison.

## License

Source available, not open source: [PolyForm Noncommercial 1.0.0](LICENSE.md). You may use, change and
share this code for any noncommercial purpose, including study, research and hobby projects. For
commercial use, please ask first by opening an issue.

The license covers this repository's own code and documents. Published data cited in
`docs/sources.md` belongs to its owners.

## TabPFN notice

Built with PriorLabs-TabPFN.

The Phase 6 comparison uses TabPFN by Prior Labs GmbH: the `tabpfn` package (Apache-2.0) with the
TabPFN-v2 and TabPFN-3.5 weights, and TabPFN-4 through Prior Labs' API with `tabpfn-client`
(Apache-2.0). TabPFN is an optional dependency, and this repository contains no TabPFN weights or
code. The weights are under their own licenses (TabPFN-v2: Prior Labs License v1.1; TabPFN-3.5:
TABPFN-3.5 License v1.0, non-commercial) and API use under Prior Labs' terms. See
`docs/tabpfn_license.md`.
