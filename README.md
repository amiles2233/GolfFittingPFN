# golfpfn

A prior-data fitted network for golf club fitting. Research prototype.

Given 10–25 swings with one club, predict the same golfer's shot distribution with a different
club spec. The model is a transformer trained on synthetic fitting sessions drawn from a causal
simulator of golfer, club, impact, ball flight and launch-monitor noise.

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
an optional dependency) done. Results and open questions are in `docs/design.md`.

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
