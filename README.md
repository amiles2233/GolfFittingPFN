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

Phases 1 (simulator), 2 (strokes gained, flight emulator, task generator, ingestion schema) and 3
(PyMC reference posterior on Tier S) done. Next is Phase 4: the PFN.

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
