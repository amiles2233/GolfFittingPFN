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

Phases 1 (simulator) and 2 (strokes gained, flight emulator, task generator, ingestion schema)
done. Next is Phase 3: the PyMC reference model on Tier S.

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
