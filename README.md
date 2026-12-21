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

Phase 1 (simulator) done. Next is Phase 2: strokes-gained utility, flight surrogate, task generator.

```bash
uv run python scripts/phase1_gate.py
```

prints simulated against published launch numbers, and the assumptions rated `guess`.
