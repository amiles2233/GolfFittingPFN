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

Phase 0 (scaffold) done. The simulator is next.
