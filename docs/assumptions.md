# Assumptions

Every physics or biomechanics assumption the simulator makes, with its source and how far to
trust it. Modelling and scope decisions that are not physical claims live in `design.md`.

Confidence levels:

- `well-established`: standard physics or a definition; a published measurement we have opened.
- `plausible`: consistent with published work or common fitting practice, but the specific form
  or magnitude is not pinned down by a source we have verified.
- `guess`: our judgment. Expect to revise it. These are the first candidates for wide priors and
  for the prior-shift tests.

A source id must exist in `sources.md`. If that entry is still `TODO-verify`, the assumption is
provisional whatever its confidence says.

`tests/test_provenance.py` parses this table. Keep source ids in backticks.

| ID | Assumption | Source | Confidence | Used in |
|---|---|---|---|---|
| A-001 | Air density is the standard-atmosphere sea-level value, constant over the flight. | `iso-2533-standard-atmosphere` | well-established | `configs/physics/environment.yaml` |
| A-002 | Gravitational acceleration is the standard value, constant. | `cgpm-standard-gravity` | well-established | `configs/physics/environment.yaml` |
| A-003 | No wind. Fixed temperature. One altitude. | `own-judgment` | guess | `configs/physics/environment.yaml` |
| A-004 | The ball sits at the conformance limits: maximum mass, minimum diameter. | `rules-of-golf-equipment` | plausible | `configs/physics/ball.yaml` |
