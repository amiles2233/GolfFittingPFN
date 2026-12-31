# The next full training: v4

Prepared 2026-12-31, not started. The owner decides when. Marks: `configs/experiments/v4_marks.yaml`, committed first (`88bd778`).

## What changes from v3

| | v3 | v4 | Why |
|---|---|---|---|
| Loss | single shots | also the differences between a golfer's clubs | `docs/several_clubs.md` |
| Steps | 100,000 | 200,000 | same |
| Irons | earn nothing for distance | 0.06 strokes per 10 yd (A-141) | the owner's decision |
| Simulator, network size, sessions | | unchanged | |

Three changes at once, so a difference from v2 or v3 cannot be put down to one of them. The first two were tested apart on simplified golfers; the
credit was not.

**Speed.** The extra shots the new loss needs would have made this a 24-hour run. Simulating 1,024 golfers at a time and cutting them into batches of 64
(`batch_tasks`) is 3.4 times faster, and the golfers are independent either way.

**During training** the log now shows how good the club picks are on several-club sessions ("picks", the share of the best possible gain), because the
overall loss hides it.

## How it is judged

Against v2, the network in use. The older networks were never taught the iron credit, so it is added to their picks from their own predicted distances;
otherwise the new one would win for being asked its own question. On v2's simulator, which has no credit, it is taken off the new network's picks.

- **Several clubs hit** (6,144 golfers): v4's picks at least 0.001 strokes a shot better than v2's, and better on v2's simulator too.
- **Everything else no worse:** picks over all kinds of session, carry error within 1% of v2's, and v3's marks for ranges, advice and cold starts.
- **Real shots,** once, at the end, by hand.

## A known risk

**v4 may beat v2 in simulation and still not be fit to install.** Simulator v3 expects too many disastrous drives: its network predicted real golfers' average
drive 7.9 yd short (v2: 2.5). The simulator has not changed, so v4 is likely to do the same, and the mark (5 yd) would then keep it out. Fixing it first means finding
a source for how often golfers of each handicap badly mishit (`docs/next_steps.md`, item 3).

## Running it

`scripts/v4_sets.sh` makes the simulated golfers. `scripts/v4_tonight.sh` does the rest in order: training, no-context baseline, calibrations, gate, checks. It does not
install the network or touch real data.

```bash
nohup caffeinate -i zsh scripts/v4_tonight.sh > runs/logs/v4_tonight.out 2>&1 &
```

Then `runs/v4_gate/report.md`, and by hand `scripts/real_same_club.py` and `scripts/public_data.py` with the `v4_` configs.
