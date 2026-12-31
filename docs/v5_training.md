# The next full training: v5

Prepared 2026-12-31. **Not trained.** Marks: `configs/experiments/v5_marks.yaml`, committed before any training.

## What changes from v4

One thing: some sessions have had their bad shots deleted, as fitters often do, and the network can be told so. Simulator, recipe, network size and the iron credit are v4's.

- **The rule** (`configs/tasks/dropped.yaml`, A-142). One fitter, one rule for the whole session: a shot goes if it carried less than 65 to 90% of that club's typical shot, and for
  half of fitters also if it went 15 to 30 degrees off line. Never more than half of a club's shots. Nobody publishes such a rule, so the ranges are guesses and wide on purpose.
- **How often.** Half of sessions are treated this way. Many have nothing to delete, so about a quarter lose a shot.
- **From which clubs.** In 30% of those sessions only the clubs the golfer is trying lose shots, which makes them look longer than they are. The rate is a guess.
- **What is said.** In 60% of sessions the network is told, always truthfully: how many were deleted with each club (half of those), whether any were with each club (a quarter), or
  whether any were in the session. In the rest it is told that nobody said.
- **What is predicted does not change:** all of the golfer's shots, bad ones included.

Why it is worth doing: `docs/bad_shots.md`, "What deleting them does to the networks".

## In the code

- `tasks/dropped.py` holds the rule; `dropped: {share, uneven, told, counted, each}` in a tier turns it on. It draws from its own random stream, so the same seed gives the same golfers, shots and
  outcomes with and without it.
- Each shot has four more inputs: whether bad shots were deleted with its club, whether anyone said, how many, and whether anyone gave the number (input layout 4). Older networks do not get them and predict exactly as before,
  and older saved sets still load.
- The tool takes `dropped:` and a number, or `true` or `false`, for a session (`true` or `false`) or for one club. A v5 network asks when nobody has said. v2 cannot use the answer and warns when shots were deleted.

## How it is judged

**All of v4's marks, unchanged,** on new golfers, including the three it failed. One of them, carry ranges on Phase 8's kind of session (at most 82% inside), was missed by v3 (82.1%) and v4
(82.3%). Nothing here should mend it, so **v5 is likely to miss it too**, and a miss keeps it from being installed unless the owner decides otherwise.

**New: sessions that lost shots.** The same 4,096 golfers in six versions: nothing deleted; deleted and said, counted, or not said; and deleted
with the new clubs only, counted or not said.

- Told: the golfer's own club carries within 2 yd of the truth on average (v2 and v4 are off by 5 to 7), carry error at least 1% below v2's, and better picks than v2's.
- Being told must help: a smaller carry error than on the same shots with nothing said.
- Being given the number must help beyond being told that some were.
- Deleted with the new clubs only, and counted: the predicted carry gap within 1.5 yd of the truth on average.
- Not told: carry error no worse than v2's.
- Ranges hold about 80% wherever something is said, and 74 to 86% where nobody says.

**New: the two average carries the tool shows** (A-143): 80% ranges hold 76 to 84%, average miss within 1 yd, drivers and irons apart. Calibrated after training by `scripts/fit_carry.py`.

**Real shots,** once, by hand. Nobody knows whether CaddieSet's bad shots were deleted, so the network is told nothing.

## Running it

About 9 h, plus about 1.5 h for the simulated golfers if they are not made yet. It installs nothing.

```bash
nohup caffeinate -i zsh scripts/v5_tonight.sh > runs/logs/v5_tonight.out 2>&1 &
```
