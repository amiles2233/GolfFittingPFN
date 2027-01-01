# v5: sessions whose bad shots were deleted

Trained in the night to 2027-01-01. **It learned to allow for deleted shots and did no harm in simulation, but failed one check on real shots, so by its bar it is not installed and v4 stays the
default.** Marks: `configs/experiments/v5_marks.yaml`; bar: `configs/experiments/h2h_v5.yaml`; both committed before any training.

## Results

Every step of `scripts/v5_tonight.sh` ended with exit 0, in 8 h 27 min. The comparison with v4 is on 65,536 new golfers a set; 95% intervals.

**The new ability: 4 of 4,** on sessions that lost shots and say so.

| | v4 | v5 | Bar |
|---|---|---|---|
| Carry error | 13.10 yd | 12.81 yd | at least 1% lower, clearly: pass (2.2%) |
| Own driver's average carry, predicted minus true | +6.4 yd | +0.4 yd | within 2: pass |
| Own iron's | +4.6 yd | -0.6 yd | within 2: pass |
| Carry error, not told and told | | 12.97 and 12.84 yd | told clearly better: pass |

Also, from the marks: the number deleted helps beyond "some were" (0.08 yd, 0.06 to 0.11), which it did not in the rehearsal; and where only the new clubs lost shots and the number is given, the predicted
gap is 0.26 yd off on average (v2 1.3). Picks gain little: 43% of the best gain against 42%.

**No harm in simulation: 25 of 25 checks** inside their margins. Picks over all kinds of session lose 0.0003 strokes a shot (0.0000 to 0.0005; margin 0.001). One reported check is not ruled out: picks on v2's
simulator, 0.0008 worse (-0.0002 to 0.0018).

**Real shots,** scored once, with v5 told nothing about deleted shots, as planned:

| | v4 | v5 | At most this much worse |
|---|---|---|---|
| Owner's sessions, carry error | 13.26 yd | 13.36 yd | 0.3: pass |
| CaddieSet from 5 swings, carry error | 12.0 yd | 12.1 yd | 0.3: pass |
| CaddieSet drivers from 15 swings, predicted minus real mean carry | -2.9 yd | **-7.2 yd** | 2.0: **fail** (4.3) |

v5 predicts shorter for every one of the seven drivers, and irons too (-5.5 yd against -0.8).

**Why is not known.** The obvious explanation is that v5 hedges: nobody said whether shots were deleted, so it allows for some. It does hedge, but too little. On 2,100 simulated golfers put through the
same check with the same clubs and readings, v5 is 0.8 yd shorter than v4, and as much shorter than itself told that none were deleted. So at most about a fifth of the 4.3 yd is explained. What is left open:

- **Chance between trainings.** v3, trained on the same simulator without deleted shots, missed these drivers by -7.9 yd, and v4 by -2.9. Real golfers unlike the simulated ones may move a lot from one
  training to the next. One training of each cannot show it.
- **CaddieSet's shots may have been deleted,** in which case a shorter prediction is nearer the golfer's true average, and the check faults v5 for it. Its paper does not say.

Neither was tested on the real shots: they were to be scored once. The bar was not changed after the result.

**The old marks: 110 of 117** (reported only). Missed: carry ranges on Phase 8's kind of session (83.5%, limit 82%); picks on v2's simulator; picks on deleted sessions against v2's (ahead, not clearly); and four
average misses of the two carries the tool shows, 1.1 to 1.8 yd short on sessions that say nothing (limit 1).

**What can be done with it.** `--model v5_tier_f_train/best.pt` uses it for one session; its calibrations are all in `artifacts/v5_tier_f_train/`. That makes most sense where bad shots are known to have been
deleted, which v4 cannot allow for. No real session has tested it there.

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
(82.3%). Nothing here should mend it, so **v5 is likely to miss it too**, and a miss used to keep it from being installed (see "What decides" below).

**New: sessions that lost shots.** The same 4,096 golfers in six versions: nothing deleted; deleted and said, counted, or not said; and deleted
with the new clubs only, counted or not said.

- Told: the golfer's own club carries within 2 yd of the truth on average (v2 and v4 are off by 5 to 7), carry error at least 1% below v2's, and better picks than v2's.
- Being told must help: a smaller carry error than on the same shots with nothing said.
- Being given the number must help beyond being told that some were.
- Deleted with the new clubs only, and counted: the predicted carry gap within 0.75 yd of the truth on average (v2 is off by 1.3).
- Not told: carry error no worse than v2's.
- Ranges hold about 80% wherever something is said, and 74 to 86% where nobody says.

**New: the two average carries the tool shows** (A-143): 80% ranges hold 76 to 84%, average miss within 1 yd, drivers and irons apart. Calibrated after training by `scripts/fit_carry.py`.

**Real shots,** once, by hand. Nobody knows whether CaddieSet's bad shots were deleted, so the network is told nothing.

## Rehearsed

2026-12-31, all exit 0: 1,000 training steps, all 18 sets of golfers, every calibration and the gate. The barely trained network passed 76 of 106 marks, which says nothing about v5. Two things to watch:

- **Being given the number did not help yet** (carry CRPS 0.06 yd worse than being told "some"; better only where five or more were deleted). Only 7% of training sessions come with a number above
  zero, so this may need the full training, or may fail.
- Not rehearsed: the network trained without shots (`--no-context`), and the coverage fit, which is the same as v4's.

## Before training: what v3 and v4 taught

Looked at 2026-12-31, after the owner asked what might be missed. v2 and v4 were put through v5's own test (`runs/logs/premortem_gate_*.log`); neither was trained on deleted shots.

1. **A flaw in this design, found and fixed.** A bare "yes, some were deleted" could mean only the new clubs, in 21% of such training sessions, but the test means every club. A perfect network
   would have been about 1.9 to 2.0 yd off on the golfer's own club, where the mark allows 2. Now a fitter who spares the golfer's own club answers club by club.
2. **v5 will very likely miss a mark however well it learns about deleted shots.** v4's recipe, unchanged here, has missed two of the same marks each time: carry ranges on Phase 8's kind of session (82.3% and
   82.2% on two sets of golfers; limit 82%) and picks on v2's simulator (ahead by 0.0007, interval touching zero; that set of golfers is the same one again).
3. **Some verdicts turn on which golfers are drawn.** v4's picks over all kinds of session were +1 point against v2's (-2.2 to +3.4) on its own golfers, a miss, and 46% against 42% (+1.2 to +6.8) on v5's, a pass.
   Advice on another head went the other way: within the limit, then 6 points off.
4. **The network in use would do worse:** v2 misses 27 of the 106 marks, v4 14 of 90. Most of v2's are about deleted shots or are comparisons with itself, but its advice on these golfers says 77% where 70% are helped.
5. **Nothing here tests the simulator.** v5 learns from the one v4 did, which expects +3.2 yd between old and new clubs where ten videos, picked for big gaps, show +13.5; and topped shots still fly wrongly
   (`docs/next_steps.md`, item 4), which was to be fixed before the next training. The sealed videos can test v4's ranges, and so this simulator, before v5 is trained on it.

**The sealed videos have since been scored** (`docs/video_results.md`): on 119 real club changes, v2's and v4's ranges were too wide, not too narrow, so they give no reason to widen them before training.
Newer clubs still went about 4 yd farther than any network expected.

**What decides, since 2026-12-31, before training:** a head to head with the network in use, in place of pass marks (the owner's choice; `configs/experiments/head_to_head.yaml`,
`scripts/head_to_head.py`). A new network replaces the old one if it picks clubs clearly better and is clearly worse at nothing a golfer relies on. v5's marks are still judged
and reported, limits unchanged, but none of them alone keeps it out. Why: the network in use misses 27 of v5's 106 marks itself, so the list could refuse a better network.

**v5's own bar** (`configs/experiments/h2h_v5.yaml`; why in `docs/head_to_head.md`): against v4, now the default, it must have the new ability and be shown to do no harm elsewhere. It need not pick better on
ordinary sessions. `scripts/v5_tonight.sh` runs the comparison at the end and starts nothing until the owner has approved the bar (`head_to_head_settled` in `v5_marks.yaml`).

## Running it

About 11 h, the comparison with v4 included, with the simulated golfers already made (about 20 min otherwise). It took 8 h 27 min. It installs nothing.

```bash
nohup caffeinate -i zsh scripts/v5_tonight.sh > runs/logs/v5_tonight.out 2>&1 &
```
