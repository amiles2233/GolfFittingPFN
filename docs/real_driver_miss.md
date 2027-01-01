# Why v5 predicts real drives too short

Started 2027-01-01. A diagnosis, not a new score. CaddieSet and the owner's sessions are test data and every look here is a **repeat look**: nothing is fitted, tuned or chosen on them, no checkpoint is
picked by them, and v5's bar, its verdict and the default network (v4) stay as they are. The sealed videos are not used. Script: `scripts/real_driver_miss.py`; settings: `configs/experiments/real_driver_miss.yaml`.

**The error.** CaddieSet, from 15 swings, predicted minus real mean carry:

| | v2 | v3 | v4 | v5 |
|---|---|---|---|---|
| Seven drivers | -2.5 yd | -7.9 | -2.9 | -7.2 |
| Five irons | -2.0 | -3.3 | -0.8 | -5.5 |

## What each explanation predicts

Written before anything was run. Already seen by then: the table above, each golfer's miss with v2 to v5, and v5's 0.8 yd on simulated golfers with the same clubs and readings (`docs/v5_training.md`).
"The gap" is v5 minus v4 on the seven drivers from 15 swings, -4.3 yd. The thresholds are judgment.

**1. Chance between trainings.** Score every saved checkpoint of v2 to v5, real and simulated golfers alike, at 5 and 15 swings.

- Supported if, over the second half of a training, the miss on real drivers has an sd of 1.4 yd or more while the same checkpoints stay within 0.5 yd on simulated golfers. Two trainings would then differ by more than 2 yd at
  least a third of the time with nothing to choose between them.
- Not supported, but **not ruled out**, if the sd is under 0.7 yd: checkpoints of one training share their start and their sessions, so they can agree and be wrong together.
- Only repeat trainings can rule it out. Two trainings on the simplified golfers that differ only in seed exist (`several_gain_loss` and its repeat). Their gap on CaddieSet is reported as a hint only: they never saw a
  session without club readings.
- The 2 yd limit was too tight for one training if the sd is 1 yd or more.

**2. Hedging, because nobody said whether shots were deleted.** Tell v5 "none deleted" on the same real shots. We do not know that is true.

- The main cause if that closes at least half the gap (2.2 yd). A part if 1 to 2.2 yd. Not the cause if under 1 yd, which is what simulated golfers show.
- If it is hedging, telling v5 "some were" should move it the other way, and v5 should fall further below v4 on those simulated golfers whose shots look like the real ones (widely spread, none very short) than on the rest.

**3. Something unusual about the real sessions, or an encoding bug.**

- A bug if a column, a reading's state or a combination of them reaches the network in a form training never produces, or if v5's four new inputs are not what training gives when nobody says.
- An unusual input is a cause if changing it alone, toward what simulated sessions have, closes at least a third of the gap (1.4 yd), and if making simulated sessions unusual in the same way opens a gap of that size there.
- Not the cause if no single change closes 1.4 yd. It could still be several together, so simulated golfers picked to match the real ones on all measured traits are compared too: matched golfers with a gap under 1 yd mean the
  traits we measure do not explain it.

**4. Which part of the miss is shared.** A predicted mean is the average of its quantiles, so the gap splits exactly into the lowest tenth of shots, the rest of the lower half, and the upper half.

- A fatter tail of bad shots if at least two thirds of the gap comes from the lowest tenth and the medians are within 1 yd.
- A shorter typical shot if the median moves by at least two thirds of the gap.
- The same cause in v3 and v5 if their misses split alike; different causes if not.

**5. CaddieSet's bad shots were removed, so a short prediction is right.** Cannot be settled from these files. It stays possible if simulated golfers almost never hit this few very short drives, and if v5's shortfall is
about what deleting shots costs in simulation. Neither would prove it, because a simulator with too many bad shots looks the same.
