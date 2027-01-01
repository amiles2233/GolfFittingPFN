# Why v5 predicts real drives too short

Started 2027-01-01. A diagnosis, not a new score. CaddieSet and the owner's sessions are test data and every look here is a **repeat look**: nothing is fitted, tuned or chosen on them, no checkpoint is
picked by them, and v5's bar, its verdict and the default network (v4) stay as they are. The sealed videos are not used. Script: `scripts/real_driver_miss.py` (reports in `runs/real_driver_miss/`, not in git); settings: `configs/experiments/real_driver_miss.yaml`.

**The error.** CaddieSet, from 15 swings, predicted minus real mean carry:

| | v2 | v3 | v4 | v5 |
|---|---|---|---|---|
| Seven drivers | -2.5 yd | -7.9 | -2.9 | -7.2 |
| Five irons | -2.0 | -3.3 | -0.8 | -5.5 |

**In short.** v5 really does predict these golfers shorter than v4: every golfer and club, and at every step of training where both were saved. About a third of the gap is v5 allowing for shots that may have been deleted. Most
of the rest goes with one trait of these sessions, a wide spread of carries with almost no very short ones, which v5 marks down more than v4 does. Whether v5 learned that from the deleted shots, or another training with other
seeds would not have it, is **open**. And v4's small miss flatters it: its typical drive is 3.4 yd too long here, its bad shots too many, and the two cancel.

| Explanation | Verdict | Main numbers |
|---|---|---|
| 1. Chance between trainings | **open** | v4 and v5 hold steady late in training (sd 0.5 yd). But v3 and v4, with the same simulator and no deleted shots, are 5.0 yd apart here and 0.6 on simulated golfers |
| 2. Hedging about deleted shots | **supported as a part** | told "none deleted", v5 goes from -7.2 to -5.7 yd: 1.5 of the 4.4 |
| 3a. An encoding bug | **none found** | every column inside what training has, the reading states a common set, v5's four new inputs as in training |
| 3b. Unusual sessions | **supported as a part** | a third less spread closes 2.2 of 4.4, and no other single input 1.4; but the same change in simulation opens only 0.9, and matched simulated golfers show a gap of 1.6 |
| 4. A fatter tail of bad shots | **ruled out for the drivers' gap** | 71% of it is a shorter typical shot. The fat tail is there, in v3, v4 and v5 alike |
| 5. CaddieSet's bad shots were removed | **open, and more likely than before** | simulated golfers spread this widely put 7.4% of drives under 70% of their usual carry; CaddieSet has 1.1% |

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

## What was found

Run 2027-01-01, after the section above was committed (`9f5a844`). The script gives the published figures back exactly. Simulated golfers have the real ones' clubs and readings; all networks predict their drives 1.5 to 2.9 yd
long, so that, not zero, is the level to compare with. The gap rounds to -4.4 here (-4.3 from rounded figures).

### 1. Chance between trainings: open

Predicted minus real mean carry, drivers from 15 swings. v2 and v3 trained for 100,000 steps, v4 and v5 for 200,000.

| Step, thousands | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | kept | Late sd: real | simulated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | -1.5 | -0.0 | -1.9 | -1.8 | -3.3 | | | | | | -2.5 | 0.8 | 0.7 |
| v3 | -1.2 | -3.5 | -4.5 | -7.1 | -7.9 | | | | | | -7.9 | 1.4 | 0.7 |
| v4 | -3.1 | +0.8 | -0.3 | -1.4 | -4.0 | -3.7 | -3.0 | -2.8 | -2.6 | -3.5 | -2.9 | 0.5 | 0.6 |
| v5 | -7.5 | -7.1 | -7.7 | -5.9 | -4.3 | -7.0 | -7.5 | -7.5 | -7.1 | -6.4 | -7.2 | 0.5 | 0.6 |

- **Within v4's and v5's trainings the miss is steady** (sd under 0.7), so by the rule above chance is not supported, and not ruled out. Irons: late sd 0.7 for both. From 5 swings the picture is the same.
- **v5 is shorter than v4 at all ten steps,** by 0.3 to 7.9 yd, and by 2.9 to 4.7 over the last five. The owner's sessions lean the same way, less: -3.5 yd against -2.4.
- **v3 wandered** by 1.4 yd late on, and from -1.3 to -7.9 between steps 50,000 and 100,000, without ever seeing a deleted shot.
- **v3 and v4 share a simulator and neither saw deleted shots, yet they are 5.0 yd apart here** and 0.6 on simulated golfers. They differ in recipe, length and seed, so this is not a clean measure of chance. It does show that
  two networks that agree in simulation can be that far apart on these golfers.
- The two trainings on simplified golfers that differ only in seed were useless here: they never saw a session without club readings, and miss by tens of yards, real or simulated.

### 2. Hedging: a part, about a third

| v5 is told | Real drivers | Simulated drivers | Real irons | Simulated irons |
|---|---|---|---|---|
| nobody said (as scored) | -7.2 | +1.5 | -5.5 | +0.2 |
| none deleted | -5.7 | +2.3 | -4.0 | +1.2 |
| one deleted | -12.3 | -2.0 | -8.7 | -2.5 |
| some deleted | -12.7 | -2.5 | -9.4 | -3.2 |
| *v4, for comparison* | -2.9 | +2.3 | -0.8 | +1.5 |

"None deleted" closes 1.5 yd on both, in the range set for a part, and 1.6 on average over the last five steps. In simulation it brings v5 level with v4; on the real drivers 2.9 yd remain. These are not new scores for v5: nobody
knows that nothing was deleted. The other sign expected of hedging did not show: simulated golfers with a wide spread and nothing very short have a gap of 0.9 yd, like the rest (170 golfers).

### 3. What is unusual about the real sessions

**No bug found.** No column of a real driver shot lies outside the 4,096 validation sessions. Their set of readings and states makes up 2.9% of those sessions, and nobody says anything of deleted shots in 39%.

**Two things are unusual, and they do different things.**

*Wide spread without very short shots: this is what separates v5 from v4.* Ball speed varies more than for 75 to 91% of simulated golfers. With the spread of every reading cut by a third, averages unchanged:

| v5 minus v4, yd | As it is | None deleted | A third less spread | Both |
|---|---|---|---|---|
| Drivers, networks as kept | -4.4 | -2.9 | -2.2 | -1.6 |
| Drivers, mean of the last five steps | -4.0 | -2.4 | -1.3 | -0.6 |
| Irons, networks as kept | -4.6 | -3.2 | -2.0 | -1.2 |
| Irons, mean of the last five steps | -3.6 | -2.1 | -1.4 | -0.5 |

Spread passes half of the test set above and fails the other: widening simulated golfers' shots as much opens 0.9 yd (irons 0.5), not 1.4. It narrows v3's gap to v4 too (5.0 to 2.9), so it is not particular to deleted shots. The 50
simulated golfers most like each real one in 14 traits have a gap of 1.6 yd. So the traits measured explain about a third, and the rest shows only on real golfers.

*Drives recorded longer than our flight allows: this drags every network down, and leaves the gap alone.* CaddieSet's drives carry 7 to 11% farther than our flight gives the same ball at an ordinary launch angle; its irons agree
(-3 to +1%). CaddieSet has no launch angle, so ours is worked out from carry (A-105). It comes out at 18.5 degrees for the middle golfer, above 91 to 99% of simulated ones, and one shot in five (irons included) cannot reach its recorded carry at any
angle. Simulated drives made as long, with launch worked out the same way, are predicted 8 to 9 yd shorter by every network, and the gap stays within 0.2. **So the networks are right, by what they were taught, to expect less than was
recorded, and the size of a driver miss here says little.** Only differences between networks mean anything.

Changes that moved the gap by less than 1.4 yd: launch and spin at usual levels, spin or club speed or direction left out, readings of unknown origin, carry called measured, every spec or the release year known, shot order known,
ball speed not rounded. Leaving launch out widened it by 1.7. On irons, leaving out everything but ball speed and carry closed 1.7
of 4.6, by making v4 shorter, not v5 better; no single reading did.

### 4. Which part of the miss is shared

Drivers from 15 swings, yards; the three parts add up to the mean.

| Predicted minus real | Mean | Median | Lowest tenth | 10 to 50% | Above 50% | Chance of under 70% of usual (real 1.1%) |
|---|---|---|---|---|---|---|
| v2 | -2.5 | +0.4 | -2.0 | +0.9 | -1.5 | 3.5% |
| v3 | -7.9 | -0.9 | -5.2 | -0.6 | -2.0 | 7.2% |
| v4 | -2.9 | +3.4 | -4.2 | +1.2 | +0.1 | 6.1% |
| v5 | -7.2 | +0.3 | -5.4 | -0.7 | -1.1 | 8.0% |
| **v5 minus v4** | -4.4 | **-3.1** | -1.2 | -1.9 | -1.2 | +1.9 points |
| v3 minus v4 | -5.0 | -4.3 | -1.0 | -1.8 | -2.1 | +1.1 points |

- **The gap is mostly a shorter typical shot** (71% by the median), not a fatter tail, and v3 differs from v4 in the same way. That fits one cause behind both, and v3 saw no deleted shots.
- **v4 is the odd one out.** v3, v4 and v5 all expect far too many very short drives for these golfers. v4 makes up for it with a typical drive 3.4 yd too long; v5's typical drive is right within 0.3 yd.
- On irons the gap is half typical shot (-2.1 yd by the median) and half lowest tenth (-2.2).

### 5. Were CaddieSet's bad shots removed? Open

- Seven simulated golfers picked at random hit this few very short drives one time in five: nothing odd. Seven **spread as widely as these** never did in 10,000 draws: 7.4% of their drives are that short, against 1.1%.
- So either such shots were taken out, or the simulator ties wide spread too closely to bad shots. These files cannot say which.
- If they were taken out below 70%, the recorded averages of golfers like these would be about 6 yd too high, and a perfect network would predict that much shorter. In simulation v4 then stays 5.6 yd
  above the true average and v5, told nothing, 4.2.

## Was the 2 yd limit a fair test?

**No, though what it caught is real.** v5 is shorter than v4 for all twelve golfer-clubs, so the result is not luck of the draw in shots. But the limit asked the check for more than it can give:

- Networks that agree within 1 yd in simulation are 5 yd apart here without any deleted shots (v3 and v4). Until the spread between trainings is known, 2 yd may be smaller than the luck of one.
- The recorded drives run long for the ball that was hit, and may have lost their bad shots. Either makes "predicted minus recorded" the wrong yardstick, in the direction that favors a network predicting too long.
- v4's -2.9 is two errors that cancel, so "no more than 2 worse than v4" holds v5 to a figure v4 got partly by luck.

The verdict on v5 stands as it was judged, and its bar is unchanged. This is a lesson for the next bar.

## What would settle it

Only repeat trainings: nothing else separates "v5 learned this from deleted shots" from "this training came out so". **Not started. The owner decided
(2027-01-01) not to train for this alone: the next training, whatever it is for, gets two seeds** (`docs/next_steps.md`, "Deleted shots and what the tool claims"). The full plan, if it is ever wanted:

- **Up to four, one a night:** v4's recipe twice and v5's twice, with new seeds for sessions and starting weights, nothing else changed. About 6 to 7 h each (v4 took 7.1, v5 6.2), 27 h in all. Nothing is installed or calibrated.
- **v4's recipe first.** If a repeat of v4 comes out 2 yd or more from -2.9, one training cannot be held to 2 yd, and the later nights may not be needed.
- **After all four,** three of each: if all of v5's are shorter than all of v4's, deleted shots teach it. That happens by luck one time in twenty. If they overlap, it was mostly chance.
- **What they would not show:** which network is right about these golfers. That needs new real golfers, with launch angle measured and it known whether shots were deleted. CaddieSet has now been looked at too often to judge the next one.
