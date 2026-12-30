# Simulator v3: the corrections to v2, and what they did

Built 2026-12-29 from documents the owner supplied and open copies found the same day, against `configs/experiments/v3_marks.yaml`,
committed before anything was changed (`2eea3b7`). The corrected simulator is commit `7f6d58a` and the one after it that separates the sexes (A-139); `tier_f` now means it. Failures come
first in each section. The network's sections are filled in after tonight's training.

## What changed, and why

| Change | Before | Now | Source |
|---|---|---|---|
| Shot-to-shot spread by handicap | assembled from better players, other clubs and guesses | fitted to 77 published values: 104 amateurs with driver and 5-iron, 84 with a 5-iron | Jones 2019, Wallace 2021 (A-137) |
| A toe strike comes with a more closed face, a high one with less loft | independent | correlations -0.34 and -0.49, fitted, not reported | Jones 2019 (A-138) |
| How restitution falls with speed | three lab plates, 0.65 of their slope kept to fit whole clubs | nine real driver heads as measured; the fitted share is gone | R22-04 (A-123) |
| 1990s drivers | 44.75 in long in 1997 | 45 in | Callaway's 1998 catalogue (A-129) |
| Length far from the golfer's own | gain nearly stops after 2 in | slows (power 0.7 +/- 0.6) | Kenny 2008, R18 (A-127) |
| Women's paths and faces | one rule for both sexes | paths differ 1.30 times as much between golfers, faces follow them less (0.46 against 0.74) | R22-01 by sex; Shanghai agrees, unfitted (A-139) |
| Driver centre of gravity | 38 mm deep, sweet spot at the face centre | 36 mm, sweet spot 2.5 mm above it | MyGolfSpy 2019 (A-025) |
| Heads since 2010 | restitution all but fixed | varies by 0.006, up to 0.845 | R22-04 (A-129) |
| Club speed's block-to-block offset | 1.0% | 0.8%, in line with the smaller shot-to-shot spread | (A-132) |

All constants, the flight emulator and the monitors' estimate formulas were refitted. Golf Digest's 2017-against-2025 robot test was
read and nothing was fitted to it.

## The simulator, before any training

**Tests:** all pass but three on record as failures, their bands unchanged.

### Failed

1. **New mark: the driver's spin axis varies 1.56 times as much as published; the mark is 0.70 to 1.40.** By category 1.54, 1.43, 1.13
   and 2.38. The v2 simulator would have failed it too, at 1.47.
   - The cause is face angle against path, not gear effect or mishits: with the face on the path the spread halves, and without toe
     strikes or mishits it hardly moves.
   - It is men's drivers. R22-01's better men and the Shanghai men (1.6 deg of face-to-path, ours 2.6) say the same; women were too
     *narrow*, and one rule had served both. Separating them (A-139) took the ratio from 1.60 to 1.56. No sourced cause for the rest
     was found, and nothing was tuned to this mark.
2. **Older band: men's category 1 driver lateral spread is 25.01% wide; the band is 25%** (19% in v2; 22% on average over seven other
   random draws). Good players' faces vary more than was assumed.
3. Still failing from v2: R19's Table 7 as written.

The women's category 3 driver row, 41% wide in v2 with a 40% band, is back inside at 20%.

### Passed

| Mark | Before | Now |
|---|---|---|
| What the ball does, 40 published spreads held out: typical log error, must improve | 0.311 | 0.249 |
| Ten channel averages within 0.70 to 1.40 | | 9 of 10 (the exception is above) |

### An independent look

R22-01's pooled spreads for men (every shot, all golfers of a category) were not used for the within-golfer fit. Ours over the
report's, categories 1 to 4:

| | v2 | Now |
|---|---|---|
| Ball speed | 1.40, 1.01, 0.85, 0.79 | 1.42, 1.02, 0.88, 0.90 |
| Spin rate | 1.11, 0.79, 0.77, 0.79 | 1.12, 0.83, 0.86, 0.99 |
| Lateral | 1.13, 1.19, 1.17, 1.20 | 1.25, 1.23, 1.11, 1.06 |

(Lateral on the tests' random draws, the rest on one other. The rest were measured before the sexes were separated.)

Better where v2 was too tight, worse for category 1 lateral. With launch angle, category 4 men came out 1.38 times as wide
(1.13 in v2), all of it from mishits: 1.02 without them. Weak drivers of the ball now top or sky more
often: 1.7% of drives by 20 to 28 handicaps leave at under 1.1 times club speed, against 0.6%. Counted by Jones's own rule (shots outside Tukey's fences, of 11), our golfers have as many
outlying drives as his: ball speed 0.43, 0.45, 0.51 and 0.60 against 0.4, 0.3, 0.6 and 0.6. With a 5-iron ours have more (0.8 against
0.5): fat shots, which his artificial turf forgives.

## Before the training: what to expect, and how it will be judged

Written 2026-12-29, 20:30, before the full training started. Nothing here changes a mark.

**Carry ranges on Phase 8's kind of session.** The rehearsal's 80% ranges held 84.5% of carries (limit 82%). Turning on, one at a time, what
separates these sessions from the training ones (1,536 golfers each, rehearsal network) finds the cause:

| Sessions | Held by the 80% range |
|---|---|
| Phase 8's kind | 84.4% |
| with heads of any year | 84.0% |
| with the training share of strong players | 84.6% |
| with warm-up, drift and blocks | 82.6% |
| as trained | 82.6% |
| as trained, without warm-up, drift and blocks | 84.3% |

So about 1.8 points are the network allowing for drift these sessions do not have, which is right for real ones, and v2 shows the same (81.9
against 80.3%). The other 2.6 points look like short training. If the full run is as exact on its own sessions as v2 was, this mark lands at about
0.82, either side. It will not be tuned for.

**Videos.** Scored once, after everything else, by the rules in `docs/simulator_v2_results.md` ("Real data, scored once, last"), unchanged: same
pairs, shots, lofts, years and order. `GOLFPFN_V2_MODEL=v3_tier_f_train/best.pt` points the same two scripts at the new network. Run again on the v2
network today they give its published scores exactly (5 of 10, and 5 of 5).

**A world that is not its own.** The marks score every network on v3's simulator, which favors the network trained on it. So the three networks
are also compared on the sessions saved from v2's simulator (`v2_tier_f-seed20290121`, `v2_generations-seed20290125`,
`v2_tier_f_phase8-seed20290123`): carry CRPS, error of the predicted carry gap, and share of the best gain. Reported, not marked. If v3 loses there
by more than it wins at home, its advantage is mostly its own assumptions.

**Known flaw, left in: topped shots roll wrongly.** Found the same evening by generating tonight's training batches ahead of time. A ball that
never leaves the ground feels no air drag, so one topped drive in the batches looked at ran 860 m; past 150 yd it is about 1 drive in 100,000. And
68% of topped drives (40% of irons) finish behind the tee, on the backspin the impact model gives them; real ones run forward. 1.2% of drives and
1.1% of iron shots are topped. A topped drive costs 1.1 strokes on average and the best 5% of them 0.8, so even if every one were that good the
average drive would gain 0.004 strokes. The roll model is the one v2 trained on. A fix means refitting the ground and flight constants and every
test set, so it waits for the next version.
