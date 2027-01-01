# Simulator v3: the corrections to v2, and what they did

Built 2026-12-29 from documents the owner supplied and open copies found the same day, against `configs/experiments/v3_marks.yaml`,
committed before anything was changed (`2eea3b7`). The corrected simulator is commit `7f6d58a` and the one after it that separates the sexes (A-139); `tier_f` now means it. Failures come
first in each section. The network finished 2026-12-30: ahead of the Phase 8 network, not of v2 ("The trained network", "Verdict").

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

## The trained network

`runs/v3_tier_f_train/best.pt`: 100,000 steps in 6.7 h, ended 2026-12-30 03:49, validation loss 3.148 (its own sessions; not comparable
with v2's 3.104). Calibrations, averages included, in `artifacts/v3_tier_f_train/`. Gate: `runs/v3_gate/report.md`. 63 of 65 judged marks.

### Failed

1. **Carry ranges on Phase 8's kind of session hold 82.1% of shots; the limit is 82%.** Slightly too wide, for the reason written down
   before training: the network allows for drift these sessions do not have.
2. **Advice on another head: said 79%, helped 86%.** The mark is within 5 points. Off on the cautious side, like v2's miss on the same
   head. All advice together is 76% said and 81% helped, the same head 74% and 75%, both inside.

### Against the other networks, on two simulators

`scripts/compare_networks.py`, by the rule fixed before training. Error of the predicted carry gap (root mean square, yd) and share of
the best possible gain from picking the highest prediction:

| Sessions | On v3's simulator: Phase 8 / v2 / v3 | On v2's simulator: Phase 8 / v2 / v3 |
|---|---|---|
| New prior, gap error | 7.7 / 6.8 / 6.8 | 7.7 / 6.9 / 7.0 |
| New prior, best gain | 47% / 56% / 55% | 48% / 55% / 55% |
| Old against new, gap error | 11.9 / 10.1 / 10.1 | 12.7 / 10.9 / 11.0 |
| Old against new, best gain | 56% / 68% / 68% | 55% / 64% / 64% |
| Cold start, gap error | 7.7 / 7.3 / 7.4 | 8.6 / 7.3 / 7.3 |
| Cold start, best gain | 50% / 58% / 57% | 48% / 52% / 52% |
| Phase 8's kind, gap error | 4.2 / 4.0 / 4.0 | 4.4 / 4.3 / 4.3 |
| Phase 8's kind, best gain | 38% / 40% / 42% | 38% / 38% / 38% |

- **v3 and v2 beat the Phase 8 network in both simulators**, so that gain does not rest on either one's assumptions.
- **v3 is not better than v2.** At home it is level (carry CRPS within 0.03 yd; only the choice on Phase 8's kind of session is ahead, by
  0.1 to 4.3 points). On v2's simulator it is behind by 0.05 to 0.1 yd of carry CRPS on new and cold-start sessions. By the rule above, what
  it wins is its own assumptions. A network reads a golfer's scatter off the session, so correcting the scatter it expects moves little.

### Real shots (not the videos)

| Check | Phase 8 | v2 | v3 | Mark |
|---|---|---|---|---|
| Owner's sessions, 64 shots, carry CRPS | 13.82 yd | 13.44 | 13.42 | worse than Phase 8 by at most 0.3 |
| CaddieSet from 5 swings, carry CRPS | 12.1 yd | 11.9 | 12.1 | worse by at most 0.3 |
| CaddieSet from 15 swings, carry CRPS | 11.5 yd | 11.2 | 11.5 | not marked |
| CaddieSet drivers from 15 swings: predicted minus real mean carry | -2.6 yd | -2.5 | **-7.9** | not marked |

**Worse than v2: v3 predicts these golfers' average drive about 8 yd short, even after 15 drives.** Its typical (median) drive is right, 0.0 yd
off. Its low end is not: the 10th percentile sits 12 yd under theirs (v2: 0.5 yd). v3 expects more bad drives than they hit: 1.1% of theirs
fall under 70% of the golfer's median. That is the rise in simulated mishits noted above. Whether CaddieSet left mishits out is not
known, and nothing was tuned to it.

Share of shots under 70% of the golfer's own median carry, and the chance each network gives it (CaddieSet from 15 swings, the owner's from
all the others):

| Shots | Real | Phase 8 | v2 | v3 |
|---|---|---|---|---|
| CaddieSet drivers (625) | 1.1% | 3.6% | 3.5% | 6.9% |
| CaddieSet irons (217, three golfers) | 0% | 7.2% | 5.3% | 7.3% |
| Owner, all clubs (64) | 7.8% | 8.1% | 7.3% | 8.5% |

The excess is in the disasters: under 85% of the median, CaddieSet's drivers have 13.8% and v3 expects 15.2%. The simulator makes about a third
more of them than v2's (4.3% of drives against 3.1% at a 20 handicap). Next version: a source for how often golfers top or badly mishit by
handicap, and how much that differs between golfers of one handicap; these two datasets stay a check.

### Three-club walk-ins

`scripts/check_best_club.py`, 4,593 simulated golfers from every shot (from averages in brackets): the club with the highest expected gain is
truly best 58% (56%) of the time and worst 15% (15%), and gains 3.8 (3.7) strokes per 100 shots over the average of the three;
the longest gains 0.6 and perfect knowledge 6.0. Expected gains are right to 0.2 per 100. Stated chances of being the best run 1 to 6 points high
above 70% and are within 2 points of the truth below that.

### Against the exact posterior (Tier S, 256 golfers)

`runs/v3_reference-seed20300127`, `runs/v3_tier_s_gate`; sampler R-hat at most 1.018, five divergences. v2 never had this check.

**The network falls short of exact inference: 32% of the best gain against 58%** (regret 0.0075 strokes a shot higher, SE 0.0039). One golfer
carries almost half of that (0.90 strokes, the exact posterior right and the network wrong). Without them it is 37% against 52%, 0.0040 (SE
0.0017). Phase 8's gap on its own simulator was 0.0006 (SE 0.0011). Without that golfer:

| Golfers | Network | Exact | Extra regret (SE) |
|---|---|---|---|
| Only the golfer's own club hit (79) | 44% | 44% | -0.0001 (0.0028) |
| Every candidate hit (104) | 30% | 58% | +0.0071 (0.0031) |
| Over 25 shots (81) | 29% | 61% | +0.0076 (0.0036) |
| Drivers (108) | 44% | 51% | +0.0012 (0.0017) |
| Irons (147) | 34% | 52% | +0.0060 (0.0026) |

The groups were looked at after seeing the total, and are small. They point one way: with several clubs hit, the network leaves
information in the shots unused. Phase 8's check had the same lean in that design (64% against 74%), marked then as worth watching. This is
the simplified network, not the one that gives advice, but both are built and trained alike. Improving how the network learns may now be worth
more than another correction to the simulator.

### The videos, scored once, last (2026-12-30, 07:05)

**Failed: old clubs against new, 3 of 10 true gaps inside the calibrated 80% range. The mark was at least 6.** v2 had 5 and Phase 8 had 3. Clubs of
similar age: 5 of 5 (mark 3; v2 5, Phase 8 4).

| Golfer | Older to newer | All shots (+/- 1 SE) | v2: predicted (80% range) | v3: predicted (80% range) | Inside, v3 |
|---|---|---|---|---|---|
| Rick Shiels | Great Big Bertha 1997 to 2015 | +38.6 +/- 9.7 | +10 (-4 to +25) | +3 (-10 to +16) | no |
| Thomas Campbell | 360 Ti (2003) to SIM Max (2020) | +29.7 +/- 12.2 | +11 (-5 to +26) | +3 (-11 to +17) | no |
| Elite Performance | 975D (1998) to GTS2 (2026) | +6.8 +/- 2.2 | +11 (-5 to +27) | +20 (-1 to +41) | yes |
| SAS Golf | M2 (2016) to Stealth 2 (2023) | -5.1 +/- 4.1 | +1 (-10 to +11) | 0 (-7 to +7) | yes |
| Michael Geiger | 910 (2010) to GT2 (2024) | -19.2 +/- 12.7 | +4 (-10 to +18) | -1 (-12 to +10) | no |
| Drew Mahowald | AMP Cell (2013) to DS-Adapt X (2025) | +13.4 +/- 2.7 | +2 (-11 to +15) | 0 (-8 to +8) | no |
| Drew Mahowald | G5 (2005) to G440 (2025) | +19.2 +/- 8.6 | +11 (-5 to +26) | +2 (-10 to +14) | no |
| Ryan Rastall | 7-iron, Ultradyne 2 (1970s) to Blueprint (2019) | +13.5 +/- 3.1 | +1 (-7 to +8) | 0 (-5 to +5) | no |
| Skylar Kistler | 6-iron, American Lady (old) to PXG 0211 | +32.0 +/- 5.7 | +5 (-6 to +17) | +3 (-7 to +14) | no |
| Mark Brooks | 7-iron, Hogan Apex (1999) to Ping i230 (2022) | +6.6 +/- 3.0 | +1 (-7 to +9) | +1 (-6 to +8) | yes |

v3 expects smaller gaps than v2 (mean +3.2 yd against +5.7; the videos' mean is +13.5) and gives narrower ranges, which would need to be 2.2 times as
wide to fit best (v2: 1.5). Ten videos picked for big gaps cannot separate 3 from 5 with any confidence, but nothing here favors v3.

## Verdict

- **v3 is not installed.** It missed marks, and beat v2 on no real data beyond noise.
- **v2 is the better candidate to replace the Phase 8 network:** ahead of it on both simulators, the owner's sessions, CaddieSet and the videos,
  behind it only in advice on the same head. It has no calibrations for sessions typed as averages. That switch is the owner's decision.
- **Next, in this order:** why the network leaves information unused when several clubs are hit; training on walk-ins; a sourced
  mishit rate that differs between golfers; topped shots that roll rightly.
