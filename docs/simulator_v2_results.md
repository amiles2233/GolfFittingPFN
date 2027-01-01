# Simulator v2: results

Against `configs/experiments/v2_marks.yaml`, committed before the simulator was changed. Sections are filled in as each part is judged;
`docs/overnight_log.md` has the times. Failures are listed first in each section.

## The simulator, before any training (2026-12-28)

**Tests:** 620 pass. Two are recorded as expected failures, with their bands unchanged; both are below.

### Failed

1. **Mark `moi_mean_loss_difference`: FAILS as written.** Mean carry lost to off-centre strikes, inertia 2500 against 4500, for the
   strike pattern R19 states (0.2 in toward the heel, sd 0.667 in). R19's Table 7 gives 2.1 yd; the mark is 1 to 4; ours is 5.9.
   - R19's stated spread does not reproduce its own Table 7 from its Table 6 either (11.0 and 6.3 yd, a difference of 4.7), nor its
     68% and 79% of drives within 5 yd. A spread of 0.445 in, which is 0.667 squared, reproduces all four to the printed digit. With
     that spread ours is 3.1 yd, inside the band.
   - That reading was made after the mark failed, so it is weaker evidence, and the mark stands as failed. The test is kept as
     written and marked an expected failure; the other reading is a separate test that says what it is.
   - Against R19's Table 6 directly (finite-element heads, distance lost 0.5 and 1 in off centre): 3.4 and 12.8 yd at 4500 against
     our 3.7 and 14.4; 5.3 and 22.9 yd at 2500 against our 6.9 and 26.0. Ours loses 10 to 30% more.
2. **An existing holdout got worse and now fails: women's category 3 driver lateral spread.** 41% wider than R22-01's row (11.9 m
   against 8.5) where the band is 40% and it was 33% before. Slower golfers' drives now carry further, and offline yards grow with
   carry. That row is low for its neighbours in the report (10.9, 10.2, 8.5, 11.4). The other 15 rows are inside their bands;
   men's driver rows went from 12-16% wide to 12-20%.

### Passed

| Mark | Published | Before | After |
|---|---|---|---|
| Ball speed lost 22 mm off centre at 240 ft/s (R19 Table 5), by inertia 1680 / 1850 / 2180 / 2410 / 2780 | toe and heel: 15, 20 / 16, 17 / 14, 15 / 13, 15 / 9, 16 ft/s | 23.5 at 1680, about 6 over the robot's mean | 20.2 / 18.6 / 16.2 / 14.8 / 13.1: within 3 ft/s of the mean of toe and heel at all five |
| Distance gained from a "0.76" to a "0.83" head (R19 Table 1) | +11 yd at 100 mph, +13 at 120 | no such thing as another head | +10.9 and +11.6 yd |
| LPGA 4-iron to 8-iron ball speed, mean error (held out) | band -2 to +2 mph | -2.2 | -1.6 |
| Every earlier physics and benchmark test | | 553 pass | all pass but the one above |

### Other things that moved

| | Before | After |
|---|---|---|
| Fitted driver restitution | 0.874, constant | 0.872 at 100 mph for a limit head, rising as speed falls and falling for stiffer faces |
| Iron twist factor (A-028) | 3.22 | 2.77 |
| Women's driver ball speed, five rows held out | -0.8 to +1.1 mph | +0.5 to +1.9 mph: **worse**, inside the 2 mph band |
| R22-01 women's 6-iron ball speed, five rows held out | 2.2 to 3.8 mph low | 2.2 to 2.7 mph low |
| A 1991 driver against a current one, average simulated golfer | 0 yd unless specs were given | 29 yd of carry, of which club speed 2.7% |
| A 1997 driver against a current one | 0 yd | 15 yd |
| A 2005 driver against a current one | 0 yd | 4 yd |
| A 1985 7-iron against a current one | loft only | 7 yd, of which 4.9 deg of loft and a stiffer face |

The driver gaps are what the sourced numbers imply when put together (restitution, inertia, face height, length and shaft), not
values fitted to anything. They were not compared with the videos.

## The network

Training: `runs/v2_tier_f_train`, 100,000 steps from commit `f3a33b0`, started 2026-12-29 00:04. Evaluation sets were generated
by the same commit. (The rehearsal below was judged on the sets of an hour earlier, whose sessions held at least 10 shots; the
final sets hold as few as 3.)

### The Phase 8 network on the new tests (the "old" column)

It reads the new sessions through `models/pfn/layout2.py`, which drops what it was never told (release year, shot order), with its
own calibrations. Final sets; `runs/v2_gate-phase8_tier_f_train/table.txt`. 59 of 60 judged marks.

| Check | Phase 8 network | Mark |
|---|---|---|
| New prior: 80% interval holds, carry / lateral / strokes | 0.78 / 0.80 / 0.80 | 0.78 to 0.82 |
| Unseen readings | 0.78 / 0.80 / 0.80 | 0.76 to 0.84 |
| Phase 8's kind of session | 0.81 / 0.81 / 0.80 | 0.78 to 0.82 |
| Old against new | 0.78 / 0.80 / 0.80 | 0.76 to 0.84 |
| Cold start | 0.77 / 0.79 / 0.79 | 0.76 to 0.84 |
| Share of the best gain: new prior / unseen readings / Phase 8's kind / old against new / cold start | 48% / 41% / 38% / 55% / 48% | reported |
| Cold start: predicted minus true carry gap | +0.6 yd (the session's own averages: +2.0) | -1.5 to 1.5 |
| Advice at 65% or more, said and helped: all / same head / another head | 78 and 79% / 76 and 78% / 80 and 79% | within 5 points |
| Old against new: true carry gap inside its calibrated 80% range | **59%** (range +/-5.8 yd; the gaps' sd is 16.9) | 0.74 to 0.86 |

So a shot's 80% interval holds for the old network even on old-against-new sessions, because most of a shot's spread is the golfer's
own scatter, and its advice is still calibrated. What it gets wrong is the size of the gap between two heads of different years:
its ranges are a third as wide as they need to be. That is the one simulated mark that tells the networks apart; the per-shot
intervals were never going to. (An hour earlier, on sets whose sessions held at least 10 shots, the same network also missed the
advice mark for another head, saying 80% where 74% were helped.)

### The rehearsal (4,000 steps, 4% of the training)

Trained 22:48 to 23:19 on the simulator one fix short of final (old irons' faces, `a39c38c`), judged on the final sets with its own
calibrations: 58 of 60 judged marks. Missed, as a 4% network also did before Phase 8: choice on Phase 8's kind of session (30% of
the best gain against 38%), and carry intervals there slightly wide (0.829; band to 0.82). Old against new: true carry gap inside the
calibrated range 81% (range +/-8.6 yd). Advice for another head: said 78%, helped 81%.

### The trained network

`runs/v2_tier_f_train/best.pt`: 100,000 steps in 6.2 h, ended 2026-12-29 06:28, validation loss 3.104. Calibrations in
`artifacts/v2_tier_f_train/`. Gate: `runs/v2_gate/report.md`.

**Failed**

- **Advice calibration, the same head adjusted: said 74.9%, helped 80.2%.** The mark is within 5 points; it is 5.3 off, on the
  cautious side (526 pieces of advice). All advice together is 77.2% said and 81.0% helped, and another head 79.6% and 81.7%, both
  inside. The Phase 8 network passes this mark on the same golfers (76% and 78%). The mark stands as failed. On the 4,096 golfers
  of the new-prior set the same lean shows in every group (all 77% and 80%, same head 74% and 77%, another head 79% and 82%;
  `runs/v2_advice-seed20290131/report.md`): the stated chances are about 3 points low wherever they are high.

**Passed, old network beside new, same sets**

| Check | Phase 8 network | v2 network | Mark |
|---|---|---|---|
| New prior: 80% interval holds, carry / lateral / strokes | 0.78 / 0.80 / 0.80 | 0.80 / 0.81 / 0.80 | 0.78 to 0.82 |
| Unseen readings | 0.78 / 0.80 / 0.80 | 0.80 / 0.80 / 0.80 | 0.76 to 0.84 |
| Phase 8's kind of session | 0.81 / 0.81 / 0.80 | 0.82 / 0.81 / 0.80 | 0.78 to 0.82 |
| Old against new | 0.78 / 0.80 / 0.80 | 0.80 / 0.81 / 0.80 | 0.76 to 0.84 |
| Cold start | 0.77 / 0.79 / 0.79 | 0.79 / 0.80 / 0.79 | 0.76 to 0.84 |
| By device, every device and outcome | inside | inside | 0.75 to 0.85; 0.73 to 0.87 unseen |
| Choice on Phase 8's kind of session, new minus Phase 8 | | 38% against 38%; -0.024 to +0.031 | lower end above -0.03 |
| Cold start: predicted minus true carry gap | +0.6 yd | +0.2 yd (the session's own averages: +2.0) | -1.5 to 1.5 |
| Advice at 65% or more, all | 78 and 79% | 77 and 81% | within 5 points |
| Advice, another head | 80 and 79% | 80 and 82% | within 5 points |
| Old against new: true carry gap inside the calibrated 80% range | **59%, fails** (range +/-5.8 yd) | 80% (range +/-7.5 yd) | 0.74 to 0.86 |

**Reported, not marked: share of the best possible gain from picking the highest prediction**

| Set | Phase 8 network | v2 network |
|---|---|---|
| New prior | 48% | 55% (difference +4 to +10 points, 95% interval) |
| Unseen readings | 41% | 49% |
| Old against new | 55% | 64% |
| Cold start | 48% | 52% |
| Phase 8's kind of session | 38% | 38% |

**By kind of comparison** (`scripts/v2_breakdown.py`, the networks' own predictions, new prior, 4,096 golfers): how far the predicted
carry gap is from the true one, root mean square.

| Candidate | True gap, sd | Phase 8 network | v2 network |
|---|---|---|---|
| The same head, adjusted | 7.0 yd | 5.1 | 4.8 |
| Another head, years within 5 | 11.2 | 8.7 | 8.1 |
| Another head, 6 to 15 years apart | 11.3 | 8.5 | 7.8 |
| Another head, over 15 years apart | 18.1 | 13.7 | 10.7 |
| Another head, years unknown | 13.1 | 9.4 | 8.5 |

On the old-against-new set the same error is 12.7 yd for the Phase 8 network and 10.9 for v2. On Phase 8's kind of session the
two are level (4.4 and 4.3 yd). Nothing got worse on any simulated set. Being told the year helps most where the years are far apart,
and even then its prediction is off by 10.7 yd where the gaps' sd is 18.1: models of one year differ, and so do golfers.

**Against the no-context baseline** (`runs/v2_tier_f_train-nocontext`, 10,000 steps as Phase 8's was): the network's regret is lower
on every set; the upper end of the 95% interval of the difference is -0.0059 strokes on the new prior, -0.0026 on unseen readings,
-0.0032 on Phase 8's kind of session, -0.0008 on old against new and -0.0042 on cold starts (mark: below 0).

**Gate, complete** (2026-12-29 07:15): **64 of 65 network marks passed.** The one miss is the advice for the same head adjusted.

## A new held-out check of the simulator: one magazine's per-golfer club tests

Found tonight by the test-data search (`simulator_evidence.md`, "Test data"): Plugged In Golf's tests at a fitter's, each golfer's
means for each club condition, transcribed by one research agent from the printed tables
(`data/public/pluggedingolf_myths/transcribed_driver_tests.csv`, git-ignored, copyrighted tables). We read the three tables used
here a second time ourselves, after the result: club speed and carry agree with the images in every row. Nothing in the simulator was fitted
to it, and the simulator was frozen and training before it was looked at.

**Rules, written 2026-12-28 23:58 before computing anything.** While listing the file's columns two rows were printed and seen (one
golfer's modern and 2000s drivers); nothing was changed because of them.

- *What is compared:* the simulator's prior for what a club change does to club speed (A-127, A-129, A-132), not the network.
- *Length test* (44, 45 and 46 in drivers): each golfer's club speed at 46 in over 44 in, in percent. Predicted: the same change for
  simulated golfers given the reference driver at those lengths, same parts.
- *Shaft weight test:* each golfer's club speed with the heaviest shaft over the lightest, in percent. Predicted: the same for
  simulated golfers given those shaft masses.
- *Old against new test* (four drivers from four decades, models not named): each golfer's club speed and carry with the modern
  driver over each older one. Predicted: simulated golfers with heads drawn for 2013 against 2005, 1995 and 1985.
- *Simulated golfers:* 4,000 men of handicap 5 to 15, a guess at the panels ("better than average").
- *Noise:* each condition is a block of 5 to 7 shots, so a predicted difference between two conditions carries two block offsets
  (A-132) and two averages' shot noise besides the golfer's own response.
- *Judged by:* z = (observed mean change over the panel minus predicted mean) / (predicted sd of one golfer's observed change /
  sqrt(golfers)). Within 2 is consistent; beyond is a miss, reported as one. Also reported: the sd between golfers, observed and
  predicted. Panels are 4 to 10 golfers, so this can catch a large error only.
- Whatever comes out is reported. It changes nothing in the simulator tonight.

**Result** (`scripts/held_out_club_tests.py`, run once, 2026-12-29 00:02):

| Change | Golfers | Observed mean (sd) | Predicted mean (sd of one golfer's observed change) | z | Inside the predicted 80% range |
|---|---|---|---|---|---|
| 46 in over 44 in, club speed | 5 | +1.9% (1.0) | +1.7% (2.3) | +0.2 | 5 of 5 |
| 46 in over 44 in, carry | 5 | +4.5 yd (9.1) | +3.8 yd (12.7) | +0.1 | 5 of 5 |
| 70 g shaft over 50 g, club speed | 10 | +0.5% (1.5) | -0.5% (1.9) | +1.6 | 8 of 10 |
| 70 g shaft over 50 g, carry | 10 | +5.3 yd (13.8) | -1.7 yd (13.2) | +1.7 | 8 of 10 |
| Modern over 2000s, club speed | 5 | -0.2% (2.5) | +0.2% (2.5) | -0.4 | 4 of 5 |
| Modern over 2000s, carry | 5 | -1.7 yd (12.7) | +2.8 yd (15.0) | -0.7 | 4 of 5 |
| Modern over 1990s, club speed | 5 | +0.1% (1.9) | +1.5% (2.6) | -1.2 | 4 of 5 |
| Modern over 1990s, carry | 5 | +4.6 yd (19.0) | +18.6 yd (22.9) | -1.4 | 3 of 5 |
| Modern over 1980s persimmon, club speed | 5 | +3.1% (2.5) | +3.4% (2.7) | -0.3 | 4 of 5 |
| Modern over 1980s persimmon, carry | 5 | +25.5 yd (22.8) | +42.5 yd (37.8) | -1.0 | 4 of 5 |

1. *Nothing is beyond 2.* With 5 to 10 golfers and 5 to 7 shots a club that rules out large errors only.
2. *Length is right on:* +1.9% of club speed for 2 in against +1.7% predicted, and the golfers differ less than predicted.
3. *Shaft weight leans the other way.* The heavier shaft was a little faster and longer for these ten (z +1.6 and +1.7), where the
   inertia rule says a little slower. Not a miss by the rule set, but two more panels like it would be one.
4. *Old drivers: the simulator's gaps lean large.* Club speed for the 1980s driver is right (+3.1% against +3.4%), but predicted
   carry gaps are 14 to 17 yd above the observed ones for the 1990s and 1980s drivers (z -1.4 and -1.0), and for the 1990s driver
   the observed club speed gain is nil where +1.5% is predicted. The test drivers' years within their decade, lengths and shafts are
   not known, so this is weak; it is the direction to watch.
5. *The golfers differ no more than predicted:* the sd of a club-speed change is 1.0 to 2.5% observed against 1.9 to 2.7% predicted,
   so the widened priors are not too narrow here. Panels this small cannot say whether they are too wide.

## Real data, scored once, last

**Rules written before scoring** (2026-12-28, 23:00, before any v2 network had seen a video):

- The ten old-against-new comparisons and the five of similar age are those of `docs/video_screening.md`, the same pairs, the same
  shots, the same lofts, by the same script changed in three ways only.
- *Release years* are given to the network as written in that document's table before tonight: Great Big Bertha 1997 and 2015; 360
  Ti 2003 and SIM Max 2020; 975D 1998 and GTS2 2026; M2 2016 and Stealth 2 2023; 910 2010 and GT2 2024; AMP Cell 2013 and DS-Adapt X
  2025; G5 2005 and G440 2025; Hogan Apex 1999 and i230 2022; Blueprint 2019. A year before 1990, the oldest the network trained on,
  is entered as 1990 (the 1970s Ultradyne). A club with no year in that table is entered with its year unknown (American Lady, PXG
  0211).
- *Order*: the shots are entered in the order the clubs were hit, as the video file lists them, and the session says so.
- *Lengths* stay out, as before, so that the comparison with the Phase 8 result (3 of 10) changes one thing: what the network knows.
- The range is the calibrated 80% range for the true carry gap, from the first club's shots only, as before.
- Marks: at least 6 of 10 inside for old against new, at least 3 of 5 for similar age. Whatever comes out is reported, once.

### Results (2026-12-29 07:16, each run once)

**Failed**

- **Old clubs against new: 5 of 10 true gaps inside the calibrated 80% range. The mark was at least 6.** The Phase 8 network had 3.
  Ranges would need to be 1.5 times as wide to fit best (3 times before); the mean predicted gap is +5.7 yd where the mean gap in the
  videos is +13.5.

| Golfer | Older to newer | All shots (± 1 SE) | Phase 8: predicted (80% range) | v2: predicted (80% range) | Inside |
|---|---|---|---|---|---|
| Rick Shiels | Great Big Bertha 1997 to 2015 | +38.6 ± 9.7 | -1 (-8 to +6) | +10 (-4 to +25) | no |
| Thomas Campbell | 360 Ti (2003) to SIM Max (2020) | +29.7 ± 12.2 | 0 (-7 to +8) | +11 (-5 to +26) | no |
| Elite Performance | 975D (1998) to GTS2 (2026) | +6.8 ± 2.2 | +3 (-5 to +12) | +11 (-5 to +27) | yes |
| SAS Golf | M2 (2016) to Stealth 2 (2023) | -5.1 ± 4.1 | -4 (-11 to +4) | +1 (-10 to +11) | yes |
| Michael Geiger | 910 (2010) to GT2 (2024) | -19.2 ± 12.7 | -2 (-10 to +6) | +4 (-10 to +18) | no |
| Drew Mahowald | AMP Cell (2013) to DS-Adapt X (2025) | +13.4 ± 2.7 | -1 (-9 to +7) | +2 (-11 to +15) | yes |
| Drew Mahowald | G5 (2005) to G440 (2025) | +19.2 ± 8.6 | -1 (-8 to +7) | +11 (-5 to +26) | yes |
| Ryan Rastall | 7-iron, Ultradyne 2 (1970s) to Blueprint (2019) | +13.5 ± 3.1 | -1 (-6 to +5) | +1 (-7 to +8) | no |
| Skylar Kistler | 6-iron, American Lady (old) to PXG 0211 | +32.0 ± 5.7 | +2 (-8 to +11) | +5 (-6 to +17) | no |
| Mark Brooks | 7-iron, Hogan Apex (1999) to Ping i230 (2022) | +6.6 ± 3.0 | +1 (-6 to +8) | +1 (-7 to +9) | yes |

1. *Better, and still short.* For drivers 15 or more years apart the network now expects about 10 yd and allows up to 25; two of the
   four real gaps of that kind were 30 and 39 yd. The ranges are for the true gap and these averages carry shot noise (the standard
   errors beside them), so somewhat fewer than 8 of 10 should be inside; with that noise counted the largest miss is 2.5 standard
   deviations (Skylar Kistler's irons) and the root mean square is 1.4, where 1 is right.
2. *Irons hardly moved.* The 1970s iron was entered as 1990 and at the same loft, and the simulator gives irons of equal loft little
   reason to differ: a guessed, small spread of face restitution. Both iron misses stand. The PXG pair had no years at all.
3. *The odds still favor the old club in one of the three iron tests* (Skylar Kistler's, 73% for a club 32 yd shorter; it was 83%),
   for the reason section 9 of `simulator_evidence.md` gives: irons earn nothing for distance. That is the owner's decision and was
   not changed. Ryan Rastall's old blade went from 68% to 41%.
4. *The network was not told lengths,* as before, so that one thing changed between the two columns. Rick Shiels' newer driver is
   about 1.5 in longer; whether saying so closes more of his gap was not tried, since the videos are scored once.
5. *These videos were picked for big gaps* and six of ten dropped shots, so the gaps overstate what new clubs do on average.

**Passed**

| Mark | Phase 8 network | v2 network | Mark |
|---|---|---|---|
| Clubs of similar age: true gap inside the 80% range | 4 of 5 | 5 of 5 | at least 3 |
| Owner's sessions, 64 shots, carry CRPS | 13.82 yd | 13.44 yd | worse by at most 0.3 |
| CaddieSet from 5 swings, carry CRPS | 12.1 yd | 11.9 yd | worse by at most 0.3 |
| The coverage check flags every case of section 10 | | yes (`tests/test_coverage.py`) | all |

Also on real shots, not marked: CaddieSet's irons were predicted 7.3 yd short from 5 swings and 10.5 from 15; now 1.6 and 2.0 yd
short. From 15 swings its carry CRPS is 11.2 yd (11.5 before; the golfer's own average still wins at 11.0). Lateral is unchanged or
slightly worse: owner's sessions 11.4 yd against 11.3, CaddieSet from 15 swings 9.1 against 8.9. The owner's 80% carry intervals hold
73% of shots (70% before), and 80% with our flight's carry.

## Verdict

**The Phase 8 network stays the default.** The v2 network is better than it or level with it on every comparison made, simulated
or real, except lateral on real same-club shots, which is level to slightly worse. It did not pass every mark:

| Failed | By how much |
|---|---|
| Simulator: R19's Table 7 as written | ours 5.9 yd, band 1 to 4; inside the band under the strike spread that reproduces R19's own tables |
| Simulator: women's category 3 driver lateral spread, an older holdout | 41% wide, band 40%; was 33% |
| Network: advice for the same head adjusted | says 74.9%, helps 80.2%; band 5 points |
| Real: old clubs against new | 5 of 10 inside the range; mark 6; was 3 |

(Overtaken: the owner made v2 the default on 2026-12-30, below.)

**Not done:** the Tier S network trained on the new physics is in `runs/v2_tier_s_train` (training began 07:16), but its gate
against a fresh exact posterior (`fit_reference.py`, hours of sampling) was not run.

## The switch to v2 (2026-12-30)

**The v2 network is the default, on the owner's decision, with its four missed marks known.** It was chosen over the Phase 8 network, which it beats
on both simulators, the owner's sessions, CaddieSet and the videos, and over v3, which is no better in simulation and expects too many disastrous
drives (`docs/simulator_v3_results.md`, "Verdict"). The Phase 8 network and its calibrations are untouched: `--model phase8_tier_f_train/best.pt`.

**Calibrations for sessions typed as averages**, which v2 lacked, fitted on 8,192 golfers of v2's simulator and tested on 4,096 others
(`configs/experiments/v2_patterns.yaml`, `v2_advice_averages.yaml`, `v2_carry_gap_averages.yaml`, `v2_club_tests_averages.yaml`):

| Check | Result |
|---|---|
| Advice at 65% or more: said and helped, all / same head / another head | 76 and 80% / 74 and 78% / 78 and 82% |
| Advice at 35% or less: said and helped | 23 and 22% |
| True carry gap inside the 80% range | 80% (drivers 81%, irons 80%; sessions cut short 80%) |
| Two clubs, neither the golfer's own: leaning said and right / carry gap inside | 77 and 80% / 80% |
| Golfers who adapt twice as variably as assumed: carry gap inside | 64% |

The weak spot is old: drives in the network's top bin (carry beyond almost all it trained on, 178 of 12,083 candidates) hold 62%.

**It can change advice a lot.** On the owner's saved requests, comparing one set of irons with another that was not hit, the chance of helping moved by 6, 15
and 50 points; the largest is for a change both networks warn lies beyond the clubs they trained on.

`configs/experiments/real_same_club.yaml`, `public_data.yaml` and the other configs without a prefix still name the Phase 8 network, so its published
runs can be repeated; v2's are the `v2_` ones.
