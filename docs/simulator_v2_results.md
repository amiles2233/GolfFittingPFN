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
  inside. The Phase 8 network passes this mark on the same golfers (76% and 78%). The mark stands as failed.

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
and about a third of the gap between old and new heads is still unexplained even then: models of one year differ, and so do golfers.

(Regret against the no-context baseline: filled in below when the baseline has trained.)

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
