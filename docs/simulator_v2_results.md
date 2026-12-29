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

(Filled in when training ends: gate table, old network against new on the same sets.)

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
