# Simulator v3: the corrections to v2, and what they did

Built 2026-12-29 from documents the owner supplied and open copies found the same day, against `configs/experiments/v3_marks.yaml`,
committed before anything was changed (`2eea3b7`). The corrected simulator is commit `7f6d58a`; `tier_f` now means it. Failures come
first in each section. The network's sections are filled in after tonight's training.

## What changed, and why

| Change | Before | Now | Source |
|---|---|---|---|
| Shot-to-shot spread by handicap | assembled from better players, other clubs and guesses | fitted to 77 published values: 104 amateurs with driver and 5-iron, 84 with a 5-iron | Jones 2019, Wallace 2021 (A-137) |
| A toe strike comes with a more closed face, a high one with less loft | independent | correlations -0.34 and -0.49, fitted, not reported | Jones 2019 (A-138) |
| How restitution falls with speed | three lab plates, 0.65 of their slope kept to fit whole clubs | nine real driver heads as measured; the fitted share is gone | R22-04 (A-123) |
| 1990s drivers | 44.75 in long in 1997 | 45 in | Callaway's 1998 catalogue (A-129) |
| Length far from the golfer's own | gain nearly stops after 2 in | slows (power 0.7 +/- 0.6) | Kenny 2008, R18 (A-127) |
| Driver centre of gravity | 38 mm deep, sweet spot at the face centre | 36 mm, sweet spot 2.5 mm above it | MyGolfSpy 2019 (A-025) |
| Heads since 2010 | restitution all but fixed | varies by 0.006, up to 0.845 | R22-04 (A-129) |
| Club speed's block-to-block offset | 1.0% | 0.8%, in line with the smaller shot-to-shot spread | (A-132) |

All constants, the flight emulator and the monitors' estimate formulas were refitted. Golf Digest's 2017-against-2025 robot test was
read and nothing was fitted to it.

## The simulator, before any training

**Tests:** all pass but three on record as failures, their bands unchanged.

### Failed

1. **New mark: the driver's spin axis varies 1.60 times as much as published; the mark is 0.70 to 1.40.** By category 1.58, 1.48, 1.15
   and 2.45. The spin axis follows face against path. Jones's own face scatter, by motion capture, implies more tilt than his radar
   shows, most of all in the weakest category (3.6 deg, where the next better one has 6.0). Nothing was tuned to close it.
2. **Older band: men's category 1 6-iron lateral spread is 27% wide; the band is 25%** (it was 17%). Good players' faces vary more
   than was assumed.
3. Still failing from v2: R19's Table 7 as written.

The women's category 3 driver row, 41% wide in v2 with a 40% band, is back inside at 29%.

### Passed

| Mark | Before | Now |
|---|---|---|
| What the ball does, 40 published spreads held out: typical log error, must improve | 0.318 | 0.258 |
| Ten channel averages within 0.70 to 1.40 | | 9 of 10 (the exception is above) |

### An independent look

R22-01's pooled spreads for men (every shot, all golfers of a category) were not used for the within-golfer fit. Ours over the
report's, categories 1 to 4:

| | v2 | Now |
|---|---|---|
| Ball speed | 1.40, 1.01, 0.85, 0.79 | 1.42, 1.02, 0.88, 0.90 |
| Spin rate | 1.11, 0.79, 0.77, 0.79 | 1.12, 0.83, 0.86, 0.99 |
| Lateral | 1.06, 1.12, 1.10, 1.14 | 1.19, 1.16, 1.05, 1.00 |
| Launch angle | 1.14, 1.02, 0.89, 1.13 | 1.09, 1.00, 0.97, 1.38 |

Better where v2 was too tight, worse for category 1 lateral and category 4 launch. Weak drivers of the ball now top or sky more
often: 1.7% of drives by 20 to 28 handicaps leave at under 1.1 times club speed, against 0.6%. No source was found for how often.
