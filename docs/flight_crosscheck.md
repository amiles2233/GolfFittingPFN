# Flight and roll cross-check against OpenGolfCoach and libgolf

First run 2026-12-22; rerun 2026-12-27 (same seed, 20261222) after the ball flight was refitted and the bounce
model corrected ("Flight refit" in `docs/design.md`). Every number here is from the rerun. The other two simulators
returned identical outputs both times, so what changed is ours alone.

Reproduce with `scripts/crosscheck_flight.py` (instructions in its docstring); outputs go to `runs/flight_crosscheck-seed20261222/`. Nothing in `configs/physics/`
or `sim/` was changed because of it. Disagreements and their status are logged as A-014 to A-017 and A-032 in
`docs/assumptions.md`.

## What was compared

- **Ours**: the RK4 flight, bounce and roll in `sim/flight.py` with the current `configs/physics/`,
  and separately the emulator in `sim/surrogate.py`.
- **OpenGolfCoach** 0.3.0 (`opengolfcoach-0-3-0`, Apache-2.0), from PyPI in a scratch
  environment. Point-mass flight at 500 Hz; run-out is a rule in landing speed and descent angle,
  with no bounce or spin.
- **libgolf** 4.7.0 (`libgolf-4-7-0`, GPL-3.0), built privately against a harness of ours kept
  outside the repository. Flight after Nathan's calculator, then bounce and roll on its default
  fairway. Time step 1 ms (its default is 10 ms).

Each gets the same launch: ball speed, launch angle, spin rate, spin-axis tilt, azimuth. All three
get the same air (sea level, 15 C, dry; A-001). Their gravity differs from ours in the third
decimal. Outcomes are reduced the same way: carry is the downrange distance of the first landing,
roll the distance from that landing to where the ball stops, total the downrange distance there.

**Conditions.** 200 seeded draws: driver, 4-iron, 6-iron, 8-iron and pitching wedge, times four
speed bands, ten each (`configs/experiments/flight_crosscheck.yaml`). Bands scale the TrackMan PGA
row's ball speed by 1.00 (tour), 0.86 (fast), 0.76 (average) and 0.62 (slow); driver spin and
launch rise for slower bands as in TrackMan Combine averages, and iron spin falls with ball speed
as in R22-01's 6-irons. Driver ball speed runs 103-175 mph, 6-iron 78-135, wedge 63-104. Tilt is
uniform in +/-15 deg and azimuth in +/-4 deg. **The pitching wedge is outside our model's scope**
(no wedges, no turf interaction) and is shown for completeness only.

**Published averages.** The same three models were also given the published mean launch of every
TrackMan tour row (PGA and LPGA, driver to pitching wedge) and every R22-01 group (drivers and
6-irons, by sex and handicap category; the driver launch means were transcribed from Table 6 for
this check). R22-01 pools all shots, mishits included, so a model given the mean launch should come
out above the mean carry; by how much is unknown.

## Results by club and speed band

Means over the ten conditions in each cell. Each cell gives our value, then OpenGolfCoach and
libgolf as their value minus ours.

**Carry** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 273: -6 / +1 | 230: +5 / +1 | 189: +9 / +1 | 141: +8 / -2 | 208: +4 / +0 |
| 4i | 207: +12 / +8 | 165: +14 / -1 | 134: +13 / -5 | 85: +6 / -5 | 148: +11 / -1 |
| 6i | 183: +7 / +11 | 150: +9 / +1 | 125: +6 / -3 | 85: +2 / -7 | 136: +6 / +0 |
| 8i | 160: +0 / +4 | 135: +1 / -0 | 109: +0 / -5 | 77: -3 / -7 | 120: -1 / -2 |
| pw (out of scope) | 131: -3 / -3 | 112: -4 / -6 | 95: -5 / -7 | 69: -6 / -8 | 102: -5 / -6 |

**Apex** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 30: -3 / +0 | 26: +2 / -1 | 20: +2 / -1 | 15: +2 / -1 | 23: +1 / -1 |
| 4i | 32: +5 / -6 | 17: +2 / -4 | 11: +1 / -2 | 5: +0 / -1 | 16: +2 / -3 |
| 6i | 35: +5 / -6 | 20: +3 / -4 | 15: +2 / -3 | 7: +0 / -1 | 19: +2 / -4 |
| 8i | 34: +4 / -5 | 23: +3 / -3 | 14: +1 / -2 | 8: +0 / -1 | 20: +2 / -3 |
| pw (out of scope) | 32: +3 / -4 | 23: +1 / -3 | 17: +0 / -2 | 10: -0 / -1 | 20: +1 / -2 |

**Descent angle** (deg).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 36: -1 / +2 | 36: +4 / -0 | 32: +4 / -2 | 30: +4 / -2 | 34: +3 / -0 |
| 4i | 44: +7 / -5 | 32: +5 / -6 | 26: +3 / -5 | 17: +1 / -2 | 30: +4 / -4 |
| 6i | 47: +6 / -3 | 38: +6 / -5 | 32: +5 / -5 | 24: +3 / -2 | 35: +5 / -4 |
| 8i | 49: +5 / +1 | 42: +6 / -1 | 34: +6 / -2 | 28: +4 / -1 | 38: +5 / -1 |
| pw (out of scope) | 50: +4 / +3 | 45: +5 / +2 | 41: +5 / +2 | 34: +4 / +2 | 43: +4 / +2 |

**Lateral at landing**: their lateral per unit of ours, least squares through the origin
(OpenGolfCoach / libgolf). Mean differences are within 1 yd everywhere, as the draws are symmetric.

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 0.97 / 1.01 | 1.09 / 0.94 | 1.13 / 0.94 | 1.12 / 0.84 | 1.04 / 0.97 |
| 4i | 1.12 / 0.83 | 1.16 / 0.79 | 1.17 / 0.78 | 1.10 / 0.83 | 1.14 / 0.81 |
| 6i | 1.11 / 0.84 | 1.12 / 0.70 | 1.12 / 0.76 | 1.05 / 0.82 | 1.11 / 0.81 |
| 8i | 1.06 / 0.74 | 1.07 / 0.75 | 1.05 / 0.80 | 0.98 / 0.70 | 1.07 / 0.75 |
| pw (out of scope) | 1.07 / 0.71 | 1.04 / 0.75 | 1.00 / 0.74 | 0.95 / 0.79 | 1.04 / 0.73 |

**Roll** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 21: -11 / -14 | 21: -15 / -18 | 24: -17 / -23 | 26: -19 / -25 | 23: -15 / -20 |
| 4i | 11: -8 / -11 | 22: -16 / -22 | 27: -18 / -28 | 36: -20 / +6 | 24: -16 / -14 |
| 6i | 5: -3 / -6 | 14: -10 / -15 | 18: -13 / -20 | 28: -20 / -30 | 16: -11 / -18 |
| 8i | 1: +1 / -3 | 6: -4 / -9 | 13: -9 / -15 | 20: -15 / +17 | 10: -7 / -3 |
| pw (out of scope) | -0: +2 / -3 | 2: +0 / +16 | 7: -4 / +28 | 12: -9 / +23 | 5: -3 / +16 |

libgolf's roll has two regimes: steep or high-spin landings check back 1-2 yd, and shallow
landings (slow 4-irons and 8-irons, slower wedges) run 45-110 yd. The cell means mix the two.

**Total** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 293: -17 / -13 | 251: -10 / -16 | 212: -8 / -22 | 167: -11 / -27 | 231: -11 / -20 |
| 4i | 218: +4 / -2 | 186: -1 / -23 | 161: -5 / -33 | 121: -14 / +0 | 172: -4 / -14 |
| 6i | 188: +4 / +5 | 163: -1 / -14 | 143: -6 / -23 | 113: -18 / -37 | 152: -5 / -17 |
| 8i | 161: +1 / +1 | 141: -3 / -9 | 122: -9 / -20 | 97: -18 / +10 | 130: -7 / -5 |
| pw (out of scope) | 131: -2 / -6 | 114: -4 / +10 | 102: -10 / +20 | 81: -15 / +15 | 107: -8 / +10 |

## Against published measurements

Error of each model, given the published mean launch, against the published outcome: bias, then rms
(yards, degrees for descent). Our flight is fitted to the PGA rows and our run to the men's R22-01 rows, so those are not
independent tests of ours; the LPGA rows and women's R22-01 rows are.

| rows | outcome | ours | OpenGolfCoach | libgolf |
|---|---|---|---|---|
| TrackMan tour, driver and 4-9 iron (14) | carry | -2.2, 4.0 | +1.2, 4.3 | +1.3, 3.7 |
|  | apex | -0.0, 1.0 | +3.0, 4.0 | -4.1, 4.6 |
|  | descent | -2.6, 3.0 | +3.0, 3.2 | -4.1, 6.0 |
| TrackMan PGA, the same clubs (7) | carry | -3.1, 3.3 | +0.8, 5.6 | +2.5, 4.2 |
| TrackMan LPGA, the same clubs (7) | carry | -1.3, 4.6 | +1.7, 2.5 | +0.0, 3.1 |
| TrackMan PGA 4-6 iron (3) | carry | -3.9, 3.9 | +6.6, 7.0 | +5.9, 5.9 |
|  | descent | -4.3, 4.4 | +2.6, 2.8 | -9.4, 9.6 |
| TrackMan LPGA 4-6 iron (3) | carry | -5.6, 6.4 | +2.2, 2.3 | -2.1, 3.6 |
| TrackMan 7-9 iron (6) | carry | -0.2, 2.8 | -1.0, 2.5 | +1.1, 2.3 |
| TrackMan pitching wedge (2), out of scope | carry | -3.1, 4.6 | -7.6, 8.0 | -7.7, 7.8 |
| R22-01 drivers, men categories 1-4 (4) | carry | +12.7, 13.1 | +22.5, 23.1 | +13.0, 13.3 |
| R22-01 drivers, all groups (10) | run (total minus carry) | -3.9, 5.4 | -21.0, 21.3 | -26.9, 27.6 |
| R22-01 drivers, women (5) | run (total minus carry) | -3.9, 4.6 | -23.2, 23.2 | -31.5, 32.0 |
| R22-01 6-irons, all groups (10) | carry | +5.1, 6.6 | +12.1, 14.0 | +3.7, 6.2 |
|  | run (total minus carry) | +0.1, 3.5 | -13.2, 13.4 | -19.5, 19.9 |

Full row-by-row values: `published.csv` in the run directory.

## What the refit and the bounce fix changed

| ours against published means, rms | 2026-12-22 | 2026-12-27 |
|---|---|---|
| TrackMan tour, driver and 4-9 iron: carry | 4.5 yd | 4.0 yd |
| the same, LPGA only (not fitted) | 5.6 yd | 4.6 yd |
| the same, apex / descent | 1.3 yd / 3.1 deg | 1.0 yd / 3.0 deg |
| TrackMan LPGA 4-6 iron: carry (not fitted) | 7.6 yd | 6.4 yd |
| R22-01 drivers, women: run (not fitted) | 5.7 yd | 4.6 yd |
| R22-01 6-irons, all groups: run | 4.4 yd | 3.5 yd |
| R22-01 drivers, men categories 1-4: carry | 10.4 yd | 13.1 yd |
| R22-01 6-irons, all groups: carry | 5.6 yd | 6.6 yd |
| TrackMan pitching wedge, out of scope: carry | 3.1 yd | 4.6 yd |

The R22-01 carry rows pool mishits, so a higher carry there is not clearly worse. The wedge is.

## Findings

1. **Carry, overall.** Against TrackMan tour averages the three models are about equally good
   (rms 4.0, 4.3 and 3.7 yd). (A-014)
2. **Carry, long irons.** Better than before but still our weak spot: given TrackMan's launch, our 4-iron to
   6-iron carry 4 yd short of the PGA rows and 6 short of the LPGA rows (8 at the 4-iron), while OpenGolfCoach is
   2 yd long and libgolf 2 short on the LPGA rows. The refit's two extra constants helped by about 1 yd. Open.
   (A-014)
3. **Carry by speed.** Below tour speed our drives carry 5-9 yd less than OpenGolfCoach's (7-12 before) and are now
   within 2 yd of libgolf's. Given R22-01's amateur launch means all three carry further than R22-01's mean
   carry: ours and libgolf by 13 yd for men, OpenGolfCoach by 23. No change. (A-015)
4. **Apex and descent.** Our apex is the closest of the three to TrackMan (rms 1.0 yd). Our descent is still 2.6
   deg shallow on average and 4.3 on PGA long irons; OpenGolfCoach is about as far off in the steep
   direction. Open: TrackMan's landing angles may be partly modelled, which we have not verified, and our turf
   parameters were calibrated through our own descent angles. (A-016)
5. **Curvature.** Per degree of tilt OpenGolfCoach curves irons 7-14% more than we do and libgolf 19-25% less. No
   verified source measures curvature for a given spin axis, so this stays open. (A-017)
6. **Roll.** Still the largest disagreement, and published run-out still sides with us: given R22-01's launch means we
   are within 5 yd rms of its run for drivers and 4 for 6-irons; the others miss by 13-28. Neither documents a
   calibration to measured run-out. Good players' 6-irons, 3-9 yd before the bounce fix, now run 7-12 yd against
   13-14. Our run is short for tour drives (20 yd against 32) and long for the slowest women's 6-irons (29-30
   against 24). (A-032)
7. **Emulator against our ODE.** All 200 conditions are inside its domain. Largest differences: carry 0.3 yd, lateral
   0.1, apex 0.1, roll 0.4, total 0.5. It adds no disagreement of its own.
8. **Wedges (out of scope).** Both others carry the pitching wedge 5-6 yd less than we do, and given TrackMan's launch
   they are 8 yd short of it while we are 3 yd short, from 1 before the refit. Not acted on.

## Caveats

- These are comparisons with other models; only the published rows are measurements. Every
  published row is an average, and R22-01 pools mishits.
- The slow 4-iron and 8-iron cells launch low (apex 5-8 yd). Those are edge conditions, and they
  are where libgolf's roll switches regime.
- libgolf works in 32-bit floats; OpenGolfCoach steps at 2 ms with a first-order scheme. Neither is
  likely to matter at the 1 yd level.
- Our harness takes libgolf's carry at the first downward crossing of the ground, interpolated
  between 1 ms steps, and its stopping point from its final state.
