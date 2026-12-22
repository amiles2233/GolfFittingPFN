# Flight and roll cross-check against OpenGolfCoach and libgolf

Run 2026-12-22, seed 20261222. Reproduce with `scripts/crosscheck_flight.py` (instructions in its
docstring); outputs go to `runs/flight_crosscheck-seed20261222/`. Nothing in `configs/physics/`
or `sim/` was changed. Disagreements and their status are logged as A-014 to A-017 and A-032 in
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
| driver | 273: -7 / +0 | 228: +7 / +3 | 186: +12 / +4 | 138: +10 / +1 | 206: +6 / +2 |
| 4i | 206: +13 / +9 | 162: +16 / +2 | 132: +15 / -3 | 84: +8 / -4 | 146: +13 / +1 |
| 6i | 183: +7 / +10 | 149: +9 / +2 | 124: +7 / -2 | 84: +3 / -6 | 135: +7 / +1 |
| 8i | 163: -2 / +2 | 136: +0 / -1 | 110: -0 / -5 | 76: -3 / -7 | 121: -1 / -3 |
| pw (out of scope) | 134: -6 / -5 | 114: -6 / -8 | 96: -6 / -8 | 69: -7 / -8 | 103: -6 / -7 |

**Apex** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 30: -3 / +0 | 26: +2 / -0 | 19: +3 / -1 | 14: +2 / -1 | 22: +1 / -0 |
| 4i | 31: +5 / -6 | 16: +3 / -3 | 11: +2 / -2 | 5: +0 / -1 | 16: +2 / -3 |
| 6i | 35: +5 / -6 | 20: +3 / -4 | 14: +2 / -3 | 7: +0 / -1 | 19: +3 / -4 |
| 8i | 35: +4 / -5 | 23: +2 / -3 | 14: +1 / -2 | 8: +0 / -1 | 20: +2 / -3 |
| pw (out of scope) | 32: +2 / -5 | 23: +1 / -3 | 17: +0 / -2 | 10: -0 / -1 | 21: +1 / -3 |

**Descent angle** (deg).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 36: -1 / +1 | 36: +4 / -0 | 32: +4 / -2 | 30: +4 / -2 | 34: +3 / -1 |
| 4i | 44: +7 / -5 | 32: +5 / -6 | 26: +3 / -5 | 17: +1 / -2 | 29: +4 / -4 |
| 6i | 47: +7 / -3 | 38: +6 / -5 | 32: +5 / -5 | 24: +3 / -2 | 35: +5 / -4 |
| 8i | 49: +6 / +1 | 42: +6 / -1 | 34: +6 / -2 | 28: +4 / -1 | 38: +5 / -1 |
| pw (out of scope) | 50: +4 / +3 | 45: +5 / +2 | 41: +5 / +2 | 34: +4 / +2 | 42: +4 / +2 |

**Lateral at landing**: their lateral per unit of ours, least squares through the origin
(OpenGolfCoach / libgolf). Mean differences are within 1 yd everywhere, as the draws are symmetric.

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 0.99 / 1.03 | 1.12 / 0.97 | 1.16 / 0.97 | 1.17 / 0.87 | 1.07 / 0.99 |
| 4i | 1.14 / 0.85 | 1.20 / 0.82 | 1.21 / 0.80 | 1.13 / 0.85 | 1.17 / 0.83 |
| 6i | 1.10 / 0.83 | 1.12 / 0.71 | 1.14 / 0.78 | 1.07 / 0.84 | 1.10 / 0.81 |
| 8i | 1.01 / 0.70 | 1.05 / 0.74 | 1.04 / 0.79 | 0.98 / 0.71 | 1.03 / 0.73 |
| pw (out of scope) | 1.00 / 0.67 | 1.00 / 0.71 | 0.98 / 0.72 | 0.94 / 0.78 | 0.99 / 0.69 |

**Roll** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 27: -17 / -20 | 23: -17 / -19 | 26: -19 / -24 | 25: -18 / -25 | 25: -18 / -22 |
| 4i | 5: -2 / -4 | 22: -16 / -22 | 27: -17 / -28 | 31: -15 / +11 | 21: -13 / -11 |
| 6i | -0: +2 / -0 | 12: -8 / -13 | 17: -12 / -19 | 24: -16 / -25 | 13: -8 / -14 |
| 8i | -1: +3 / -1 | 4: -1 / -6 | 12: -8 / -15 | 17: -12 / +20 | 8: -5 / -0 |
| pw (out of scope) | -2: +3 / -2 | 0: +2 / +18 | 5: -2 / +30 | 10: -7 / +25 | 3: -1 / +18 |

libgolf's roll has two regimes: steep or high-spin landings check back 1-2 yd, and shallow
landings (slow 4-irons and 8-irons, slower wedges) run 45-110 yd. The cell means mix the two.

**Total** (yd).

| club | tour | fast | average | slow | all |
|---|---|---|---|---|---|
| driver | 300: -23 / -20 | 250: -9 / -16 | 211: -7 / -21 | 164: -8 / -24 | 231: -12 / -20 |
| 4i | 211: +11 / +5 | 184: +1 / -21 | 158: -2 / -30 | 115: -8 / +7 | 167: +0 / -10 |
| 6i | 183: +9 / +10 | 161: +1 / -11 | 142: -5 / -21 | 108: -13 / -31 | 148: -2 / -13 |
| 8i | 161: +1 / +1 | 140: -1 / -7 | 122: -9 / -20 | 94: -15 / +13 | 129: -6 / -3 |
| pw (out of scope) | 132: -3 / -7 | 114: -5 / +10 | 101: -8 / +22 | 80: -14 / +17 | 107: -7 / +10 |

## Against published measurements

Error of each model, given the published mean launch, against the published outcome: bias, then rms.

| rows | outcome | ours | OpenGolfCoach | libgolf |
|---|---|---|---|---|
| TrackMan tour, driver and 4-9 iron (14) | carry (yd) | -2.0, 4.5 | +1.2, 4.3 | +1.3, 3.7 |
| | apex (yd) | +0.0, 1.3 | +3.0, 4.0 | -4.1, 4.6 |
| | descent (deg) | -2.7, 3.1 | +3.0, 3.2 | -4.1, 6.0 |
| TrackMan PGA 4-6 iron (3) | carry | -4.3, 4.4 | +6.6, 7.0 | +5.9, 5.9 |
| TrackMan LPGA 4-6 iron (3) | carry | -6.6, 7.6 | +2.2, 2.3 | -2.1, 3.6 |
| TrackMan 7-9 iron (6) | carry | +1.4, 2.9 | -1.0, 2.5 | +1.1, 2.3 |
| TrackMan pitching wedge (2), out of scope | carry | -0.7, 3.1 | -7.6, 8.0 | -7.7, 7.8 |
| R22-01 drivers, men categories 1-4 (4) | carry | +10.0, 10.4 | +22.5, 23.1 | +13.0, 13.3 |
| R22-01 drivers, all groups (10) | run (total minus carry) | -4.3, 5.2 | -21.0, 21.3 | -26.9, 27.6 |
| R22-01 6-irons, all groups (10) | carry | +4.0, 5.6 | +12.1, 14.0 | +3.7, 6.2 |
| | run | -2.6, 4.4 | -13.2, 13.4 | -19.5, 19.9 |

Full row-by-row values: `published.csv` in the run directory.

## Findings

1. **Carry, overall.** Against TrackMan tour averages the three models are about equally good
   (rms 4.5, 4.3 and 3.7 yd). The two others disagree with each other by more than either
   disagrees with us. No change. (A-014)
2. **Carry, long irons.** This is where we are weakest and where a published number sides with the
   others: 4-iron to 6-iron, given TrackMan's launch, we carry 4 yd short of the PGA rows (the
   known gap) and 7 yd short of the LPGA rows (10 at the 4-iron), while OpenGolfCoach is 2 yd long
   and libgolf 2 yd short on the LPGA rows. Those shots fly at spin ratios 0.15-0.2, inside the
   1990s-ball regression rather than the fitted extension. Open; any fix means touching
   `aero.yaml`, recalibrating and refitting the emulator, which invalidates the Phase 4-6 results.
   (A-014)
3. **Carry by speed.** Below tour speed our drives carry 7-12 yd less than OpenGolfCoach's
   because our drag rises as speed falls (A-012) and theirs does not. Published means do not
   favour them: at LPGA speed all three are within 4 yd, and given R22-01's amateur launch means
   all three carry further than R22-01's mean carry, ours least. No change. (A-015)
4. **Apex and descent.** Our apex is the closest of the three to TrackMan (rms 1.3 yd). Our
   descent is 2.7 deg shallow on average and 4.4 on PGA long irons; OpenGolfCoach is about as far
   off in the steep direction. Open: TrackMan's landing angles may be partly modelled, which we
   have not verified, and our turf parameters were calibrated through our own descent angles.
   (A-016)
5. **Curvature.** Per degree of tilt OpenGolfCoach curves irons 10-20% more than we do and libgolf
   15-30% less. No verified source measures curvature for a given spin axis, so this stays open.
   (A-017)
6. **Roll.** The largest disagreement, and published run-out sides with us. Our drives run 23-27
   yd; theirs run 1-9. R22-01's total minus carry is 19-37 yd for drivers, and our run, given its
   launch means, is within 5 yd rms of it for drivers and 4 yd for 6-irons; theirs miss by 13-28.
   Neither of them documents a calibration to measured run-out. Our known driver run-out gap stands
   as logged in `docs/design.md`. Open item: at good players' 6-iron mean launch we run 3-9 yd
   against R22-01's 13-14. (A-032)
7. **Emulator against our ODE.** All 200 conditions are inside its domain. Largest differences:
   carry 0.3 yd, lateral 0.1, roll and total 0.7. It adds no disagreement of its own.
8. **Wedges (out of scope).** Both others carry the pitching wedge 5-8 yd less than we do, and
   given TrackMan's launch they are 8 yd short of it while we are within 1 yd on average. Not
   acted on.

## Caveats

- These are comparisons with other models; only the published rows are measurements. Every
  published row is an average, and R22-01 pools mishits.
- The slow 4-iron and 8-iron cells launch low (apex 5-8 yd). Those are edge conditions, and they
  are where libgolf's roll switches regime.
- libgolf works in 32-bit floats; OpenGolfCoach steps at 2 ms with a first-order scheme. Neither is
  likely to matter at the 1 yd level.
- Our harness takes libgolf's carry at the first downward crossing of the ground, interpolated
  between 1 ms steps, and its stopping point from its final state.
