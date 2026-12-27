# What launch monitors report

Part 1 of "What do real launch monitors report?" in `design.md`. Surveyed 2026-12-26. Source ids are in
`sources.md`. "Not stated" means the pages we could open do not say; it is not a "no".

**M** measured, **E** estimated, **C** calculated from the launch with a flight model, **R** reported but
the maker does not say how, **-** not reported, **?** not found. Only the maker's own words count for M, E and C, except note 5.

| Reading (our 14 slots) | TrackMan | GCQuad | SkyTrak (original) | SkyTrak ST Max | Square Home | Square Omni | Rapsodo MLM2PRO | Garmin R50 |
|---|---|---|---|---|---|---|---|---|
| Ball speed, launch angle, direction | M | M | M | R | M | M | M | R |
| Spin rate | M or E (1) | M | M | R | M or E (2) | M | M with RPT ball (3) | R, export says "Measured" |
| Spin axis | M | M | from back and side spin | R | M or E (2) | M | M with RPT ball (3) | R |
| Club speed | M | M, 1 marker | R, no club sensor stated | M, radar | - | M, shaft and face stickers | M | R |
| Attack angle | M (5) | M, 1 marker | - | - | M, shaft marker | M, shaft sticker | M | R |
| Path | M (5) | M, 1 marker | - | M, radar | M, shaft marker | M, shaft sticker | M | R |
| Face angle | **E** (5) | M, 4 markers | - | M, radar | **E**, shaft marker | **E**, shaft sticker | - | R |
| Dynamic loft | **E** (5) | M, 4 markers | - | - | **E**, shaft marker | **E**, shaft sticker | - | - |
| Strike location | R, 23% of shots in our file | M, mm from face centre | - | - | - | M, shaft and face stickers | - | - |
| Carry, side | tracked or C (4) | C | C | R | R | R | R | R |
| *No slot today* | | | | | | | | |
| Total | C | C | C | R | R | R | R | R |
| Apex | R | C | ? | ? | R | R | R | R |
| Descent angle | R | C | R | R | R | R | R | on screen, not in export |
| Smash factor | ball speed / club speed | ball speed / club speed | R | R | - | R | R | R |

1. Indoors a metallic sticker is needed for measured spin; without it "a calculated number will be provided"
   (`trackman-operator-training`).
2. Marked ball: measured. Normal ball: back spin estimated; side spin estimated with a club marker and
   absent without one (`square-spec-tables`).
3. Rapsodo's FAQ shows no spin without an RPT ball. Whether spin, path and attack also need a paid plan is
   unclear for this model.
4. Our file has the last point tracked: most shots were followed for a few yards ("Public data" in `design.md`).
5. For the TrackMan Pro IIIe: attack and path measured, face angle and dynamic loft calculated from an impact
   model (`leach-2017-launch-monitors`, pp. 2 and 6 of the PDF). Not confirmed for the TrackMan 4.

Sources by column: `trackman-parameter-pages`, `trackman-40-parameters`, `trackman-club-data`,
`trackman-operator-training`, `blackmore-2021-trackman`; `foresight-2023-data-guide`, `gcquad-manual`;
`skytrak-setup-guide`, `skytrak-faq`; `skytrak-features`; `square-spec-tables`, `square-exports`;
`rapsodo-mlm2pro`, `rapsodo-export`; `blummer-2025-r50`, `garmin-forum`.
The SkyTrak ST Max column is one marketing page. Garmin's own metric list would not open, so R50 is what its export holds.

## Reference points

- Path, face and direction are to the target line for Foresight (separate "face to path"), TrackMan and
  Rapsodo (path and direction). Square states it for direction only.
- TrackMan's club speed, attack and path are at the geometric centre of the head; face angle and dynamic
  loft are where the ball meets the face. On a driver, a strike 10 mm toward the toe opens the face reading by
  2 deg (`trackman-club-data`).
- Foresight strike location is in mm from the face centre.

## Published error

| Device | What is published | What we assume (per shot, then per session) |
|---|---|---|
| SkyTrak (original) | ball speed ±1 mph, launch ±1 deg, side angle ±2 deg, back and side spin ±250 rpm; what ± means is not stated | `ball_only`: 1.0 and 0.5 mph, 0.6 and 0.3 deg, 0.8 and 0.5 deg, 250 and 120 rpm |
| Rapsodo MLM2PRO against GCQuad, 1,021 shots, by Rapsodo | attack RMSE 1.42 deg, path RMSE 1.46 deg (both devices' errors together) | `radar`: attack 0.6 and 0.4, path 0.8 and 0.5 |

So our club errors look too small for consumer devices: about 1.3 deg for Rapsodo path and attack once our
own `camera` error is taken out, against 0.7 to 0.9 deg for `radar`.

**Against a lab system** (`leach-2017-launch-monitors`, Table 5; TrackMan Pro IIIe and Foresight GC2+HMT, January
2015, indoors, 8 golfers, 240 shots). The first number is the spread as an sd, driver / 7-iron: our conversion, interquartile
range / 1.349, which ignores the tails. In brackets, the median offset (device minus lab). "Ours" is per shot, then
per session.

| | TrackMan | Ours, `radar` | Foresight | Ours, `camera` |
|---|---|---|---|---|
| Ball speed, mph | 0.4 / 0.4 (+0.2 / +0.2) | 0.4, 0.2 | 0.9 / 0.6 (0.0 / +0.1) | 0.6, 0.3 |
| Launch angle, deg | 0.6 / 0.4 (0.0 / +0.3) | 0.2, 0.1 | 0.2 / 0.1 (+0.3 / +0.1) | 0.3, 0.15 |
| Direction, deg | 1.0 / 0.7 (0.0 / -0.1) | 0.3, 0.4 | 0.9 / 0.9 (-1.1 / -1.6) | 0.4, 0.4 |
| Spin rate, rpm | 68 / 20 (-63 / -44) | 175, 60 | 105 / 53 (-31 / -8) | 90, 50 |
| Club speed, mph | 1.1 / 1.3 (-0.4 / -1.6) | 0.8, 0.5 | 3.2 / 1.9 (+3.9 / +2.7) | 0.6, 0.4 |
| Attack angle, deg | 1.9 / 0.9 (-3.5 / -0.6) | 0.6, 0.4 | 1.6 / 0.4 (-0.3 / +0.7) | 0.5, 0.4 |
| Path, deg | 1.6 / 1.2 (+1.5 / +0.4) | 0.8, 0.5 | 1.7 / 1.0 (+0.1 / +0.5) | 0.6, 0.4 |
| Face angle, deg | 1.1 / 1.0 (-0.1 / -0.4) | 0.7, 0.4 | 5.1 / 2.8 (+0.8 / -0.3) | 0.5, 0.4 |
| Dynamic loft, deg | 0.9 / 0.9 (-0.5 / -0.9) | 0.8, 0.4 | 4.2 / 1.7 (+5.2 / +1.6) | 0.6, 0.4 |

- Ball readings are near ours, except direction, which is 2 to 3 times noisier, and TrackMan's launch angle. Its spin is better than ours, but
  with a metallic dot on the ball and estimated values left out.
- Club readings are noisier than ours nearly everywhere: up to 3 times for TrackMan, and 3 to 10 times for Foresight's face
  angle, dynamic loft and club speed.
- Offsets are larger than ours and differ by club (TrackMan attack: -3.5 deg driver, -0.6 7-iron). We draw one
  small offset per session, the same for every club.
- Club readings go missing: TrackMan gave attack, path, face and loft on 62% of shots, and on 19% with the wedge;
  Foresight gave club data on 75%.
- *Limits.* Devices from 2015, one of each, not a GCQuad or TrackMan 4. The authors say lights, tripods and three sets of
  markers may have interfered. Some differences are of definition (Foresight's face angle and loft against the face centre).
  So: a reason to widen error ranges, not values to copy.

## Reading real exports

- **Square** writes missing club readings as `0.0` (3 of 78 shots), which our loader would read as true zeros.
  Its club speed column has no unit and is in m/s (ball speed / club speed matches the smash column).
  "Average" and "Deviation" rows sit among the shots. Left and right are a letter in front (`L2.1`), strike is
  `T` or `H`. Vertical strike is nearly always negative (driver mean -31), so it is not from the face centre; do not load it until
  the reference is known.
- **Garmin R50** gives a negative smash factor when club speed is blank (74 of 832), and labels each spin
  reading; all 832 say "Measured".
- **TrackMan** drops readings shot by shot, several at once.
- **Rapsodo**: the FAQ says there is no CSV export, but a real export exists. It has no path or attack.

## Which extra fields earn a slot?

Share of variance explained out of sample by the readings we already have (one-off check, script not kept;
boosted trees for TrackMan and R50, quadratic ridge for the small files; TrackMan on 4,000 random shots):

| Field, from ball speed, launch, direction, spin and axis | TrackMan | R50 | Rapsodo (100) | Square (62 and 78) |
|---|---|---|---|---|
| Total | 0.98 | 0.90 | 0.99 | 0.99, 0.75 |
| Descent angle | 0.97 | not exported | 0.91 | 0.88, 0.93 |
| Apex | 0.99 | 0.96 | 0.94 | 0.86, 0.83 |

Each is nearly a restatement of the launch. When spin is hidden, apex does help recover it: 0.58 to 0.74 on
TrackMan and 0.19 to 0.51 on R50, on top of ball speed, launch and carry. Rapsodo agrees in direction (0.09 to 0.39);
the Square files are too small to tell.

The estimated readings are restatements too. Square's dynamic loft is explained to within 0.7 to 0.8 deg by launch
and attack angle, and its face angle to within 0.2 to 0.3 deg by direction and path. TrackMan's face angle
keeps 1.0 deg and the R50's 1.4 deg.

## In the simulator

Since Phase 8, Tier F draws a device per session from these tables: `configs/monitors/profiles.yaml` says
what each reports and how, `errors.yaml` how wrong it is, `behavior.yaml` how readings go missing and are
labelled (A-110 to A-113). The network sees the state of each reading and never the device's name.

## Not opened

- TrackMan's and Garmin's support articles, and MyGolfSpy's SkyTrak+ test: refused.
- GCQuad and SkyTrak exports: none found in public. SkyTrak+ product page: rate-limited.
