# Assumptions

Every physics or biomechanics assumption the simulator makes, with its source and how far to
trust it. Modelling and scope decisions that are not physical claims live in `design.md`.

Confidence levels:

- `well-established`: standard physics or a definition; a published measurement we have opened.
- `plausible`: consistent with published work or common fitting practice, but the specific form
  or magnitude is not pinned down by a source we have verified.
- `guess`: our judgment. Expect to revise it. These are the first candidates for wide priors and
  for the prior-shift tests.

A source id must exist in `sources.md`. If that entry is still `TODO-verify`, the assumption is
provisional whatever its confidence says.

`tests/test_provenance.py` parses this table. Keep source ids in backticks.

| ID | Assumption | Source | Confidence | Used in |
|---|---|---|---|---|
| A-001 | Air is the standard atmosphere at sea level and 15 C, constant over the flight. | `nasa-atmosphere-model`, `iso-2533-standard-atmosphere` | well-established | `configs/physics/environment.yaml` |
| A-002 | Gravitational acceleration is the standard value, constant. | `nist-codata-gn` | well-established | `configs/physics/environment.yaml` |
| A-003 | No wind, one temperature, one altitude. The tour averages used as benchmarks were recorded in varied weather and are not normalized as far as the page says. | `own-judgment` | guess | `sim/flight.py` |
| A-004 | The ball sits at the conformance limits: maximum mass, minimum diameter. | `rules-of-golf-equipment` | plausible | `configs/physics/ball.yaml` |
| A-005 | The ball is a uniform solid sphere for rotation (I = 0.4 m r^2), and one ball model serves everyone. | `own-judgment` | guess | `configs/physics/ball.yaml` |
| A-010 | Drag and lift depend only on spin ratio and Reynolds number, with the regression printed for one 1990s ball (spin ratio 0.04-0.22, Re 0.81-2.00e5). | `us6186002-aero` | well-established | `configs/physics/aero.yaml` |
| A-011 | Beyond spin ratio 0.22, where all irons fly, drag and lift grow linearly at slopes fitted to PGA averages. Extrapolating the regression instead misses 7-iron carry by 85 yd or more. | `trackman-tour-averages` | plausible | `configs/physics/aero.yaml` |
| A-012 | A modern ball has less drag at high speed: an extra Reynolds slope fitted to PGA averages. The direction agrees with a drag coefficient near 0.2 at high speed. | `trackman-tour-averages`, `lyu-2018-still-air` | plausible | `configs/physics/aero.yaml` |
| A-013 | Spin decays in proportion to spin times speed; the spin axis keeps its direction. | `us6186002-aero` | plausible | `sim/flight.py` |
| A-020 | Impact is an instantaneous collision of two rigid bodies. The shaft exerts no force during it, and the head is not rotating beforehand. | `own-judgment` | guess | `sim/impact.py` |
| A-021 | The contact sticks: no sliding on the face at any loft in scope (driver to 9-iron), dry and clean. | `own-judgment` | guess | `sim/impact.py` |
| A-022 | Normal restitution is one constant per head type, whatever the speed or strike location. The fitted driver value (0.875) is above the 0.83 rule limit, so it is an effective number: it also absorbs shaft mass and TrackMan's club-speed reference point. | `trackman-parameter-pages`, `usga-randa-r22-01`, `hyton-driver-head` | plausible | `configs/physics/impact.yaml` |
| A-023 | Tangential restitution is one constant per head type. For the driver it trades off against the fitted strike heights, so neither is well determined alone. | `trackman-parameter-pages`, `usga-randa-r22-01` | plausible | `configs/physics/impact.yaml` |
| A-024 | The head's principal inertia axes line up with the face (normal, heel-toe, vertical); products of inertia are ignored. | `own-judgment` | guess | `sim/impact.py` |
| A-025 | Driver CG depth 38 mm, inertia about the heel-toe axis 3200 g cm^2, bulge and roll 12 in, sweet spot at the face centre. These set the size of gear effect. | `own-judgment` | guess | `configs/prior/clubs.yaml` |
| A-026 | Differences in published driver spin between skill groups, beyond spin loft, come from strike height. Implied: tour men about 7 mm above the sweet spot, amateur men within 3 mm of it. | `trackman-parameter-pages` | guess | `configs/prior/population_anchors.yaml` |
| A-027 | Iron head CG depth and inertias follow one set of heads from a 2005-era patent, reading its unlabelled inertia unit as kg mm^2. | `us7559850-iron-heads` | plausible | `configs/prior/clubs.yaml` |
| A-028 | Irons resist twisting on off-centre strikes 2.3 times as much as those head inertias imply. An effective factor fitted to men's 6-irons, too large to be real head inertia alone; it may also absorb shaft and hosel stiffness, measurement scatter in strike location, or errors in A-027. Checked on women's 6-irons. | `usga-randa-r22-01` | plausible | `configs/physics/impact.yaml` |
| A-029 | R22-01's strike heights share one unstated origin (fitted, 6 mm above the sweet spot) and its loft reads 2 deg high for our model. Its handicap categories are placed at 2.5, 9, 16.5 and 24.5, from our recollection of the CONGU limits. | `usga-randa-r22-01`, `own-judgment` | guess | `scripts/calibrate_physics.py` |
| A-030 | Bounce: turf acts as a surface tilted back in proportion to speed and landing angle, with restitution falling with speed. The ball leaves rolling. Form and coefficients recalled, not checked against the paper. | `penner-2002-run` | plausible | `configs/physics/ground.yaml` |
| A-031 | Turf tilt rises with about the square of landing angle, and a rolling ball slows at 1.3 g, which must include skidding and grass drag. Both fitted to men's run-out. The report's totals may themselves be computed by the launch monitor, not measured. One turf condition everywhere. | `usga-randa-r22-01`, `golfmonthly-2024-driving` | plausible | `configs/physics/ground.yaml` |
| A-040 | Delivery responds linearly to spec changes, each spec independently, with coefficients that are fixed per golfer and independent of skill and of each other. | `own-judgment` | guess | `sim/delivery.py` |
| A-041 | Length changes club speed by 0.7 +/- 0.7 mph per inch. | `kenny-2009-shaft-length` | plausible | `configs/prior/adaptation.yaml` |
| A-042 | Head mass changes club speed by -0.02 +/- 0.06 mph per gram: usually nothing, sometimes either way. | `haeufle-2012-club-mass` | plausible | `configs/prior/adaptation.yaml` |
| A-043 | Shaft mass changes club speed by -0.02 +/- 0.04 mph per gram. | `yang-2024-shaft-weight`, `joyce-2012-shaft-mass` | plausible | `configs/prior/adaptation.yaml` |
| A-044 | Flex has almost no average effect on speed, loft or face, but individual golfers differ by up to 1 m/s and a few degrees. | `mackenzie-2016-stiffness` | plausible | `configs/prior/adaptation.yaml` |
| A-045 | A heavier shaft lowers attack angle and dynamic loft on average. | `joyce-2012-shaft-mass` | plausible | `configs/prior/adaptation.yaml` |
| A-046 | About 90% (+/- 15%) of a static loft change reaches the ball. | `own-judgment` | guess | `configs/prior/adaptation.yaml` |
| A-047 | Length and head mass shift path, face, attack angle and strike location in unknown directions (zero-mean, wide). | `own-judgment` | guess | `configs/prior/adaptation.yaml` |
| A-048 | Longer clubs widen shot-to-shot spread by about 5% per inch; mass and flex change it in unknown directions. | `own-judgment` | guess | `configs/prior/adaptation.yaml` |
| A-049 | Delivered lie error rises 1 degree per inch of length, and lie error tilts the face about the target line (geometry). | `own-judgment` | guess | `sim/delivery.py` |
| A-050 | Shaft torque, bend profile, grip size, face texture and club aerodynamics are left out. | `own-judgment` | guess | `sim/club.py` |
| A-060 | Launch monitor error is Gaussian and independent across channels, plus a constant offset per session. | `own-judgment` | guess | `sim/measurement.py` |
| A-061 | All error sizes. None comes from a source we could open; the spin and radar club-speed values echo a vendor's robot test seen in a search summary. | `own-judgment` | guess | `configs/monitors/` |
| A-062 | SkyTrak-class devices back-calculate club speed from ball speed and an assumed smash factor. | `own-judgment` | guess | `configs/monitors/ball_only.yaml` |
| A-063 | Camera and ball-only monitors compute carry with a flight model as good as ours. | `own-judgment` | guess | `sim/measurement.py` |
| A-070 | Club speed by handicap and sex follows R22-01's drivers. Mean driver attack angle and loft still follow TrackMan Combine users, who swing faster than R22-01's golfers. | `usga-randa-r22-01`, `trackman-parameter-pages` | plausible | `configs/prior/skills.yaml`, `configs/prior/population_anchors.yaml` |
| A-071 | Amateur iron attack angle and delivered loft are shaded between tour values and two groups in one 7-iron study. | `own-judgment` | guess | `configs/prior/population_anchors.yaml` |
| A-072 | Who turns up: 20% women, handicaps around 14 (men) and 20 (women). Tour players sit at -5 and bogey golfers at 20. Handicap plus a shift is lognormal, which sets how skills curve with handicap. | `own-judgment` | guess | `configs/prior/skills.yaml`, `configs/prior/population.yaml` |
| A-073 | Golfers who hit up deliver more loft (0.6 deg per deg with driver). Independent draws would double the spin differences seen between elite golfers. | `own-judgment` | guess | `configs/prior/population.yaml` |
| A-074 | Golfers miss toward the toe by 4 mm on average, and path averages 3 deg left with driver and 1 deg left with irons. | `own-judgment`, `mackenzie-2018-torque` | guess | `configs/prior/population.yaml` |
| A-075 | Shot-to-shot spread at a 10 handicap: strike sd 11 mm along the face, face angle sd 2 deg, attack sd 0.9 deg. Published values are for lower handicaps with other clubs, scaled up. | `mackenzie-2018-torque`, `robertson-2012-irons` | plausible | `configs/prior/population.yaml` |
| A-076 | Shot-to-shot spread of path, loft and vertical strike with driver at a 10 handicap, and the correlations between channels other than path and face. R22-01 pools golfers and shots, so how its totals split between the two rests on these. | `own-judgment` | guess | `configs/prior/population.yaml` |
| A-077 | Swing errors are Gaussian around the golfer's mean: no fatigue, learning or warm-up. Mishits are the tails of that distribution, not a separate kind of swing, so their rate follows from strike scatter. | `own-judgment` | guess | `sim/delivery.py` |
| A-078 | Across a set, delivered loft changes 0.75 deg per degree of static loft, and club speed 4% per inch. | `trackman-tour-averages` | guess | `configs/prior/population.yaml` |
| A-079 | Iron strikes scatter 0.95 times as much as driver strikes, which reproduces the pooled 6-iron spread by handicap to within 20%. | `usga-randa-r22-01` | plausible | `configs/prior/population.yaml` |
| A-080 | Handicap is a weighted sum of log club speed, contact scatter, control scatter and the rest of the game. The weights are solved for, so that group averages by handicap match; they are not measured effects. | `own-judgment` | guess | `sim/skill.py` |
| A-081 | Among golfers of equal handicap: speed correlates 0.15 with contact scatter and 0.3 with face and path scatter, the two scatters correlate 0.3, and each scatter varies by about 20%. No source we have measures any of these. The speed links also stand in for any direct cost of swinging hard. | `own-judgment` | guess | `configs/prior/skills.yaml` |
| A-082 | Scatter and the differences between golfers' techniques grow with handicap at rates fitted to pooled spreads of men in four handicap categories. | `usga-randa-r22-01` | plausible | `configs/prior/population.yaml` |
| A-083 | The face follows the path: about 0.76 deg per deg between golfers, correlation about 0.3 from shot to shot. Fitted to men's face, path, start direction and spin axis spreads. | `usga-randa-r22-01` | plausible | `configs/prior/population.yaml` |
| A-084 | An iron strike more than 8 mm above the sweet spot met the turf first. The head then loses speed that a monitor does not see, 15% per mm, fitted to men's spread of 6-iron carry and ball speed. The 8 mm is set by hand. Drives are never fat. | `usga-randa-r22-01`, `own-judgment` | guess | `configs/prior/population.yaml`, `sim/delivery.py` |
| A-085 | A strike more than 24 mm (irons) or 27 mm (driver) below the sweet spot, or past the top of the face, meets the edge. The ball leaves along the line from the edge to its centre, with the same restitution as the face. The iron value is set by hand so launch angle spreads as in R22-01. | `usga-randa-r22-01`, `own-judgment` | guess | `configs/prior/clubs.yaml`, `sim/impact.py` |
| A-086 | How easily a club digs does not depend on its sole or bounce, so no iron is better than another at saving fat shots. | `own-judgment` | guess | `sim/delivery.py` |
| A-087 | A shot's value is strokes gained against the PGA TOUR's expected strokes to hole out by distance and lie (2003-2010 ShotLink), for golfers of every level. Only differences between clubs for the same golfer are used, but a tour baseline still weighs proximity and lie as a tour player would; an amateur baseline would weigh them differently. | `broadie-2012-interfaces` | plausible | `configs/utility/expected_strokes.yaml`, `utility/expected_strokes.py` |
| A-088 | On the green, expected putts follow Broadie's putting model: direction error sd 1.46 deg, distance error 5.7% of the intended roll, aiming 0.5 yd past the hole. Three-putts are a logistic in distance through the paper's two statements (10% at 40 ft; one- and three-putts equal at 33 ft). | `broadie-2012-interfaces` | plausible | `configs/utility/expected_strokes.yaml`, `utility/expected_strokes.py` |
| A-089 | Drives are scored on a straight, flat hole 1.45, 1.65 or 2.05 times the golfer's average drive with club A, with a 32-yard fairway, 15 yards of rough each side and a recovery shot beyond. The ball is scored where it stops. No hazards, doglegs or trees. | `own-judgment` | guess | `configs/utility/template_holes.yaml`, `utility/holes.py` |
| A-090 | Iron approaches start from the fairway, at the golfer's average distance with club A, to a pin at their average distance with the club being scored, on a round green 28 yards across with 15 yards of rough around it. A longer iron earns nothing for its length unless distance credit is switched on. | `own-judgment` | guess | `configs/utility/template_holes.yaml`, `utility/holes.py` |
| A-091 | Golfers aim so that their average finish with the club being scored lands on the line, as they would once used to the club. | `own-judgment` | guess | `configs/utility/template_holes.yaml`, `utility/holes.py` |
| A-092 | In a fitting, each of a club's loft, lie, length, head mass, shaft mass and flex differs from the reference with probability 0.3 for the golfer's own club and 0.4 for a candidate against it, by normal amounts (loft 1 deg for drivers and 1.5 for irons; shaft mass 10 g and 20 g; flex one step). | `own-judgment` | guess | `configs/tasks/candidates.yaml`, `tasks/generator.py` |
