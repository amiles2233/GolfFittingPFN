# Simulator v2: design

Written 2026-12-28, after the research (`simulator_evidence.md`) and the ranking (`simulator_ranking.md`), for the brief in
`simulator_research.md`. Pass marks: `configs/experiments/v2_marks.yaml`, committed before the simulator was touched.

## What the ranking says to build first

Each assumption was moved across its evidence-based range with everything else fixed (800 simulated golfers a club; table in
`simulator_ranking.md`). True carry gap moved, root mean square over golfers and candidates:

| Rank | Assumption | Gap moves | Best club changes |
|---|---|---|---|
| 1 | Driver restitution by era (0.78 to 0.83) | 6.8 yd | 36% of golfers |
| 1 | Stock length by era times the response to length (by hand: 2 in at 1.4 to 2.5% of speed an inch) | 7 to 13 yd | not run |
| 2 | Driver inertia by era, bulge matched | 5.9 yd | 78% |
| 3 | How fast restitution falls away from the face centre, by head | 4.6 yd | 30% |
| 4 | Iron face restitution by head (0.77 to 0.83) | 4.5 yd | 28% |
| 5 | Block offsets: what a session shows, not the truth | 3.8 yd driver, 2.5 yd irons | 20%, 17% |
| 6 | Unexplained loft and depth of the centre of gravity, by head | 2.7 to 3.0 yd | 14 to 59% |
| 7 | Iron sweet spot, up and along the face | 1.9 to 2.1 yd | 15 to 17% |
| 8 | Unexplained speed; warm-up | 1.3 to 1.9 yd | 6 to 12% |
| - | Mean response to head and shaft mass at fitting-size changes; strike scatter; iron inertia by head | about 1 yd or less | under 10%, except strike scatter (22%) |
| - | How much restitution falls with speed; the falloff's size for every head alike | 0.1 to 0.7 yd | 11 to 17% |

So differences between heads of different years come first, then what a session cannot tell from a club difference. The mean response
to weight matters little at fitting sizes and a lot across generations. Things that move every club of a golfer together (the speed
slope of restitution, ball, air) hardly move gaps: they are fixed where a source says how, and otherwise left.

## Changes, in build order

Every size lives in `configs/` with a source id and a confidence; `assumptions.md` has a row for each (A-123 to A-136).

**1. Impact** (section 4, and the lever-arm error). `sim/impact.py`.
- The contact point's lever arm is taken in the head's own frame, so bulge and roll shorten it. No new constant.
- Restitution = the fitted value for the reference head at a reference speed, moved by the difference between two of R19's printed
  lines: this head's nominal value at this shot's normal approach speed, against the reference's. A club carries `cor`, its nominal
  value. The share of the plates' slope that whole clubs show is fitted (prior 1 +/- 0.5).
- Ball softness per golfer (0 a tour ball, 1 R19's low-compression ball), fading to 0 at tour level; the amateur mean is fitted.
- *Dropped while building:* a loss of restitution away from the face centre, ranked third below. Fitted, it doubled the off-centre
  losses of R19's finite-element heads (Table 6), so restitution stays the same across a face (A-124).
- Tour players' irons have the reference plate's face (0.77); the catalogue's irons, which amateurs hit, a thin one (0.80, a guess).

**2. Heads by release year** (sections 2 and 3). New `sim/heads.py`, `configs/prior/heads.yaml`.
- A club carries `year`. A head of a given year draws, around that year's mean and with that year's spread between models:
  nominal restitution, inertia about the vertical axis (the other two axes in proportion), depth of the centre of gravity, face height,
  head mass, stock length and stock shaft mass for drivers; for irons, loft (by year), nominal restitution (hotter with stronger
  loft), inertia, sweet spot along the face, and how much the sole saves a fat shot.
- A driver's bulge and roll follow its depth over its inertia, as the reference head's do, times a designer's scatter.
- Sourced to 2006 for drivers (R19, R48); guesses with wide spreads after, and for depth, length and shaft mass.
- The golfer's own club has an age (exponential, mean 6 years, a guess). Another head is recent 70% of the time and from any year
  since 1990 otherwise, so old against new, in either direction, is common in training.
- The same head adjusted shares everything but the adjustment, as before.

**3. Response to a club change** (section 1). `sim/delivery.py`, `configs/prior/adaptation.yaml`.
- Club speed goes as length^a times (inertia about the butt)^-n, each golfer's own a and n; inertia from head, shaft and grip mass and
  length. n is 0.25 +/- 0.06 (four studies). a is 0.85 +/- 0.25 within 2 in of the reference length (a guess set to the +0.6 to
  +1.1% an inch that length tests report); beyond 2 in either way a second exponent, 0.4 +/- 0.6, takes over (7 golfers, longer
  only; shorter is assumed alike). This replaces three independent slopes in mph.
- Head mass moves face, loft and attack by measured amounts (+0.06, +0.03, -0.03 deg/g). Shaft mass no longer moves attack or loft
  on average. Strike shift per inch narrowed to 1.5 mm.
- What no spec explains about another head (A-114): speed widened to 1% for drivers, citing R19 on club drag; the rest unchanged.

**4. Within a session** (section 6). New `sim/session.py`, `configs/prior/session.yaml`.
- Each block of shots with a club gets an offset: about 1% of club speed (the sd itself varies by golfer), and a quarter of the
  golfer's shot-to-shot sd in every other channel (a guess).
- Warm-up: a deficit at the first shot (median 1.5% cold, 0.3% warm; 70% arrive warm), decaying over about 8 shots; a slow drift of
  -0.3 +/- 0.7% per 30 shots. Guesses, anchored on one warm-up study.
- Clubs are hit in blocks; club A first 70% of the time, otherwise in random order.
- **What is predicted:** fresh shots at the golfer's settled level for the day, with no block offset, deficit or drift. So a
  session's own average is no longer an unbiased reading of the truth, by design.

**5. What the network is told** (layout 3). `tasks/encoding.py`.
- Each club: release year, its change from club A's, and whether each is known (30% unknown for club A).
- Each shot: its place in the session, and whether that is known (75% of sessions).
- Networks from Phase 8 run on the new sessions through `models/pfn/layout2.py`, which drops what they were not told.

**6. Launch monitors** (section 8). `sim/readings.py`.
- The club-speed reading has an offset per head of a session, 0.3 to 1.5% (a guess), on top of the session's. The same head adjusted
  shares its offset.

**7. Coverage** (section 10). `tasks/generator.py`, new `coverage.py`.
- A tenth of spec changes are three times as large. 15% of training golfers are strong players (handicap -5 to 5), which also moves
  the outcome bins. In 15% of sessions one club's shots lack a group of readings the others have.
- `coverage.check` compares a session with the ranges of a sample of training sessions and returns warnings; `recommend.py` prints
  them. It also warns of more than one kind of club, clubs hit on different days when a session says so, and unknown order.

## Tiers

- `tier_f`: all of the above. `tier_f_phase8`: sessions as Phase 8 had them (one generation of heads, no drift, order unknown),
  on the new physics, to compare networks. `tier_f_heldout` keeps its unseen mixes of readings. `tier_s` keeps a Gaussian golfer, one
  head, one tour ball and no drift, because its exact posterior assumes them; it gets the new physics and the new speed rule.

## Out of scope, each written down once

Head rotating before impact and the shaft as its own body (A-020); sliding on wet faces (A-021); ball aerodynamics, temperature,
altitude and wind (A-003); day-to-day change (A-077); heavier-than-normal tails; fairway woods, hybrids, wedges and 3-irons; sessions
with more than one kind of club; an amateur scoring baseline (the owner's decision, `simulator_evidence.md` section 9).

## Order after building

Refit the calibrated constants in `CLAUDE.md`'s order until they settle; refit the flight emulator; all tests. Rehearse on 4,000 steps.
Train Tier F (100,000 steps), then the no-context baseline and Tier S. Calibrate advice and carry gaps for the new network under new
names. Gate against the marks. Videos last, once. The Phase 8 network stays the default unless every mark passes.
