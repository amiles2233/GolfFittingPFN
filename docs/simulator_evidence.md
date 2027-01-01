# Simulator evidence: what the research found, shortcoming by shortcoming

Written 2026-12-28 for `docs/simulator_research.md`. Five research agents searched in parallel; their full tables, with every
locator, the searches that found nothing and the sites that refused, are in git-ignored `data/public/research/track_A` to `track_E`.
This file keeps what decides a change. Sections 9 and 10 are our own.

**How far to trust a row.** *Opened by us*: we read the PDF or page image ourselves. *Agent*: an agent read the downloaded file; we
spot-checked the headline numbers. *Fetched*: read only through a fetching tool that summarises pages, so wording and locators are as it
reported. *Lead*: seen in a search summary only, and never used for a number. Every source used by a config is in `sources.md`.

**States.** Fixed, widened, guarded, or out of scope (`simulator_research.md`). The last table lists every shortcoming with its state.

## What the brief missed

1. **A geometry error in our impact model.** On a curved face the twisting lever arm was measured in the tilted frame at the contact
   point, so bulge never brought the line of force back toward the centre of gravity. Against R19's robot (Table 5: 22 mm off centre
   at 240 ft/s) we lost 23.5 ft/s at an inertia of 1680 where the robot lost 15 (toe) and 20 (heel); with the geometry right, 20.
2. **Part of the 0.874 is printed in R19.** Its Figure 2 gives the lines. A head labelled 0.83 with a tour ball is
   0.951 - 0.00097 x mph: 0.841 at 113 mph. A "0.76" plate is 0.930 - 0.00141 x mph: 0.80 to 0.82 at iron speeds, which is our fitted
   iron value. The brief had the difference between the lines but not their levels.
3. **Our bulge did not follow inertia.** With 12 in of bulge on every head, lowering inertia to 1990s values cost 10 yd on average,
   three times R19's Table 7. A head model needs bulge matched to inertia and depth, as designers match it.
4. **Shot order is not an input.** Simulating warm-up is useless unless the network is told which shots came first.
5. **Under drift, "the golfer's carry with club B" needs a definition.** We take the golfer's settled level for the day.
6. **The golfer's own club is old too.** "My eight-year-old driver against a new one" is the ordinary fitting, not a video stunt, so
   release year belongs in every session.
7. **The video gaps are an upper bound.** Videos are picked and titled for big gaps and six of ten dropped shots. The target is
   honest ranges, not a 13.5 yd mean.
8. **Long drives are a resolution problem as much as a coverage one.** Outcome bins sit at quantiles of training shots, so the top few
   percent of carries share a few wide bins.
9. **Amateurs' irons are not tour players' irons.** One iron head for everyone made "restitution falls with speed" and "amateurs have
   hotter faces" indistinguishable in the R22-01 rows.
10. **Sweet spots move along the face, not only up it.** Blades' are 8 to 10 mm nearer the heel than the most forgiving heads'.

## 1. What a club change does to the swing (A-040 to A-052, A-114)

| Finding | Value | Who, how | Source, locator | Read |
|---|---|---|---|---|
| Head mass against club speed | 174, 190, 200 g: 48.2, 47.4, 47.0 m/s, so -0.10 mph/g; 16 of 18 golfers | 18 golfers, handicap 1.7, TrackMan IIIe, 12 drives a club | `mackenzie-2015-head-mass` Table 1, p. 140 | opened by us |
| The same as inertia about the butt | 2539, 2741, 2867 kg cm^2: speed goes as inertia to the power -0.21 | as above | same, Table 1 | opened by us |
| Inertia at equal mass and length | +13.5% inertia: 47.0 (3.6) to 45.5 (3.2) m/s, power -0.26 | 7 golfers, handicap 2.6, stereo video | `turner-2020-moi-delivery` Tables 1, 2 | opened by us |
| The same over three sessions | powers -0.26, -0.21, -0.29 | 11 golfers, handicap 6.3, TrackMan 4, 20 shots a club | `turner-2020-moi-reliability` Fig. 4 (chart) | agent |
| Rods, not clubs | power -0.27 +/- 0.01; mass at equal inertia hardly matters | 4 people, 6 rods | `cross-bower-2006` abstract | opened by us |
| Total mass at equal inertia | +95 g at the butt: 47.0 against 46.9 m/s, p = 0.76 | 7 golfers | `turner-2021-thesis` Table 5.1 | agent |
| Grip mass | 275, 325, 375 g: 44.6, 44.5, 44.4 m/s | 40 golfers, handicap 7.5 | `mackenzie-2020-grip-mass` | fetched |
| Shaft mass, 7-iron | -0.026 and -0.036 mph/g | 20 men | `yang-2024-shaft-weight` Table 3 | fetched, already registered |
| Length against carry, each golfer | 46 to 48 in: +1.1 +/- 0.5 % per inch, all seven up. 48 to 50 in: -0.3 +/- 2.3 % per inch, from -6.6 to +7.4 m per inch | 7 elite golfers; our slopes from their table | `kenny-2009-response` Table 1 | opened by us |
| Head mass against delivery | per gram: face +0.06 deg open, loft +0.03 deg, attack -0.03 deg | 18 golfers | `mackenzie-2015-head-mass` pp. 140-141 | agent |
| Mass in shaft or grip against delivery | nothing moves (all p >= 0.29) | 7 and 40 golfers | `turner-2020-moi-delivery` Table 2; `mackenzie-2020-grip-mass` | opened by us; fetched |
| Does a golfer's response repeat? | Limits of agreement on a club-to-club speed difference between sessions: +/-1.59 to +/-3.37 m/s, larger than the 1.5 m/s effect. 6 of 15 repeated their fastest club | 11 golfers; 15 retested | `turner-2020-moi-reliability` Table 3; `mackenzie-2020-grip-mass` | agent; fetched |
| Settling into a club | "a more immediate response"; one trial discarded | 11 golfers | `turner-2020-moi-reliability` Discussion | agent |

**Against our assumptions.**
- A-042 was wrong in size and mechanism: head mass costs -0.10 mph/g, not -0.02 +/- 0.06. Its source's 22 g sat on the shaft near the
  grip (as MacKenzie 2015 describes it), where inertia barely changes.
- A-040's independent slopes are contradicted: length, head mass and shaft mass act through one quantity, the club's inertia about
  the grip end. Total mass by itself does nothing measurable.
- A-047's zero-mean face shift with head mass is contradicted (+0.06 deg/g open).
- A-045 (heavier shaft lowers attack and loft, Joyce 2012) is not reproduced by three later studies. Conflict; centred on zero now.
- Past about 2 in longer than the golfer's own club the mean gain vanishes and golfers scatter five times as widely. Nothing at all
  measures clubs *shorter* than the golfer's own, which is the old-driver case.
- Most of what looks like "this golfer responds differently" in one session does not repeat on another day.

**What it predicts, with nothing fitted.** Speed as length^a x inertia^-n, n = 0.25, a between 0.6 and 1.0: a modern driver over a
43.5 in steel-shafted one is +2.8 to +4.9% of club speed, and over a 44 in graphite one +1.5 to +3.1%, sd between golfers about 1.3
points. Old and new clubs have nearly equal inertia (a lighter shaft pays for the extra length), so almost all of it is the length
exponent, the worst-measured number here. For irons the same route gives about +0.5%, so it does not explain the videos' iron speeds.

**Not found:** anything for golfers above about a 7 handicap except one iron study, for women, for iron length or head weight, or for
two heads of matched specs. Kenny 2008, Wallace 2007 in full, Lacy 2012 and E28 all refused or were closed.

**State: fixed** (one rule in inertia and length, sizes from four studies), **widened** (the length exponent; big length changes;
shorter clubs), and a new term for what does not repeat (section 6).

## 2. How one head differs from another (A-022, A-025, A-114)

| Finding | Value | Source, locator | Read |
|---|---|---|---|
| Restitution by era | wood about 0.78, first steel 0.79, early titanium 0.80 or more, modern at the limit, 0.83 | `randa-r19-driver-distance` p. 5 | opened by us |
| Inertia of named heads | 1976: 1577; 1979: 1716; 1985: 2050; 1991: 2235; 1995: 2790; 1997: 3258; modern up to 5900 g cm^2 | same, Table 3 | opened by us |
| Characteristic time by year | 1992-97: 138-178 us; 1998: 149-179; 2000: 167-276; 2003-05: 221-270; flat at the limit after 2006. 239 us is 0.822 | `randa-r48-driver-heads` Figs 2, 12 | chart readings |
| Inertia and volume by year | 1992-97: 2330-2760, 185-230 cc; 2000: 2580-3640, 240-370; 2003-05: 3240-4230, 370-445 | same, Figs 3, 4, 13, 14 | chart readings |
| Head mass | "has not changed over time", near 200 g | same, section 2.4 | agent |
| Modern 450-460 cc heads | 4300 to 4700 g cm^2 | `golfworks-moi` | already registered |
| Depth of the centre of gravity | "about 25-50 mm" behind the face; nothing by year (R48 measures from the hosel pin) | `trackman-club-data` | fetched |
| Stock length | "no more than 43.5 in" before graphite; 45 to 45.5 in now; no years attached | a magazine piece | fetched, not registered |
| Club drag | flat-crown heads cost "close to three miles per hour"; removing all drag adds 2 mph at 120 | `randa-r19-driver-distance` p. 14 | opened by us |

**Conflicts and gaps.** R48 warns that heads of one year differ a lot, so a year gives a distribution, not a head. Inertia and depth by
model after 2005 were **not found** in anything that would open (MyGolfSpy, Golf Digest and GolfWRX returned 403). Head type within a
year (low spin, max forgiveness) has no opened numbers.

**Follow-up round** (`track_B2_followup.md`; archived maker pages, read by an agent, release years from its general knowledge).
Stock length since 2000 is 45.0 to 45.75 in over 20 models of two makers, and differs between makers more than over years; stock
shafts are 57 to 63 g. That agrees with the guesses already in the table. Nothing was found before 2000. **Head mass conflicts:** one
maker prints 175-179 g about 2002, 190-193 g in 2004-06 and 203-206 g in 2017-25, against R48's "has not changed"; the spread was
widened from 5 to 8 g and the mean left at 200.

**State: fixed** to 2006 (restitution, inertia and size by year from two governing-body reports), **widened** after it and for depth,
stock length and shaft weight (guesses with wide spreads). The network is told the release year when known.

## 3. Irons (A-027, A-028, A-086, A-116)

| Finding | Value | Source, locator | Read |
|---|---|---|---|
| Measured head inertia | 2443 +/- 271 g cm^2 over 526 heads (1721 to 3491), if the tables' unlabelled unit is oz in^2. Blades 2271, super game improvement 2594. No trend with year | `golfworks-mpf`, six brands | agent |
| The patent's 6-iron | 222, no unit printed; 2220 g cm^2 read as kg mm^2. The two unlabelled tables agree | US 7,559,850 Table 5 | fetched; stays `TODO-verify` |
| 6-iron loft by year | 2000-05: 30.4 +/- 1.2; 2006-10: 29.5 +/- 2.1; 2011-15: 28.7 +/- 1.4; 2016-20: 27.8 +/- 2.4; 2021-26: 27.6 +/- 2.1. By type in 2021-26: blades 30.1, super game improvement 25.7 | `golfworks-mpf` | agent |
| Sweet spot along the face | 29 mm from the hosel on blades, 37 to 40 mm on the most forgiving heads | same, "C dimension" | agent |
| Height of the centre of gravity | 19.6 +/- 1.6 mm; blades 21.0, ultra game improvement 17.8 | same | agent |
| Iron restitution | thick faces "about 0.77 to 0.79" (a clubmaker's comment); "close to .830" claimed for one thin-faced set (maker's paper) | not registered | fetched |
| Robot, blade against cavity back | 0.75 in toward the toe: 17 and 10 yd of carry lost; toward the heel: 0 and 7 | a magazine robot test, one head each | fetched |

**The 3.2 is not head inertia.** The patent's values are right. By the agent's arithmetic the robot losses fit true inertia times 1 to
1.5. What else it hid: (a) one iron head for everyone, when amateurs' faces are hotter than tour blades; (b) strike locations in R22-01
that are noisier than true ones, or measured from another point, since loss goes as offset squared; (c) the shaft stiffening the head
near the hosel, shown for a driver in simulation only. With (a) modelled and restitution depending on speed, the fitted factor fell
from 3.22 to 2.77. The rest stays an effective number.

**Not found:** sole and bounce on fat shots; iron restitution measured by anyone independent; iron lengths by year.

**State: fixed** in part (iron faces by type, lofts by year, sweet spot along the face, inertia by head), **widened** (a head's
restitution; how much a sole saves a fat shot), and the factor itself **guarded**: reported as effective, with a test that it never
rises above its old value.

## 4. Impact (A-020 to A-024, A-050)

| Finding | Value | Source, locator | Read |
|---|---|---|---|
| Restitution against speed, tour ball | "0.83": 0.95089 - 0.00097 v; "0.81": 0.92387 - 0.00091 v; "0.76": 0.93027 - 0.00141 v (v in mph, 55 to 110) | `randa-r19-driver-distance` Fig. 2, printed on the chart | opened by us |
| The same, low-compression ball | 0.96556 - 0.00124 v; 0.96683 - 0.00154 v; 0.97530 - 0.00194 v | same, Fig. 3 (axis says ft/s over the same 40 to 120: read as mph) | opened by us |
| Off-centre loss, robot | 22 mm toe and heel, ft/s on 240: inertia 1680: 15, 20; 1850: 16, 17; 2180: 14, 15; 2410: 13, 15; 2780: 9, 16 (flagged) | same, Table 5 | opened by us |
| Mean loss for a tour pattern | 5.3 yd at 2500, 3.2 yd at 4500 | same, Table 7 | opened by us |
| Distance against restitution | low to high, typical ball: +11 yd at 100 mph, +13 at 120 | same, Table 1 | opened by us |
| The shaft at impact | a whole club gives about 3 to 4 km/h more ball speed at the face centre than a free head (+1.2 to 1.6%), and less gear effect | `mcnally-2018-shaft-impact` Fig. 5a | text opened by us; chart read by agent |
| The 1968 hinged club | 215 yd against 220 | quoted in the same paper | opened by us |
| Where TrackMan takes club speed | the head's geometric centre, within 6 mm of the centre of gravity | `trackman-club-data` | fetched |
| Friction | 0.35 to 0.4 dry; by the rigid-sphere rule no sliding below about 60 deg of spin loft | a PING paper; the rule is from memory | fetched |

**The 0.874, decomposed.** 0.830 by label; +0.014 for the tour ball at 110 mph (measured); +1.2 to 1.6% of ball speed for the shaft's
reaction (one simulation and one old experiment): 0.866 to 0.874 with nothing fitted. A lead we could not open says the shaft is worth
under 3 g of head mass, which would be a fifth of that. Conflict, unresolved.

**Evidence against applying the plates' slope in full.** With R19's slopes as printed, our drives came out too fast for slow swingers:
women's rows held out of the fit were +1.3 to +2.6 mph, and one left the test's 2 mph band. Three things were tried, in order.
(1) A loss of restitution away from the face centre, fitted at 0.035 by 20 mm: it helped a little, and then failed against R19's own
Table 6, giving twice the off-centre loss of its finite-element heads; a patent table found in the follow-up round (16 example
heads) likewise shows a modern face losing about what a rigid head's twist predicts. Dropped. (2) Softer balls for amateurs, from
R19's Figure 3: helps a little, kept. (3) Letting the fit choose what share of the plates' slope whole clubs show: 1.25 with one iron
head for everyone, 0.59 with amateurs' iron faces free, and 0.65 with them set to a stated guess of 0.80 (0.82 while the falloff was
still in). We kept 0.65. So TrackMan's averages by skill want less speed dependence than the lab plates give, and the answer depends
on what amateurs' irons are assumed to be. Reported, not resolved.

**State: fixed** (curved-face geometry; restitution by head and speed; ball softness), **widened** (the share of the plates' slope,
fitted with a wide prior), **guarded** (dry, clean faces only; no sliding), and **out of scope** (head rotating before impact; the
shaft as its own body).

## 5. Golfers (A-070s, A-080, A-081)

| Finding | Value | Source | Read |
|---|---|---|---|
| Shot-to-shot club speed, driver | SEM 1.64 to 1.67 mph on about 101, so about 1.6% | `bishop-2023-trackman4` abstract, Table 2 | opened by us |
| The same at a 31 handicap | 3.2%, on "good" swings only | Villarrasa-Sapina 2022 | agent, not registered |
| Attack angle, driver | 0.93 to 1.02 deg within a session | `bishop-2023-trackman4` | agent |
| Tee shots on the course, direction sd | professionals 4.0 deg; amateurs scoring 70-83, 84-97, 98-120: 5.4, 6.4, 8.1 | `broadie-2008-golfmetrics` Table 1 | opened by us |
| Outliers | 6.2% of scratch golfers' drives dropped, against under 3% for a normal | Bliss 2021 manuscript | agent, not registered |

**Follow-up round** (`track_C2_followup.md`, read by an agent). Strike scatter at a 10 handicap is supported by two more sources: a 1993
patent with impact tape from 28 golfers (9.3 mm across the face and 6.8 mm up it) and 40 golfers on motion capture (9.6 to 11.1 mm
across). Ours is 11 and 7. Above a 10 handicap ours may grow too fast (18.7 and 11.9 mm at 30 against about 13.4 and 9.8), though both
sources miss strikes off the face. The same patent has drivers' strikes tilted from low heel to high toe (correlation about 0.65);
ours draws the two directions independently.

**Not found:** Betzler 2012 (paywalled), amateur women, attack angle by skill, the link between speed and accuracy at equal handicap
(A-081).

**State: widened** already (three speed sources, A-108); strike scatter at a 10 handicap now has support and stays. Its growth with
handicap, the tilt of the strike pattern and tails heavier than normal are **out of scope** for this round: none was ranked, and the
growth is tied to R22-01's pooled spreads by calibration.

## 6. Changes during and between sessions (A-077, A-101)

| Finding | Value | Source | Read |
|---|---|---|---|
| Cold against warm | no warm-up 92.9 mph; club-only warm-up +0.5%; dynamic plus club +1.1% | `coughlan-2018-warmup` Tables 2, 3 | agent |
| Day to day | club speed 101.19 then 101.26 mph; between-session SEM 1.66 mph; smash, loft and spin shift significantly | `bishop-2023-trackman4` Table 3 | agent |
| One block against another | a club-to-club speed difference moves by +/-1.59 to +/-3.37 m/s between sessions: about 1% of speed per block, more than shot noise explains | `turner-2020-moi-reliability` Table 3 | agent |
| Our own open data | 15 sham golfers, 33 tuning golfers only: the second block of 5 shots a club was 1.5% *slower* (se 0.3), sd between golfers 1.1% | `xiang-2026-tdcs-data` | agent |

**The answer to the brief's question.** Warm-up is worth 0 to 1 point of the videos' +3.2%, not all of it. No shot-by-shot warm-up
curve exists in anything that opened. What the evidence does support is a random offset of about 1% of club speed for each block of
shots with a club, which the simulator lacked entirely and which a session cannot tell from a real club difference.

**State: fixed** (block offsets, sized by one study of skilled men), **widened** (warm-up deficit, its time constant, drift, whether
the golfer was warm: guesses), day-to-day change **out of scope** (clubs hit on different days cannot be compared; the tool warns).

## 7. Flight, ball and air (A-003, A-005, A-010 to A-017)

- **What monitors assume.** TrackMan's normalised carry is 77 F, sea level, no wind, premium ball (a 2014 blog post, fetched). Our
  flight is at 15 C. A published rule gives a driver about +2 yd per 10 F, so 15 to 25 C would be about 3.5 of the 6 to 9 yd by which
  computed carries exceed ours.
- **Conflict inside our own flight model.** Run at 25 C it gains only 0.8 yd on a tour drive, because the fitted Reynolds slope
  (A-012) cancels most of the thinner air. One of the two is wrong. **Open.**
- **Balls.** Thirteen retail balls with one launch spread 18 m in computed carry (`lyu-2018-still-air`); 40 balls on a robot spread
  600 rpm of driver spin (fetched). A balata ball costs 4 to 6 mph and adds 580 to 960 rpm (fetched); old-club tests use modern balls.
- **Not obtained:** the Springer aerodynamics paper, R20, USGA TPX3006 (all refused).

**State:** ball softness **fixed** as far as restitution goes (section 4); ball aerodynamics, temperature and altitude **out of
scope**, since they move every club of a session together and a factor on computed carry already absorbs them (A-112). Wind:
**guarded** by a warning on outdoor tracked carry.

## 8. Launch monitors (A-060 to A-063, A-110 to A-113)

| Finding | Value | Source | Read |
|---|---|---|---|
| Where club speed is taken | radar: the head's geometric centre. Cameras: a sticker placed by hand high on the face, or a face point | maker documents | fetched |
| Bias against motion capture, by club | TrackMan IIIe: driver -0.4, 7-iron -1.6, wedge -1.3 mph. GC2 with HMT: +3.9, +2.7, +1.7 | `leach-2017-launch-monitors` Table 5 | agent, already registered |
| Speed across a driver head | up to 5.7 m/s from toe to heel, so about 1.1 mph per 10 mm | Ellis 2010, the largest of 6 golfers | agent, not registered |

**Is the +3% an artefact of the monitor?** No source tests one swing across head sizes. A 3% radar artefact would need the measured
point to move 25 to 30 mm and would *lower* smash factor by 3%, and the videos' smash rose. The agent's own estimate is +0.5 to +1.5%
for a 460 cc head over a 190 to 280 cc one, most of it real (the centre sits further from the shaft). A guess.

**State: widened.** Club-speed readings get an offset per club of a session (guess), on top of the session's. Other club readings by
club type are **out of scope** while a session holds one kind of club.

## 9. What counts as better (A-086 to A-092): the owner's decision

`broadie-2008-golfmetrics` (opened by us) scores amateurs against a scratch golfer's "fractional par", and gives approach accuracy by
scoring group (median distance left from 100 to 150 yd: 5.4% for tour players, 8.7, 12.0 and 17.3% for three amateur groups), but
prints no table of expected strokes for any amateur group. The apps that do benchmark by handicap do not publish theirs. So no amateur
baseline could be sourced. **Nothing changed.** Options, for the owner:

| Option | What it does | Cost |
|---|---|---|
| A. Keep the tour baseline, no distance credit for irons (as now) | Irons are judged on accuracy to their own average distance | Favors any iron that is tighter, however short: both old blades |
| B. Switch on the existing distance credit for irons | A longer iron starts its approach closer | It rewards stronger lofts as if they were skill; gapping is ignored |
| C. Score a set, not a club | Carry gaps between neighbours and the longest club both count | Needs sessions with several kinds of club, which the network cannot read yet |
| D. Report, do not score | Give carry, spread and descent beside the odds and let the fitter weigh them | The tool stops short of advice for irons |
| E. An amateur baseline by handicap | Proximity and lie weighed as that golfer's game weighs them | No public table found; needs Broadie's book or an app maker's data |

The cautious choice, taken for this run, is A unchanged. **State: out of scope**, with these options.

**Update, 2026-12-30: mostly answerable from data, and A is wrong.** A yard is worth what the golfer's score rises by when they start a yard
farther away. Exploratory runs (1,500 simulated golfers, v3's simulator, 7-iron; the scripts were not kept):

| Strokes per 10 yd farther, approaches of about 125 to 175 yd | |
|---|---|
| Real scores: Broadie's tour table plus the fall in shot value in `broadie-ko-2009-distance-direction`, Table 2 | 0.046 (se 0.004) for golfers scoring 80, 0.056 (se 0.010) for 100; 0.01 more on a scratch baseline |
| Shot Scope's average distance left by handicap (Golf Monthly, read by a subagent, not registered), scored with the tour table | 0.055 (scratch) to 0.11 (25 handicap) |
| The simulator's own golfers, a line through six irons | about 0.10: too steep |

- **Consistency counts for more.** Per 100 shots, 10% smaller misses are worth 7 to 10 strokes. 10 yd more, with misses growing in proportion,
  is worth about -1 to +3 at 0.04 to 0.08 per 10 yd.
- **Rule A penalises length.** It charges the bigger misses of a longer club and credits nothing: about -5 for the same 10 yd. At 0.06,
  17% of its better-or-worse verdicts are wrong.
- **B does not reward strong lofts,** as the table above says: 3 deg stronger still scores 3 to 5 worse per 100.
- **Not linear, but no cut-off found.** A yard is worth more on long approaches (tour table: 0.025 per 10 yd at 110 yd, 0.065 at 210).
- **Gain captured by each rule's pick,** of the best possible, if the truth is 0.04 / 0.06 / 0.08: A 96 / 88 / 75%; B 100 / 97 / 90%; a flat 0.06
  98 / 100 / 98%.

**Built, 2026-12-30** (A-141): `iron_credit: true` in an experiment adds 0.06 strokes per 10 yd of average total over club A's. Off for every
existing network, whose saved test sets still reproduce exactly. On 750 simulated iron sessions as in training (heads of any year, carry gaps
of sd 10.6 yd) it flips 13% of better-or-worse verdicts and changes the best of four clubs for 25% of golfers. The best club then carries
1.5 yd farther than club A on average, against 0.4 yd shorter without it. (An earlier message said the old rule's picks carry 4.5 yd shorter;
that was against a fixed reference club, and is not so in sessions like these.) **State: fixed at the next training.**

Not settled: gapping within a set, and scores by distance for the same golfer with different clubs.

## 10. What the network has seen

| Case | State | How |
|---|---|---|
| Driver length changes past 1.5 in | **fixed** | heads of other years bring their own stock length; a tenth of spec changes are three times as large |
| Drives past about 265 yd | **fixed** in part | a share of training golfers are strong players, which also moves the outcome bins; still **guarded** by the existing warning |
| Carry with no ball speed | **guarded** | such shots are still left out, with a warning |
| Clubs whose rows show different readings | **fixed** | in training a club's shots can lack a group of readings the other clubs have |
| More than one kind of club in a session | **guarded** | the check below warns; the tool reads one kind at a time |
| Fairway woods, hybrids, wedges, 3-irons | **out of scope** | refused on entry, as before |
| Clubs hit on different days | **guarded** | warned; not modelled |
| Release year far from any trained on; order unknown | **guarded** | the check below |

`golfpfn.coverage` compares a session with what training covered and returns a warning for each thing outside it; `recommend.py` prints
them. Its ranges are measured from a sample of training sessions, not typed in.

## Test data (track E)

**No open data set has many golfers each hitting several clubs of known spec with every shot kept.** The studies that ran exactly that
experiment publish means, and at best each golfer's slope. Found instead:

- A magazine's series of club tests at a fitter's (Plugged In Golf, 2014 to 2018, TrackMan): about 14 tests, each of 4 to 10 golfers
  hitting 5 to 10 shots with each of several clubs that differ in one spec (driver length, shaft weight, flex, swing weight, loft,
  head size, four drivers from four decades), with each golfer's means in tables. The tables are images and copyrighted: saved for
  local reading in `data/public/pluggedingolf_myths/`, with one agent's transcription of four driver tests, not yet checked by a
  second reading. **The best test of the response to club changes found. Not looked at against the simulator, not used for any prior.**
- One personal repository with a 2003 driver against a 2018 one and three iron sets on one day, specs and order recorded, one golfer,
  no licence (`data/public/sghill_mevo_range/`, local inspection only). **Not looked at against the simulator.**
- Several one-golfer practice logs, some with timestamps for every shot, none with club specs.
- Robot tests in magazines: a few numbers in prose, tables as images. Golf Digest's robot series looks the richest and returned 403.
- R22-08 (tee height, downloaded): robot and player results as figures.

Worth asking, and the owner's call: the Loughborough authors (inertia studies, shot-level TrackMan data for 11 golfers over three
sessions), S. MacKenzie (head mass, 18 golfers; grip mass, 40), and the Ulster authors (driver length).

## Every shortcoming and its state

| # | Shortcoming | State | Where |
|---|---|---|---|
| 1 | Response to club changes: independent straight lines, guessed sizes | fixed; length exponent and big changes widened | A-127, A-128 |
| 2 | Every head the same | fixed to 2006, widened after; year told to the network | A-129, A-130 |
| 3 | Irons: one head, one face, the factor 3.2 | fixed in part; face and sole widened; the factor guarded as effective | A-028, A-126, A-131 |
| 4 | Impact: constant restitution, 0.874 | fixed (geometry, speed, ball); the share of the speed slope widened | A-022, A-123 to A-125 |
| 5 | Golfers: spreads within and between | widened before this round; strike scatter unchanged, on the owner's list | A-075, A-076 |
| 6 | No change during a session | fixed (block offsets), widened (warm-up, drift); day to day out of scope | A-132, A-133 |
| 7 | Flight, ball, air | out of scope for gaps; one conflict logged; wind guarded | A-003, A-014 |
| 8 | Monitors: one offset for every club | widened (club speed per club) | A-134 |
| 9 | What counts as better | out of scope; options for the owner | section 9 |
| 10 | What the network has seen | fixed, or guarded by the coverage check | A-135, A-136 |
| 11 | Curved-face lever arm (new) | fixed | A-020 |
| 12 | Bulge not matched to inertia (new) | fixed | A-129 |
| 13 | Amateurs' iron gaps about half the real ones (in section 3 of the brief) | **out of scope, unchanged.** It sits in the flight model at iron spin (A-011, A-014), where the one paper that might help refused access, and in golfers' deliveries through a set (A-078). Restitution rising as speed falls narrows the gaps a little further. Irons earn nothing for distance, so advice does not turn on it; predicted iron carries stay biased | A-011, A-014 |
| 14 | Strike pattern tilted from low heel to high toe; scatter growing too fast above a 10 handicap; heavier tails (new, from the follow-up round) | out of scope this round, logged | section 5 |
| 15 | Flight at 25 C gains a quarter of what a published rule says (new) | open, logged; not built | section 7 |

## For the owner to open by hand

Sites that refused automated access; none was worked around. Each track file lists the URLs and what we hope each holds.

- **Strike scatter by handicap:** Betzler, Monk, Wallace and Otto 2012 (doi 10.1080/02640414.2011.653981).
- **Driver length:** Kenny, Wallace and Otto 2008; Wallace, Otto and Nevill 2007; E28 (not on the R&A library page); Lacy 2012.
- **Heads after 2005:** MyGolfSpy's CG and MOI reports; Golf Digest's robot series and Hot List inertia ratings.
- **Impact:** USGA R22-04 (club flexibility) and R22-07 (impact position); the USGA spin-generation reports.
- **Monitors:** Bliss and Langdown 2025 and Brennan 2024 in full; TrackMan's pages on normalisation and range balls.
- **Flight:** the Springer ball-aerodynamics paper (doi 10.1007/s12283-020-0318-1); R20; USGA TPX3006.
- **Fetched pages to check before relying on them:** `mackenzie-2020-grip-mass`; the magazine robot tests; the PING friction paper.
