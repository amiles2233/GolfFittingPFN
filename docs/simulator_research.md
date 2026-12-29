# Making the simulator believable: shortcomings and research brief

Written 2026-12-28, as a handoff. Nothing in the simulator has been changed yet.

**The problem.** The network only knows golf as the simulator describes it. Of the 94 assumptions in `assumptions.md`, 59 are
`guess`, 32 `plausible` and 3 `well-established`. We keep starting an analysis, hitting a gap, and writing it down as a limitation.
The goal is to find those gaps first, settle each with evidence, and retrain once.

**What "settled" means.** No simulator has zero limitations, so every shortcoming below must end in one of four states:

1. *Fixed*: modelled, with an opened source for its size.
2. *Widened*: the size is unknown, so the prior is honestly wide and the network learns to be unsure.
3. *Guarded*: the tool detects the case and refuses or warns.
4. *Out of scope*: written down once, with the reason.

"Known limitation, no action" is not a state.

## What set this off

Ten tests of old clubs against new (`video_screening.md`, "Old clubs against new"): only 3 of 10 carry gaps fell inside our 80% range,
which should hold about 8. The ranges would need to be about 3 times as wide. The five comparisons between clubs of similar age did not show this
(4 of 5 inside).

The obvious fix is springier, more forgiving new heads. **That is not enough.** Eight of the ten videos show club speed. Newer minus older:

| Golfer | Club speed | Smash factor | Hit first |
|---|---|---|---|
| Rick Shiels, driver 1997 to 2015 | +2.2% | +4.0% | old |
| Thomas Campbell, driver 2003 to 2020 | +2.3% | +3.6% | old |
| Michael Geiger, driver 2010 to 2024 | -2.0% | +1.2% | old |
| Drew Mahowald, Cobra driver 2013 to 2025 | +4.8% | -0.9% | old |
| Drew Mahowald, Ping driver 2005 to 2025 | +3.9% | +0.3% | old |
| Ryan Rastall, 7-iron 1970s to 2019, same loft | +3.3% | +3.2% | **new** |
| Skylar Kistler, 6-iron, about 6 deg stronger | +6.9% | +7.3% | old |
| Mark Brooks, 7-iron 1999 to 2022 | +4.1% | -0.1% | old |
| Mean | +3.2% | +2.3% | |

- Seven of eight swung the newer club faster, by 2.5 to 5.3 mph. The simulator gives two heads with the same specs a club-speed difference of
  about 0.5% (A-114), and 0.7 mph per inch of length (A-041).
- Four explanations, not yet separated: shorter, heavier old clubs; drag; warming up, since most hit the old club first; and monitors
  reading club speed differently on different heads. Ryan Rastall's went the same way with the new club hit first, so warm-up is not all of it.
- Smash factor also moves with loft and strike, so it is not a clean reading of the head.
- *Caution:* these videos are the test. They may say where to look, but no size may be fitted to them. They are also few, picked for being
  interesting, and 5 to 21 shots a club.

## Two reports already in hand

Both are in git-ignored `data/public/reports/`, as PDF and text; `read_pdf.js` there extracts text and page images on macOS
(`osascript -l JavaScript read_pdf.js file.pdf outdir`). Registered in `sources.md`. Neither PDF is dated.

**`randa-r19-driver-distance`**, the most useful document found so far. It measures drivers that are in our videos or close to them:

| Year | Driver | Volume, cc | MOI, g cm^2 |
|---|---|---|---|
| 1976 | Spalding laminated wood | 175 | 1577 |
| 1979 | TaylorMade Original Steel | 119 | 1716 |
| 1985 | TaylorMade Tour Burner | 151 | 2050 |
| 1991 | Callaway Big Bertha | 190 | 2235 |
| 1995 | Callaway Great Big Bertha | 275 | 2790 |
| 1997 | Titleist 975D | 280 | 3258 |
| Modern | Various | up to 460 | up to 5900 |

(Tables 2 and 3, p. 5. Our driver is 4800 whatever its year.)

- Restitution (COR): wood about 0.78, first steel 0.79, early titanium 0.80 or more, modern heads up to 0.83 (p. 5).
- About 1.7 yd per 0.01 of COR, so 0.78 to 0.83 is about 8.5 yd (p. 3).
- COR falls as impact speed rises, and by more for stiffer faces. By its Figure 2 fits, a "0.83" head beats a "0.76" one by 0.069 at 110 mph
  and 0.054 at 75. We hold COR constant (A-022).
- Average loss from off-center hits: 5.3 yd at an MOI of 2500, 3.2 yd at 4500, for a tour-like strike pattern (Table 7).
- Flat-crown heads cost close to 3 mph of club speed through drag (p. 14, citing Quintavalla 2008).
- So head physics is worth roughly 7 yd from the late 1990s to now, by our sum of the figures above. The mean video gap is 13.5 yd.

**`randa-r48-driver-heads`**: measured heads by year, but as charts, so these are our readings.

| Year | Heads | Characteristic time, µs | MOI, g cm^2 | Volume, cc |
|---|---|---|---|---|
| 1992 to 1997 | 4 | 138 to 178 | 2330 to 2760 | 185 to 230 |
| 1998 | 5 | 149 to 179 | 2360 to 3120 | 185 to 250 |
| 2000 | about 8 | 167 to 276 | 2580 to 3640 | 240 to 370 |
| 2003 to 2005 | 9 | 221 to 270 | 3240 to 4230 | 370 to 445 |

After 2006 the limits hold all three roughly flat to 2018 (Figures 12 to 14). It prints 239 µs as equal to a COR of 0.822. Its samples are small and random, and
heads of one year differ a lot, so **year alone does not fix a head's properties**. Head mass stayed near 200 g throughout.

## Shortcomings, in the order we would tackle them

Ranked by judgment: how much it can move advice, times how weak the evidence is. The first job of the research is to replace this ranking with a
measured one. Leads are marked **[opened]**, **[found]** (seen in search results only; what is said about it is the search summary's claim) or
**[idea]** (no document located). Only the first may be cited.

### 1. What a club change does to the swing (A-040 to A-052, A-114)

*Now:* each golfer responds in a straight line to each spec, independently, with mostly guessed sizes. The length effect comes from an abstract and the
head-mass effect from another paper's summary; both sources are still `TODO-verify`.

*Why it matters most:* making golfers twice as variable in this respect cut the network's share of the best gain from 47% to 21% (Phase 5), the only
shift tested that did real harm. It is also what the club-speed column above points at.

*Find:* club speed, delivery and strike location against length, total mass, head mass, swingweight and club MOI, **with the spread between
golfers**, not just means. Does the response bend for big changes? Does it depend on skill or strength? Does it fade as a golfer gets used to a club?

*Leads:*
- [found] Influence of shaft length on driving, 7 category 1 golfers, 46 to 50 in: https://pure.ulster.ac.uk/en/publications/influence-of-shaft-length-on-golf-driving-performance-3/ (site refuses automated access)
- [found] Skilled golfers with drivers of different lengths: https://pure.ulster.ac.uk/en/publications/ball-launch-conditions-for-skilled-golfers-using-drivers-of-diffe/
- [found] Driver masses of 275, 325 and 375 g, 40 golfers, with strike spread, and a separate thesis; the search did not say which link is which: https://link.springer.com/article/10.1007%2Fs12283-020-0320-7 and https://d.lib.msu.edu/etd/45935/FULL_TEXT/view
- [found] Open-access papers on club and shaft mass: https://pmc.ncbi.nlm.nih.gov/articles/PMC10877370/ and https://mdpi.com/2504-3900/49/1/81
- [opened reference to it] *E28, Effect of Club Length on Potential Distance*, 2016, which R19 says sums up six teams' work. Look in the R&A and USGA Distance Insights library: https://www.randa.org/distance-insights
- [idea] Haeufle et al. 2012 on added club mass, already `TODO-verify`; MacKenzie's other shaft and grip studies; theses from Loughborough, Ulster and Calgary.

### 2. How one head differs from another (A-022, A-025, A-114)

*Now:* every driver has the same COR, MOI, CG depth and face. So does every iron of a number. Unexplained differences are small guesses.

*Find:* COR or characteristic time, MOI on both axes, CG depth and height, face size, and stock length and weight, **by release year and by model within a
year**. Then decide what the network is told: release year, head type (low spin, max, draw), both, or measured values when known.

*Leads:*
- [opened] R19 and R48 above. [opened] Maltby head measurements for irons, `golfworks-mpf`: Ping and Cobra so far; other brands' files sit beside them.
- [found] MyGolfSpy CG and MOI reports, 2015 to 2019: https://mygolfspy.com/labs/2019-driver-center-of-gravity-and-moi-report/ and https://mygolfspy.com/labs/2018-driver-cg-report/ (the site returned 403 to our fetcher; the values may be in interactive charts)
- [idea] MyGolfSpy's old-against-new tests; Maltby driver tables; Wishon's data; manufacturers' archived spec pages for stock length and shaft weight by year.

### 3. Irons (A-027, A-028, A-086, A-116)

*Now:* iron heads follow one 2005-era patent whose units we inferred and which is `TODO-verify`. To fit real shots their resistance to twisting had to be multiplied by 3.2, too much to be
real (A-028 still says 2.9; the config has 3.217). Something is wrong and that number hides it. All irons share one COR and one sole. Gaps between amateurs' irons are about half of what 49 real golfers show.

*Find:* measured iron COR, blades against hollow and thin faces; ball speed lost by strike location; iron MOI; loft and length by year; sole and bounce on fat shots.

*Leads:*
- [found] USGA interim procedure for iron COR, as quoted in patents, e.g. https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7131913
- [found] Golf.com robot tests, 7-irons at 80 mph with heel, toe and center strikes: https://golf.com/gear/irons/2024-irons-ball-speed-clubtest-2024/
- [found] Lofts in 2000 and 2026: https://www.golfmonthly.com/features/what-were-standard-iron-lofts-in-2000-and-how-do-they-compare-in-2026
- [opened] `corke-2021-mishits`, already used, for iron strikes. [found] A 7-iron blade against game-improvement test: https://mygolfspy.com/labs/which-is-better-a-blade-or-game-improvement-iron/

### 4. Impact (A-020 to A-024, A-050)

*Now:* a rigid head, no shaft force, no sliding, and a fitted driver COR of 0.874, above the 0.83 rule limit, so it is soaking up something else. COR ignores speed, strike
location and ball.

*Find:* COR against speed for real heads and balls; COR across the face; friction and sliding by loft, wet and dry; whether the 0.874 and the 3.2 go away once these are in.

*Leads:*
- [found] *R22-04, Effects of club flexibility at different swing speeds*: https://www.usga.org/content/dam/usga/pdf/2026/R22-04-Effects-of-club-flexibility-at-different-swing-speeds.pdf
- [found] A PING impact paper that models sliding and sticking: https://mdpi.com/2504-3900/49/1/27
- [found] Sliding friction during impact: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5213996/ and a rulemakers' report on grooves and spin: https://www.jga.or.jp/jga/html/rules/image/info_groove_spin_generation_interim_report_en.pdf
- [found] Driver presentation, launch and outcomes: https://pure.ulster.ac.uk/en/publications/the-relationships-between-driver-clubhead-presentation-characteri-3/

### 5. Golfers (A-070s, A-080, A-081)

*Now:* most spreads rest on one R&A/USGA study that pools golfers and shots. How much is between golfers and how much is within one is a guess, as are all the links between
traits. Drives are still short against most real groups we checked, and women's most, even after the club-speed fix.

*Find:* strike location, face, path and speed spread **within** golfers by skill; amateur women; attack angle by skill.

*Leads:*
- [found] Betzler, Monk, Wallace and Otto 2012, variability of presentation and strike location, doi 10.1080/02640414.2011.653981
- [found] MyGolfSpy vertical strike study: https://mygolfspy.com/mygolfspy-labs-the-impact-location-study/
- [found] Clubhead presentation of elite golfers: https://pure.ulster.ac.uk/en/publications/clubhead-presentation-and-spin-control-capability-of-elite-golfer-6/

### 6. Changes during and between sessions (A-077, A-101)

*Now:* a golfer swings the same from the first ball to the last, and every day. So the tool cannot tell "newer club" from "warmed up", which is exactly the doubt over the videos.

*Find:* change in speed and strike over 5 to 60 balls; day-to-day spread; how fast a golfer settles into a strange club.

*Leads:*
- [found] TrackMan 4 reliability within and between sessions, Bishop et al.: https://repository.mdx.ac.uk/download/be181d52982e362d1ce01b36a328da43d62514bcb7bc3a394159898a997e7ee9/856196/Bishop_etal-Journal%20of%20Sports%20Sciences_41%2823%292138-2143_Trackman%204.pdf
- [found] Warm-up and driving in amateurs: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7575068/
- [opened] The Shanghai data in `data/public/shanghai_tdcs/` has the same golfers before and after an intervention; worth checking for shot order.

### 7. Flight, ball and air (A-003, A-005, A-010 to A-017)

*Now:* drag and lift come from a 1990s ball and are stretched well past their range for irons. One ball, sea level, 15 C, no wind. Long irons carry 4 to 5 yd short. Monitors that
compute carry read 6 to 9 yd longer than we do; where radar saw the ball land we agree within about a yard.

*Find:* modern-ball drag and lift at iron spin; ball-to-ball differences; what conditions monitors assume when they compute carry, which may explain most of the gap.

*Leads:*
- [found] https://link.springer.com/doi/10.1007/s12283-020-0318-1 (golf ball aerodynamics; read the abstract first)
- [idea] *R20, Effect of Equipment on Distance: Golf Balls*, cited by R19; the USGA's Overall Distance Standard method; TrackMan and Foresight documents on normalized carry.

### 8. Launch monitors (A-060 to A-063, A-110 to A-113)

*Now:* error sizes lean on one lab comparison of 2015 devices. Errors that change with the club were found there and left out.

*Find:* current devices against a reference; **whether club speed and smash factor are biased by head size or shape**, since the finding above depends on it.

*Leads:* [found] Mevo+ against TrackMan 4, 29 youth golfers, Brennan et al. 2024: https://experts.mcmaster.ca/scholarly-works/3384589. [found] https://pmc.ncbi.nlm.nih.gov/articles/PMC9739191/

### 9. What counts as better (A-086 to A-092)

*Now:* amateurs are scored with PGA Tour strokes. An iron earns nothing for going farther. That is a choice, not a finding, and it is why both old blades were favored.

*Find:* expected strokes by handicap, on the course; how fitters weigh distance, gapping, descent angle and spread. *Leads:* [idea] Broadie's amateur tables; Shot Scope and Arccos reports.
**The iron question is the owner's to decide**, so bring options.

### 10. What the network has seen

Not physics, but the same failure. It gives wrong answers with no warning outside its training: driver length changes beyond about 1.5 in, drives past about 265 yd, carry with no ball
speed, clubs whose rows show different readings, and more than one kind of club in a session. Fairway woods, hybrids, wedges and 3-irons do not exist. *Do:* list what real fittings contain, train wider than that, and add one
check that flags anything outside it.

## What we can test against

| Data | State |
|---|---|
| 33 Shanghai golfers | Used for tuning |
| 16 Shanghai holdout golfers | **Spent** (A-106) |
| CaddieSet; the owner's sessions | Tests only. One club version each, so they cannot test club changes |
| Videos, similar-age clubs (5) and old against new (10) | Tests only, already looked at, so a pass is weak evidence |
| Golfers hitting several known clubs, every shot kept | **We have none.** The biggest hole |

So part of the research is finding new test data: many golfers, several clubs of known spec, every shot, order recorded. Ideas: authors of the length and mass studies above; robot tests, which isolate the
head from the golfer; MyGolfSpy. Contacting anyone is the owner's call.

## Rules for the research

- Cite only what was opened, with a page or table. A search summary is a lead, never a source. Add rows to `sources.md` as `VERIFIED` only then.
- For each number record: value, spread, units, who or what was measured, sample size, how, locator, and whether we may reuse it. Values read off a chart say so.
- Look for evidence against our assumption, not only for it. Report conflicts between sources rather than picking one.
- "Not found after searching X, Y and Z" is a result. It sends the item to *widened* or *guarded*.
- Keep fitting data and test data apart, and write the pass marks before changing the simulator.
- Papers and data stay in git-ignored `data/`. The repository is public.
- Some sites refuse automated access (MyGolfSpy, Today's Golfer, Ulster). Do not work around it: list what the owner should open by hand.

## Order of work

The owner has approved going straight through to a retrained network, without stopping at the design (2026-12-28).
This replaces the phase-gate stop in `CLAUDE.md` for this piece of work only.

1. **Research**, one track per group of sections, until new searches stop turning up anything new. Result: `docs/simulator_evidence.md`, one table per
   shortcoming with the evidence, conflicts and its state.
2. **Rank by measurement.** Move each assumption across its evidence-based range in the simulator and record how far true carry gaps and the best
   club move. Build what matters most first; drop what does not matter.
3. **Design**: one written proposal covering everything worth changing, with priors, new network inputs and what is out of scope. Write the pass marks and
   commit them before building.
4. **Build and refit** in the order `CLAUDE.md` gives, one shortcoming at a time, each with physics tests against published numbers and its own commit.
5. **Rehearse** on about 4% of the training, as Phase 8 did. It caught a gap in the training sessions then.
6. **Retrain once**, about 5.4 h for Tier F and 1.2 h for Tier S last time, then recalibrate and judge against the marks. Look at the videos last, and once.
7. **Keep the old network as the default** unless the new one passes every mark. Say so plainly if it does not.
