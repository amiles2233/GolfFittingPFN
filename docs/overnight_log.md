# Overnight log: simulator v2

Run started 2026-12-28 21:36 EST on branch `simulator-v2` (from `old-vs-new-videos` at 35318f4).
Newest entry last. Times are local (EST).

## How to resume

1. `git log --oneline simulator-v2` shows what is built.
2. The last "Running" entry below says what is in the background and where its log is.
3. "Decisions made for the owner" lists every judgment call, newest last.

## Timeline

- **21:36** Branch created. `docs/design.md` has another session's uncommitted change (a blog-post idea under
  "Future work"); it is left alone and never staged.
- **21:38** Five research agents launched in parallel, each writing to git-ignored `data/public/research/`:
  A club response (`track_A_club_response.md`), B heads and impact (`track_B_heads_impact.md`), C golfers
  (`track_C_golfers.md`), D flight and monitors (`track_D_flight_monitors.md`), E test data
  (`track_E_test_data.md`). Sections 9 and 10 of the brief are handled in the main session.

- **21:44** Baseline before any change: 553 tests pass (2 min 20 s). The four calibration scripts take under
  30 s together, so refitting is cheap.
- **21:46** `scripts/rank_assumptions.py` and `configs/experiments/ranking.yaml` written and tried on provisional
  ranges (200 golfers). Final ranges wait for the research.
- **21:47** Opened R19 myself, page images included. Three things the brief did not have:
  1. *A geometry error in our impact model.* On a curved driver face it measures the twisting lever arm in the
     tilted local frame, so the bulge never brings the line of force back toward the centre of gravity. Against
     R19 Table 5 (robot, 7/8 in off centre, 240 ft/s) we lose 23.5 ft/s at an inertia of 1680 where the robot lost
     15 to 20. Taking the bulge into account gives about 20.
  2. *Part of the 0.874 is in R19 itself.* Its Figure 2 prints the fits: with a tour ball a "0.83" head is
     0.951 - 0.00097 x mph, so 0.841 at 113 mph and 0.861 at 93. A "0.76" head is 0.930 - 0.00141 x mph, which
     is 0.803 at 90 mph, almost exactly our fitted iron value of 0.805.
  3. *Our drivers' bulge does not follow their inertia.* With the bulge fixed at 12 in, lowering the inertia to
     1990s values costs 10 yd on average in our simulator, three times R19's Table 7. Old heads had more bulge.
- **21:50** Section 9, my own reading: Broadie 2008 (Golfmetrics, opened, saved in
  `data/public/broadie_2008_golfmetrics/`) has amateur dispersion by scoring group but no table of expected
  strokes for amateurs. No amateur baseline found in a source I could open.
- **21:55** Pass marks written: `configs/experiments/v2_marks.yaml`. Committed before any simulator change.

## Running

- Research agents A to E (started 21:38).

## Decisions made for the owner

(none yet)

## Blocked or listed for the owner

(none yet)
