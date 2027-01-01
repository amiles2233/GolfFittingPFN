# Head to head: how a new network replaces the one in use

**v4 beats v2 by this rule, and is the default since 2026-12-31, on the owner's decision.** v2 and its calibrations are untouched: `--model v2_tier_f_train/best.pt`.

## The rule

Chosen by the owner on 2026-12-31 in place of lists of pass marks. The network in use missed 27 of v5's 106 marks itself, so a list could turn away a better network. Settings:
`configs/experiments/head_to_head.yaml`. Script: `scripts/head_to_head.py NEW --old OLD`.

- **Clearly better picks,** both over all kinds of session and when every candidate is hit: the whole 95% interval, same golfers, on the better side.
- **Clearly worse at nothing a golfer relies on:** picks elsewhere, v2's simulator included; carry error; 80% ranges; the tool's range for a carry gap; the advice's odds; real shots. Clearly worse is the whole
  interval on the worse side *and* a difference above a margin. The margins are judgment.
- Pass marks are still judged and reported. The owner has the last word.

## Another bar for a new ability

The owner's point, 2026-12-31: a network made to handle one more situation need not beat the last one everywhere, only handle that situation and do no harm. So v5, which is v4 plus allowing for
deleted bad shots, has its own rule (`configs/experiments/h2h_v5.yaml`, written before its training):

- **The ability is there.** On sessions that lost bad shots and say so: carry error at least 1% below v4's, its own club's average carry within 2 yd of the truth (v4 misses by 5 to 7), both clearly;
  and being told clearly helps. Otherwise there is nothing to install.
- **No harm, and shown.** Elsewhere the whole 95% interval must lie below the margin. "Not clearly worse", the bar above, lets anything through if the test is noisy enough. The margins are the same, so
  this takes 65,536 golfers a set.

What the two share: picks, carry, ranges, odds and real shots are all judged, and the owner has the last word. A risk of the second bar is drift: each of several networks may lose a little inside the margin. So
compare with v4 again, not only with the last one, if more than one is installed this way.

## v4 against v2

The rule was committed (`8c906ef`) before the comparison, on 20,480 new simulated golfers used for nothing else. It is **not a blind test**: the rule was written knowing v4's earlier results, and its
results on v2's simulator, on `v5_mix` and on real shots had been seen. The full table is in `runs/head_to_head/`, not in the repository.

**Clearly better where it must be: 2 of 2. Clearly worse: 0 of 27 checks.**

| Strokes a shot lost by the pick | v2 | v4 | v4 minus v2 (95%) |
|---|---|---|---|
| **All kinds of session** | 0.0316 (41% of the best gain) | 0.0296 (45%) | -0.0020 (-0.0030 to -0.0010) |
| **Every candidate hit** | 0.0288 (48%) | 0.0260 (53%) | -0.0028 (-0.0037 to -0.0018) |
| Old clubs against new | 0.0399 | 0.0375 | -0.0025 (-0.0041 to -0.0008) |
| Bad shots deleted in some | 0.0332 | 0.0309 | -0.0023 (-0.0037 to -0.0009) |
| v2's simulator, all kinds | 0.0253 | 0.0238 | -0.0015 (-0.0026 to -0.0004) |
| v2's simulator, every candidate hit | 0.0218 | 0.0211 | -0.0007 (-0.0016 to +0.0002) |

| Other checks | v2 | v4 |
|---|---|---|
| Carry error, all kinds | 10.64 yd | 10.67 yd |
| Carry error, v2's simulator | 9.79 yd | 9.88 yd (+0.96%, margin 1%) |
| 80% ranges hold, all kinds: carry, lateral, strokes | 80.1, 77.4, 77.9% | 80.5, 80.7, 80.3% |
| Odds at 65% or more, each by the scoring it was taught | said 77%, helped 79% | said 75%, helped 75% |
| The same, both by today's scoring | said 77%, helped 68% | said 75%, helped 75% |
| Real: owner's sessions, CaddieSet, carry error | 13.44, 11.9 yd | 13.26, 12.0 yd |
| Real: sealed videos, old clubs against new | | no clear difference |

- **Two calls were close.** Carry on v2's simulator is 0.96% worse, just inside the margin. Picks there with every candidate hit are ahead but not clearly.
- **On v2's simulator v4's shot ranges are too wide:** lateral holds 83.2% (v2 80.6%), carry 81.4% (80.3%). Reported only, as the rule said beforehand: v3 corrected that simulator's scatter.
- **Real shots do not favor v4.** They rule out a large loss, no more. None of them tests the picks.
- **Two kinds of change are mixed.** Some of v4's gain in the odds is the irons' credit for distance, which v2 never learned. For the picks it was added to v2's from its own predicted totals, and v2's simulator has
  no credit.

## What installing v4 changed

- `DEFAULT_MODEL` in `golfpfn.recommend`, and the documents. All of v4's calibrations exist, including the two average carries (fitted after the verdict, `scripts/fit_carry.py`; 80 to 83% of true
  averages inside the 80% range on the ordinary prior, 73 to 75% for all shots if golfers adapt twice as variably as assumed). v2 stays available with `--model v2_tier_f_train/best.pt`.
- **Irons earn strokes for distance:** 0.06 a shot for 10 yards (A-141), whether or not the extra length leaves a gap in the bag. With v2 they earn none. For an invented golfer whose
  stronger 7-iron carried 11 yards farther, v2 gives it an 18% chance of helping and v4 30%.

## v5 against v4

2027-01-01, by v5's own bar (`configs/experiments/h2h_v5.yaml`). **v5 does not replace v4.** It has the new ability (4 of 4) and harm is ruled out on all 25 simulated checks, but on real shots it predicts
CaddieSet's drivers 7.2 yd short against v4's 2.9, 4.3 worse where 2 is allowed. Figures and what is known of the cause: `docs/v5_training.md`, "Results".
