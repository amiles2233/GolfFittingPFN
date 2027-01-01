# The one-page report

`scripts/report.py` turns a request file (the same one `scripts/recommend.py` reads) into one HTML page that needs
nothing else, in git-ignored `runs/report/`. It prints on one page for most sessions. Built 2027-01-01 to the direction
in `docs/next_steps.md`, "Deleted shots and what the tool claims".

```bash
uv run python scripts/report.py configs/examples/two_drivers.yaml --title "Two drivers"
```

In order: the verdict and its odds; what is behind it, as the swings showed it and as it is expected to last; what would
settle it; the golfer's own averages and shots; what to know before relying on it. The network's predicted carries are
folded away at the end. Words follow the scale in `configs/utility/advice_scale.yaml`. When shots were deleted with only
one of the two clubs, a box under the verdict says the odds do not allow for it; when nobody said, the page asks.

The odds are the existing ones. Two things are new (`src/golfpfn/behind.py`), each fitted on 4,096 simulated golfers who
hit 22 shots with each of three clubs and tested on 4,096 others (`scripts/fit_report.py`, `runs/v4_report-seed20330103`).

## Why: straighter, fewer bad shots

"Straighter" compares the width of the strip the middle half of shots lands in. The network's outermost side-to-side
bins are too wide to go further out with drives: on the middle 80% of shots, what it said of drivers was no better than
chance. Distance already had its calibration. When the page names a club (65% sure or more), against the golfer's own:

| | Names one | Then: stated / right |
|---|---|---|
| Straighter, drivers (under 8 shots with either; 8 or more) | 8%; 10% | 72% / 80%; 73% / 74% |
| Straighter, irons | 41%; 44% | 79% / 80%; 79% / 81% |
| Fewer bad shots, drivers | 34%; 39% | 70% / 70%; 71% / 73% |
| Fewer bad shots, irons | 31%; 38% | 76% / 74%; 77% / 76% |

So with drivers the page nearly always answers "can't tell" on straightness, and should. In club tests, where neither club
is the golfer's own, it names one more often, and stated and right agree within 7 points.

These are the same prediction taken apart, not causes found separately: a reason can be unclear when the verdict is not.

## What would settle it: rarely more swings

How often the odds are clear (80% sure or more) once 20 shots are hit with each club:

| Odds now | Golfer's own club: said / were | Club tests: said / were |
|---|---|---|
| Toss-up (35 to 65%) | 4% / 2% | 3% / 2% |
| Leaning (65 to 80%) | 22% / 18% | 24% / 21% |

**This corrects the plan.** It had "hit five more with each" as the ordinary answer. For a toss-up, going to 20 shots with each
almost never gives a clear one: shots vary far more than clubs do. The page says so, and only advises more swings where
they may help (A-144).

What it says is a few points too hopeful, most where the second club has not been hit yet (18% said, 11% were). The
form was changed once, after the first test set showed it 4 points too hopeful on toss-ups; the figures here are from a
third set, used for nothing else.

## Limits

- Everything above is simulated. The page says so at its foot.
- Sessions typed in as averages get the verdict and the distance only.
- With three or more clubs the page is about the best two; the others get a line each.
- "More swings" looks at the two clubs alone, and stops at 20 each: the network trained on at most 45 shots.
- Clubs hit on different days still cannot be compared.
- A new network needs `scripts/fit_report.py <its config> --write`. Without it the page leaves these two parts thinner.
