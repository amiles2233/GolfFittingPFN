# How often golfers hit a disaster

Searched 2026-12-31, for item 3 of `docs/next_steps.md`. The question was whether simulator v3 makes too many disastrous drives, as CaddieSet suggested.

## In short

- **On real courses, very short drives are at least as common as our simulator says.** For handicaps 21 to 28 it is about right; for better players it has too few.
- **So CaddieSet is no reason to make them rarer.** Its golfers hit almost none, which may be because such shots were left out. Its paper does not say.
- **No source was found** for topped or duffed shots counted as such by handicap, for irons, or for how much golfers of one handicap differ.

## The source

`randa-r05-amateur-driving`: the R&A stood at two long, straight holes on each of six courses and measured where every tee shot finished. Its Figure 20 plots
the drives of 2006 to 2011 one by one against handicap: 9,846 of its own and 3,847 from an American amateur championship. It mentions no exclusions. Men only
in that figure. (The figure's legend has the two studies' colors swapped: whole-number handicaps are the R&A's. They are pooled here.)

The dots were counted from the image, and the drives per handicap read off Figure 19. Where the true number is known (127 drives by handicaps 29 to 36) the
method finds 115 to 117, so the shares are, if anything, a little low. The ranges are two ways of allowing for dots on top of each other.

| Handicap | Drives | Under half the usual distance: real | v2 | v3 | Under 100 yd: real | v2 | v3 |
|---|---|---|---|---|---|---|---|
| 0 to 5 | 2,180 | 1.5 to 1.8% | 0.5% | 0.4% | 0.9 to 1.0% | 0.3% | 0.2% |
| 6 to 12 | 5,522 | 1.3 to 1.5% | 0.7% | 0.6% | 1.1 to 1.2% | 0.6% | 0.6% |
| 13 to 20 | 4,288 | 1.7 to 2.2% | 1.3% | 1.5% | 1.9 to 2.3% | 1.3% | 1.6% |
| 21 to 28 | 1,560 | 4.7 to 4.9% | 3.2% | 4.0% | 6.0 to 6.4% | 3.8% | 4.7% |

"Usual distance" is the report's trend line, 250.5 - 3.127 x handicap yards. The simulators: 40,000 men at the same handicaps, driver, distance after roll. Counting error
alone is about 0.3 points in the first row and 0.5 in the last. Our averages match the report's (245, 227, 207 and 185 yd against its 2018 figures of 245, 223, 207 and 190).

**The whole low end agrees.** The report's shortest tenth of driver shots end under 74% of the median (2018); ours under 79%.

## What could mislead

- **A course is not a fitting bay.** A drive that hits a tree counts as short; nothing stops our drives. That raises the real share, most of all for good players, who top fewer. Lost
  balls may be missing, which would lower it.
- **Figure 20 seems to include other clubs** (13 to 27% of tee shots). Few of those would end under half a driver's distance unless mishit.
- **It pools golfers.** It cannot say whether every 20-handicapper does this now and then or a few do it often.
- Two or three drives a golfer, during a round, so nerves are included.

Broadie's count points the same way (`broadie-2008-golfmetrics`, Table 3): 1.9, 4.1 and 9.3 awful shots a round for golfers scoring 70 to 83, 84 to 97 and 98 to 120, of 45, 54 and 63 shots
that are not putts. But those include balls out of bounds and in water, so they are not a mishit rate.

## Why launch-monitor data shows fewer

The owner's explanation (2026-12-31): fitters usually delete disastrous shots. It fits, and it is common in published figures: Shot Scope's averages by handicap leave out topped shots
(`golfmonthly-2025-shotscope`). For CaddieSet it is unproven: its paper describes no removal and no selection.

It matters for the tool more than for the simulator:

- **A session with the disasters deleted looks like a steadier golfer than it is.** Nothing tells the network, and no training session is like that.
- **The CaddieSet driver check may punish a network for being right.** If shots were removed, a network that expects more bad drives than were recorded *should* predict a
  shorter average. v3's 7.9 yd miss may be partly this. The marks stay as they were judged.

## What deleting them does to the networks

8,192 simulated golfers (simulator v3), each session as it was and again with its bad shots deleted by the made-up rule of A-142, nobody saying so. 4,399 lost at least
one shot. In those:

| | v2: nothing deleted | v2: deleted | v4: nothing deleted | v4: deleted |
|---|---|---|---|---|
| Own driver's average carry, expected minus true | +1.0 yd | +6.8 yd | +0.2 yd | +6.2 yd |
| Own iron's | 0.0 yd | +5.0 yd | -0.5 yd | +4.5 yd |
| Carry error (CRPS) | 12.63 yd | 13.04 yd | 12.64 yd | 13.03 yd |
| Regret of the club picks, strokes a shot | 0.0419 | 0.0440 | 0.0364 | 0.0400 |

So distances suffer most. The picks get worse by 0.0021 (0.0005 to 0.0038) with v2 and 0.0035 (0.0019 to 0.0052) with v4, more than a typical improvement between networks.
The true averages include the bad shots; a golfer who wants "carry when I hit it well" is asking something else. How much is lost depends on the rule, which is a guess.

## Why fitters delete, and why some do not

Searched 2026-12-31. All opinion and anecdote; no study, no agreed rule and no figure for how often it happens.

- **For:** one really bad swing skews a club's average (`amateurgolf-2019-club-champion`), and an odd top or shank says little about the club (`golfmonthly-2024-fitter-confessions`).
- **Against:** the misses are part of the golfer's game, so the fitting should see them (`pluggedingolf-2021-bad-day`).
- **The trap:** keep every shot with the old club and delete the poor ones with the new (`golfmonthly-2024-fitter-confessions`).

**What it does to a fitting's numbers.** 4,096 simulated golfers, 8 shots with each of four clubs, the rule of A-142; 8.5% of shots deleted:

| Deleted | New club's shown average minus v4's prediction, drivers / irons | Shown gap minus true gap, drivers / irons |
|---|---|---|
| Nothing | -1.7 / +0.2 yd | -0.1 / +0.1 yd |
| From every club | +2.8 / +6.3 | +0.3 / +0.2 |
| From the new club only | +2.8 / +6.3 | **+4.4 / +6.3** |

So deleting evenly moves the averages and leaves the gaps alone, and is even less noisy. Deleting on one side makes the new club look longer. Deleting also hides which club scores better:
picking by average strokes captured 42% of the best possible gain with every shot kept and 36% after even deletion; by longest average carry, 22% and 6%.

**What follows for comparing us with documented fittings:** compare gaps, not averages; compare averages only with our number "with bad shots taken out"; and do not read a miss that
favors the new club as evidence against us unless every shot is shown.

## What to do

1. Do not make disasters rarer in the simulator. Consider more of them for good players, but only after allowing for trees.
2. Train on some sessions with the bad shots removed, by rules like a fitter's (shortest shots, tops, far offline), and tell the network when that was done.
   **Prepared 2026-12-31, not trained:** `docs/v5_training.md`.
3. Have the tool ask how many bad shots were deleted with each club. **Done** for typed sessions and exports (`dropped:` and a number, or `true` for some). v2 cannot use
   the answer, so with it the tool only warns when shots were deleted.
   The tool also shows two average carries for each club, of all shots and with the bad ones taken out (A-143, `scripts/fit_carry.py`). **Done for v2**: on new simulated golfers
   both averages are within 0.7 yd on average and their 80% ranges hold 79 to 83%. Where golfers' responses vary twice as much as assumed, the ranges hold only 72 to 77%.
4. Still wanted: a count by golfer. Sites that refused automated reading and may help if saved by hand: MyGolfSpy (Shot Scope's average with and without mishits, by
   handicap), USGA's *Golfer Performance Measurement, 2023 update* (627 golfers on TrackMan), Golf Digest's *How we processed shots*.

The PDF, the counting script and the simulation are in git-ignored `data/public/randa_r05_amateur_driving/`.
