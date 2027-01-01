# Marks for the sealed video comparisons

**Scored on 2026-12-31: [video_results.md](video_results.md).** What follows is as it was written before.

Written and approved by the owner on 2026-12-31, while v4 was training. The marks are in
[video_marks.yaml](../configs/experiments/video_marks.yaml). Nothing has been predicted or scored on
the set, and no gap between a golfer's two clubs has been computed.

## In short

- **The question:** shown only the shots with the club a golfer hit first, does the tool's 80% range hold the gap the video then shows, about 80% of the time?
- **The mark:** 119 comparisons count. 86 to 103 inside (72% to 87%) passes. Fewer means the ranges are too narrow, more that they are too wide.
- **The networks:** v2 (in use) and v4 are judged; v3 and Phase 8 are reported. All are scored in one run, once, after v4 is finished.
- **What it can show:** ranges half as wide as they should be would be caught 96% of the time. It cannot rank the networks.

## Two ranges, not one

The video's gap is a difference of two averages of about six shots each. Luck alone moves it by about ±13 yd with drivers and ±11 with irons
(80% ranges). So there are two ranges, and only the wider one can be tested against a video:

| 80% range, typical half-width in simulation (v2) | Drivers | Irons |
|---|---|---|
| The lasting gap: what a golfer wants to know | ±13 yd | ±8 yd |
| The gap this video will show: what is tested | ±21 yd | ±19 yd |

If all is well, the narrower range holds only about 55% of the videos' gaps, not 80%. Earlier scoring here compared videos with the narrow range, which was
too strict on the tool. **For the blog:** "the video says 11, our guess is 5, and we expected the video to land between -16 and 26" is the tested claim. A range of
2 to 15 would be about the lasting gap, which no video shows.

The luck is worked out from how much the network expects shots to vary, not from the shots themselves: three shots say little about spread, and one mishit
would widen the range just when it is needed.

## Why one club seen, the other predicted

It is a real prediction, and it is what the tool does for a club not yet tried. With both clubs' shots given, the network has already seen the gap it
would be judged on. That estimate is listed for each golfer, unscored.

## What the test can and cannot show

2,000 simulated sets of 122 golfers with this set's shot counts, typical ball speeds and share of known lofts, v2 network (`marks_power.py` and
its output `marks_power.txt`, git-ignored with the set in `data/public/youtube/wide/`):

| If in truth | Inside, on average | Passes | Too narrow | Too wide |
|---|---|---|---|---|
| all is as the simulator says | 80% | 96% | 2% | 1% |
| true gaps miss our guess by 1.5 times as much | 72% | 44% | 56% | 0% |
| by 2 times | 65% | 4% | 96% | 0% |
| by 3 times | 50% | 0% | 100% | 0% |
| by half as much | 87% | 57% | 0% | 43% |
| golfers adapt twice as variably to a new club | 69% | 18% | 82% | 0% |
| golfers' shots vary 30% more than expected | 74% | 67% | 33% | 0% |
| every guess is 5 yd too low | 78% | 91% | 9% | 0% |

- *A pass is weak praise.* Ranges that should be 1.5 times as wide pass 44% of the time. The fitted width, reported beside the mark, notices them more often (75%).
- *A failure has two possible causes*: true gaps, or shot-to-shot scatter, larger than we assume.
- *A steady error of 5 yd* mostly escapes the mark, but the reported average miss would show it 73% of the time.
- *Better than saying "no difference"?* In simulation our typical miss is 13.7 yd against 15.0, because luck swamps both. The test would show that in about half of sets, so it is
  reported without a mark.
- *Networks against each other:* v2 and v3 agree on whether a gap is inside for 97% of simulated golfers.
- *Shots left out:* cutting each club's shortest shot in 66 of the 122 moves the share inside by under 2 points. Editors who favor one club would do more harm, and we cannot tell.
- *The limits:* this trusts our simulator, few of whose golfers are this fast (some shot counts rest on a handful), and it treats golfers as independent though 122
  come from 82 channels.

## Judgment calls, all approved as written

1. **The six with a warning.** Decided from the warning alone: out if it is in doubt which club was hit or whether the golfer made their own ordinary swing, in if only the golf was poor.
   - Out: `7AF8n5e78CY` (111 against 126 mph), `ObuKYeas-jw` (swings made to order at three speeds), `rRT_pP7oSOo` (which club some rows belong to is uncertain).
   - In: `NQdlswFrIXQ` (127 against 135 mph), `YhqzGcR175E` (a mishit), `FcFnYpj3xwQ` (both readers agreed on the clubs).
   - The result with all 122 always stands beside it.
2. **W1 and W2 together**, shots left out included. Only 17 of the 122 are known to show every shot, so a strict set would test nothing.
3. **It can stop v4 but not install it.** v4 must still pass its own marks. If v2 fails and v4 is not installed, v2 stays and the tool says how often its ranges held.
4. **Score once, after v4.** *Decided by the owner, 2026-12-31: wait for v4.* The alternative, scoring v2 now, gives the blog its number sooner, but we would know the answers while still deciding about v4.
5. **Release years are given**, from a sheet made from club names before scoring, because v2 was built to use them and the tool would ask.

The hierarchical models are left out: they were fitted to an older simulator and do not predict a gap in average carry.

## Reported whatever happens

The count inside and its interval for all four networks; the fitted width; average and typical miss; the comparison with "no difference"; every group in the marks (drivers and irons,
W1 and W2, shots left out, lofts known, and so on) with its own band; the averages set (38 golfers, no mark, since shot counts are mostly unknown); and a table of all 122 golfers with the
video's gap, our guess and both ranges, misses included.

## To settle before scoring

- `edNHVNUGy2Y`: the second club's label ends in "Fairway 3 wood". Someone has to settle from the label whether it is a driver.
- Still to be written: the sheet of clubs and the scoring script. Both are committed before the run.

## Slips while drafting

- While I was looking at notes and file layouts, two readings of one shot's carry (`edNHVNUGy2Y`, one club) and some numbers for one club of `-CmIjjbw7hk` (not its carry)
  came up on screen. Neither gives a gap, and nothing here rests on them.
- The first version of the range was far too wide for the longest drivers, about one drive in seven: 98% of their simulated gaps were inside. It was capped, on simulated golfers only.
  They still land inside 95% of the time, so they are also reported apart.
