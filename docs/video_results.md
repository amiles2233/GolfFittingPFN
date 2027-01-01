# The sealed video comparisons, scored

Scored once, on 2026-12-31, by [video_marks.yaml](../configs/experiments/video_marks.yaml) ([why those marks](video_marks.md)). The script, the hash of the club sheet and the
ranges' factors were committed first (`cfbc3aa`), and the sealed files' hashes matched before and after. `scripts/score_videos.py` will not score again over its own report.

## In short

- **The question:** shown only the shots with the club a golfer hit first, does the tool's 80% range hold the gap in average carry that the video then shows, about 80% of the time?
- **Neither judged network passes, and both miss on the milder side: their ranges are too wide, not too narrow.** v2 (in use) held 111 of 119, v4 105; 86 to 103 passes.
- **The guesses themselves say little.** On average v2 missed by 8.3 yd; always saying "no difference" misses by 8.4.
- **Nothing is installed or changed.** v4 had already missed three of its own marks, so v2 stays. The rule about a warning beside every carry range was for ranges that are too narrow.

## Results

| | v2 (in use) | v4 | v3 | Phase 8 |
|---|---|---|---|---|
| Inside the 80% range, of 119 | **111 (93%; 87% to 97%)** | **105 (88%; 81% to 93%)** | 108 (91%; 84% to 95%) | 97 (82%; 74% to 87%) |
| Verdict (86 to 103 passes) | does not pass: too wide | does not pass: too wide | too wide (reported only) | passes (reported only) |
| All 122 (89 to 106) | 113 | 107 | 110 | 99 |
| Best-fitting width for the true gap, times ours | 0.4 (0.0 to 0.7) | 0.4 (0.0 to 0.8) | 0.3 (0.0 to 0.7) | 0.8 (0.2 to 1.3) |
| Inside the narrower range for the true gap (about 55% expected) | 71% | 67% | 61% | 56% |
| Typical miss, yd ("no difference": 8.4) | 8.3 | 8.8 | 8.5 | 8.5 |
| Rank correlation of guess and gap | 0.19 | 0.17 | 0.13 | 0.16 |
| Video minus guess, second club minus first, yd | +3.7 (+1.2 to +6.2) | +4.9 (+2.5 to +7.4) | +4.3 (+1.8 to +6.8) | +4.3 (+1.8 to +6.8) |
| Video minus guess, newer minus older (38 pairs), yd | +4.5 (+1.2 to +7.7) | +4.6 (+1.2 to +8.1) | +4.6 (+1.2 to +8.1) | +5.0 (+1.6 to +8.4) |
| Interval score (lower is better) | 49 | 49 | 48 | 47 |
| Averages set, of 38 (no mark) | 34 | 31 | 32 | 27 |

v4's interval score less v2's: -0.1 (-1.5 to +1.6). As expected, this set cannot rank the networks.

**By group**, with what a true 80% would give:

| Group | v2 | v4 | A true 80% |
|---|---|---|---|
| Drivers, of 77 | 72 | 67 | 54 to 68 |
| Irons, of 42 | 39 | 38 | 28 to 38 |
| W1, of 49 | 46 | 43 | 33 to 44 |
| W2, of 70 | 65 | 62 | 49 to 62 |
| Shots left out, of 64 | 61 | 57 | 45 to 57 |
| Not known to be left out, of 55 | 50 | 48 | 38 to 49 |
| Both lofts known, of 33 | 30 | 30 | 22 to 31 |
| A loft unknown, of 86 | 81 | 75 | 61 to 76 |
| One head, of 15 | 13 | 13 | 9 to 15 |
| First comparison of each channel, of 80 | 75 | 74 | 57 to 71 |

Leaving out unticked shots, TrackMan's normalising, golfers seen before or `edNHVNUGy2Y` changes no verdict for v2. Without the comparisons that have unticked shots, v4 is at 82 of 93, the top of
its band (67 to 82). No comparison went without an answer. All 122 comparisons, with both ranges, are in `runs/video_score/report.md`, which stays out of the repository like the set itself.

## What it means

1. **The fear was ranges too narrow for real club changes, and there is no sign of it here.** The ten old-against-new videos, picked for big gaps, had suggested it (5 of 10 inside for v2, 2 for v4).
   By the power study, ranges half as wide as needed would have been caught 96% of the time.
2. **Much of the excess is probably shot-to-shot scatter.** *Thought of after the result:* these golfers' shots scattered 0.67 times as much as v2 expected, against 0.79 for made-up sessions from simulated
   golfers, so about 15% less. With the scatter they showed in place of the expected one, v2 holds 99 of 119 and v4 97. They may be steadier than simulated golfers of their speed, or their worst shots
   were cut. Videos not known to cut shots show it as much (0.64), which does not prove they kept them all. Nothing here separates the two.
3. **Before the second club is hit, the tool hardly knows which will go farther.** In simulation its typical miss was 13.7 yd against 15.0 for "no difference", and its rank correlation 0.34. Here the edge is
   gone and the correlation is 0.19, which 119 comparisons cannot tell from 0.34. This test hid the second club's shots on purpose; the tool is meant to see both.
4. **The second club, and the newer one, went about 4 yd farther than any network expected.** v2 and v4 expect newer clubs to carry about the same (-0.2 and -0.4 yd); in these videos they went 4.3 yd farther
   (1.0 to 7.5). That could be better clubs, warming up, or reviewers showing new clubs at their best. It is a lead, not a correction to make: fitting to it would use the set up.
5. **Eight gaps fell outside v2's range**, two of them 75 and 81 yd, more than two drivers should differ by. A few bad shots or a mislabelled club are likelier; nobody has looked. They count as misses.

## Limits

- Mostly presenters and strong players: median driver ball speed 154 mph, against 132 for our simulated golfers. It says little about a typical amateur, and nothing about strokes or which club is better.
- About six shots a club, and in 64 of the 119 comparisons some shots are known to be missing.
- 41 of 244 clubs went in without a release year, and 86 of the 119 pairs without at least one loft. Most years come from the text of a search result rather than an opened page.
- The factors were fitted on simulated golfers matched to the set, and held 79.0% to 80.6% of gaps on golfers left out of the fit. Made-up sessions matched less closely held 82% for v2, 80% for v3 and
  Phase 8, and 77% for v4, just under its band.
- Before the script was committed, both readings of one shot with one club (`edNHVNUGy2Y`) scrolled past again. No gap could be had from them.

The set is no longer sealed. Another network can still be run on it, but only as a check, not as a fresh test.
