# Several clubs hit: does the network leave information unused?

Step 1 of `docs/next_steps.md`. Everything here is on the simplified golfers (Tier S), the only ones with an exact answer to compare with.
Marks: `configs/experiments/several_clubs_marks.yaml`, committed before the test golfers existed.

## The plan, written first (2026-12-30)

- **Group judged:** 384 fresh golfers who hit every candidate. For contrast, 192 who hit only their own club.
- **Measure:** how much more the exact posterior expects from its own pick than from the network's, strokes a shot. The old check used one
  simulated truth per golfer, so one golfer could carry half of it. Each golfer now counts for at most 0.10.
- **Real** if the 95% interval lies above 0.002. **Closed** if it lies below 0.002. Otherwise undecided.
- **Two simple rules** on 16,384 other several-club golfers, fitted on 16,384 more:
  1. *Shrunk averages.* Score each club's own shots (carry and lateral as the camera shows them) on the template holes, aimed and pinned at
     the club's own averages. Shrink the difference from club A by the numbers of shots. One fitted constant for drivers, one for irons.
  2. *Linear.* The same score, with every reading's average and scatter against club A's (shrunk the same way) and the spec changes, in a
     ridge regression.

  A rule that beats the network shows the shots hold more than it uses. A rule that loses shows nothing: the exact posterior already
  proves what they hold.
- **If the gap is real,** four changes to training, one at a time: a loss on the differences between clubs, twice the several-club
  sessions, a larger network, twice the steps. One training seed each, so a difference under 0.001 is not acted on.

**What had been seen.** The 256 golfers of the first check were scored again with this measure to choose the sample size: 0.0079 (SE 0.0016) over
the 104 who hit every candidate, 0.0064 (SE 0.0053) over the 80 who hit only their own club. They are not used again.
The scoring code was tried on 1,582 old several-club sessions: regret 0.0153 for the network, 0.0246 for shrunk averages, 0.0139 for the linear
rule.

**A guess at the cause, also written first.** A shot's strokes gained vary by about 0.36, and clubs differ by about 0.045 for the same golfer.
The training loss scores single shots, so which club is better is a tiny part of it, and the network may simply not have been pushed to
learn it. If so, the loss on differences should help most.

## The verdict (2026-12-30)

**The gap is real.** On the 384 golfers who hit every candidate, the network gives up 0.0069 strokes a shot against exact inference (95%: 0.0053 to
0.0086). The mark was 0.002. Against the simulated truth it is the same size: 0.0067 (0.0035 to 0.0099).

| 384 golfers, every candidate hit | Gap to exact, strokes a shot (95%) | Share of the best gain |
|---|---|---|
| exact inference | | 72% |
| linear rule | 0.0039 (0.0030 to 0.0047) | 63% |
| network | 0.0069 (0.0053 to 0.0086) | 48% |
| shrunk averages | 0.0150 (0.0127 to 0.0174) | 9% |
| keep club A | 0.0195 (0.0170 to 0.0220) | 0% |

- **A linear rule beats the network.** On 16,384 golfers its regret is 0.0120 against 0.0145 (difference 0.0025, 95%: 0.0020 to 0.0031). It uses the
  same readings, so the shots hold more than the network takes from them. Shrunk averages alone do far worse than the network.
- **With only the golfer's own club hit**, the gap is 0.0017 (0.0011 to 0.0024): undecided by the mark, and about a quarter of the size.
- **The sampler.** 73 divergences, in 8 of the 384 golfers, and 3 with R-hat above 1.02 (at most 1.022). On the 104 golfers with no divergence and
  R-hat at most 1.01 the gap is 0.0074 (0.0038 to 0.0111), so the verdict does not rest on the others. Among the own-club golfers all 138
  divergences are in one.

**Where it lies** (`several_clubs.py detail`; looked at after the verdict, before any changed network was scored):

- The network's gap is 0.0054 for the half with fewer shots and 0.0086 for the half with more. The linear rule's is 0.0042 and 0.0035. The
  intervals for the two halves overlap, so this is a hint: the network falls behind as evidence builds up.
- Its differences between clubs have a correlation of 0.60 with the exact ones (linear rule: 0.72) and a slope of 0.37 on them. A slope near the
  squared correlation (0.36) is what a calibrated predictor with less information gives. So the network is not overcautious about what it
  knows; it has drawn less from the shots.
