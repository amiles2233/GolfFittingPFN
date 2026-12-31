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

## What fixes it (2026-12-31)

Each network differs from the original in one thing, except the combination. Gap: 384 golfers against exact inference. Regret and carry: 16,384
others.

| Trained with | Gap, strokes a shot (95%) | Share of best gain (exact 72%) | Regret | Carry CRPS | Passes the marks for recommending |
|---|---|---|---|---|---|
| original recipe | 0.0069 (0.0053 to 0.0086) | 48% | 0.0145 | 6.560 yd | |
| loss on differences between clubs | 0.0029 (0.0021 to 0.0037) | 63% | 0.0105 | +0.7% | yes |
| twice the steps | 0.0029 (0.0020 to 0.0037) | 64% | 0.0105 | -1.7% | yes |
| twice the several-club sessions | 0.0043 (0.0032 to 0.0054) | 59% | 0.0122 | -0.8% | yes |
| network three times the size | 0.0065 (0.0050 to 0.0081) | 49% | 0.0152 | 0.0% | **no**, regret is worse |
| *follow-up:* the loss and twice the sessions | 0.0026 (0.0018 to 0.0033) | 66% | 0.0102 | 0.0% | **no**, see below |

- **Not settled.** The combination has the least regret, so it is the one judged against the 0.002 mark. Its interval contains 0.002: undecided.
- **The combination is not worth having over the best single change** by the rule written before it was trained: its regret is lower by 0.0003
  (0.0001 to 0.0005) than the loss alone, and 0.001 was asked for.
- The loss and twice the steps cannot be told apart on regret (difference 0.0001, -0.0002 to 0.0003).
- All 80% intervals for carry, lateral and strokes hold between 79.8% and 81.3%.

**The likely cause: which club is better is learned slowly, and training stopped too early.**

- Twice the steps with the same loss, sessions and size does as well as the new loss. So the old loss can teach it; it needs longer. The guess
  written first, that the loss had to change, was only partly right.
- The three changes that helped all give more push toward club differences: scored directly, practiced more often, or practiced for longer. A
  larger network, which gives none, did nothing.
- The training loss hides this. It fell only from 2.983 to 2.969 with twice the steps, while the gap more than halved. It should not be used to
  decide that training is done.

**Recommended at this point: twice the steps** (replaced below, once both together were scored). It ties for the best picks, is the only one of the two that also improves
carry, and needs no new code. The cost is time: v3's full training took 6.7 hours for 100,000 steps, so about 13.5. The new loss is the
alternative if that is too long, but its speed on the full simulator is unmeasured (it simulates extra shots for every candidate). Whatever is
chosen, log the regret of the picks on several-club sessions during training.

**Limits.** Simplified golfers (Tier S) only: the gap cannot be measured on the full simulator, which has no exact answer, though regret can. One training
run of each recipe, but for the new loss (below). The same 384 and 16,384 golfers scored every network.

**The repeat** (the new loss with other sessions and starting weights, finished 2026-12-31):

- The picks hold up: gap 0.0030 (0.0022 to 0.0038) and regret 0.0106, against 0.0029 and 0.0105. The two runs differ by 0.0001 in regret, so the
  improvement of 0.004 is not luck of the seed.
- **Carry does not:** its CRPS is 1.4% worse than the original's, over the 1% allowed, where the first run was 0.7% worse. The repeat would have
  failed the marks. The new loss at 100,000 steps should be counted as costing about 1% on carry, at the limit. This favors twice the steps.

## Both together: the recommended change (2026-12-31)

The new loss with twice the steps, the last follow-up, is the best network on every measure of picks:

| | Gap, strokes a shot (95%) | Share of best gain (exact 72%) | Regret | Carry CRPS |
|---|---|---|---|---|
| original recipe | 0.0069 (0.0053 to 0.0086) | 48% | 0.0145 | 6.560 yd |
| the new loss | 0.0029 (0.0021 to 0.0037) | 63% | 0.0105 | +0.7% |
| twice the steps | 0.0029 (0.0020 to 0.0037) | 64% | 0.0105 | -1.7% |
| **both** | **0.0017 (0.0011 to 0.0023)** | **69%** | **0.0092** | **-1.0%** |

- **It passes the rule written before it was trained:** regret is lower than the best single change's by 0.0013 (0.0011 to 0.0016), where 0.001 was
  asked for. 80% intervals hold 80.6% (carry), 80.3% (lateral) and 79.8% (strokes). Longer training removes the new loss's cost on carry.
- **The target is not met by the mark.** The gap is now below 0.002, but its interval ends at 0.0023, so the verdict is "undecided", not "closed".
- With only the golfer's own club hit, the gap is 0.0002 (0.0000 to 0.0005): closed.
- What is left is mostly in golfers with more shots (0.0022, against 0.0012 with fewer). Its differences between clubs have a correlation of 0.96 with
  the exact ones, up from 0.60.
- One training run. The two runs of the new loss alone differed by 0.0001 in regret and 0.6 points in carry CRPS.

**Recommended for the next full training: the loss on differences between clubs, and twice the steps.** Same network size, same sessions. Before it
starts: measure the speed of the extra simulated shots (`truth_shots`) on the full simulator; twice the steps alone is about 13.5 hours. If the
two are too slow together, twice the steps alone is the fallback.
