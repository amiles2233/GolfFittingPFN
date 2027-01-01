# Next steps

Written 2026-12-30, after simulator v3 and the switch to the v2 network; the default is v4 since 2026-12-31. Ideas, not commitments. Each says why, the first thing to try,
and what would settle it. Evidence is in `docs/simulator_v3_results.md` unless another file is named.

## 1. Why the network leaves information unused when several clubs are hit

**Answered on simplified golfers, not yet settled** (2026-12-31, `docs/several_clubs.md`). On 384 new golfers who hit every candidate, the network gives up
0.0069 strokes a shot against exact inference (95%: 0.0053 to 0.0086), and a linear rule beats it. It had not been trained long enough to learn which
club is better, which the training loss does not show. A loss on the differences between clubs and twice the steps each cut the gap to 0.0029, and
together to 0.0017 (0.0011 to 0.0023), with better carry. A network three times the size did nothing.

**Tried on the full simulator** (v4, 2026-12-31, `docs/v4_training.md`). The recipe carries over but gains less: regret 6 to 12% lower than v3's with several clubs hit, on
all three sets of sessions. v4 beats v2 on its own simulator, not clearly on v2's, and is only level over all kinds of session. It missed 3 of 69 marks, so v2 stayed. By the head to head that has
replaced pass marks it beats v2, on new golfers clearly so over all kinds of session too (`docs/head_to_head.md`), and it is the default since 2026-12-31.

**Next.** Use the recipe for the next training, together with items 3 and 4.

**Settled when** the network is within 0.002 strokes a shot of exact inference on several-club sessions, the whole 95% interval. Nearly: it ends at 0.0023.

## 2. Train on true walk-ins

**Why.** Every training session has a club that is the golfer's own. When nobody's club is current, the tool asks both ways and corrects for the head start
afterward (`docs/design.md`, "Club tests, head to head"). That works in simulation but is a patch, and all three clubs are then new to the golfer.

**First.** A session type with no current club, a flag that says so, and marks for "chance of being the best" written before training. Can share a
training run with items 3 and 4.

## 3. Sessions with the bad shots deleted

**Why.** This item used to say the simulator makes too many disastrous drives, because CaddieSet's golfers hit almost none (1.1% under 70% of the golfer's usual carry;
v3 expects 7%, v2 3.5%). A count of 13,700 measured tee shots says otherwise: on real courses such drives are as common as in the simulator at 21 to 28 handicaps and more
common below that (`docs/bad_shots.md`). Fitters usually delete them, so recorded sessions can look steadier than the golfer is, and the network is never told.

**Prepared, not trained** (2026-12-31, `docs/v5_training.md`): the sessions, the number deleted with each club given to the network where someone says it, some sessions where
only the new clubs lost shots, the question in the tool, a second average carry to hold against a fitter's screen, and marks. In simulation, deleting
them makes today's networks expect a golfer's own club to carry 5 to 7 yd too far, and costs their picks 0.002 to 0.0035 strokes a shot. Not yet known: how much golfers of one
handicap differ, and what rule fitters really use. CaddieSet and the owner's sessions stay a check, never a target.

**Trained** (2027-01-01, `docs/v5_training.md`, "Results"): in simulation v5 learned it and did no harm, but it predicts CaddieSet's drivers 7.2 yd short (v4 2.9; at most 2 worse allowed), so v4 stays.

**Why it misses, as far as can be told without training** (2027-01-01, `docs/real_driver_miss.md`): a third of the gap to v4 is hedging, and most of the rest goes with these golfers' wide spread of carries without very short ones. Whether
deleted shots taught v5 that, or chance, is open: v3 and v4 differ by 5 yd here without them. CaddieSet's drives also run 7 to 11% long for our flight, which pulls every network short, so 2 yd was not a fair limit.

**Next.** No training for this alone (the owner, 2027-01-01). When a network is next trained for another reason, train it with two seeds: that shows how far such misses move by chance. Until then, "Deleted shots and what the tool
claims" below. Fresh real golfers, with launch angle measured and it known whether shots were deleted, are needed to judge the next network.

## 4. Topped shots that roll rightly

A ball that never leaves the ground feels no air drag, and most topped drives end behind the tee. Worth at most 0.004 strokes a drive, but
it is a plain error. Needs the ground and flight constants refitted, so do it with the next simulator change.

## 5. Real golfers changing clubs

**Why.** Nothing above can show that the advice is right for real people. The real evidence is fifteen video comparisons picked by others, 122 chosen by rule (mostly
strong players), and same-club shots.

- **The owner's two sets of irons in one session**, at least 10 full swings with each matching pair, alternating every few shots. The Phase 8 and v2
  networks now disagree about them, which makes it a sharper test. Their predictions are written down, outside this repository.
- Shot-level data from authors who have it: Loughborough, S. MacKenzie, Plugged In Golf. The owner's call, since it means writing to them.
- **Done, 2026-12-31** (`docs/video_results.md`): 122 golfers from videos, chosen by rule, sealed and scored once. Of 119 that count, the 80% ranges held 111 gaps for v2 and 105
  for v4: too wide, not too narrow. Guesses made before the second club was hit beat "no difference" by almost nothing. These videos and the ten old-against-new ones are used as
  tests now.

## 6. Decisions only the owner can make

- **Train with the irons' distance credit of 0.06 strokes per 10 yd.** Decided and built (A-141), but no network has learned it. Set
  `iron_credit: true` in the training experiment and in every set that evaluates or calibrates that network; training refuses to start if the
  experiment does not say. Older experiments leave it off, so older networks are judged as they were trained. Why it is worth doing: real scores put it at
  0.046 to 0.068, and consistency still counts for more (`docs/simulator_evidence.md`, section 9). It changes what the network is trained on, so it
  belongs in the next retraining, with its marks committed first.
- **Which failures matter.** Six of the ten old-against-new gaps would have to fall in range; no network has managed more than five.

## Deleted shots and what the tool claims

Agreed with the owner, 2027-01-01, after `docs/real_driver_miss.md`. The one-page report (`docs/report.md`, `scripts/report.py`) follows it since the same day; `recommend.py` and the charts do not.

**Deleted shots are a selection problem, and more training does not solve it.** Every golfer hits bad shots. A fitter may delete some because they were bad, and we see what is left: data missing not at random. A tidy session may be a steady golfer
or a trimmed one, and only the prior or someone's word can tell them apart. v5's prior on how fitters delete is a guess (A-142). Much of the error cancels when every club is trimmed by one rule, so picks suffer less than
distances: in simulation v5 makes 43% of the best gain against v4's 42%. It does not cancel when only the new club loses its bad shots.

1. Ask every time whether shots were deleted, how many, and with which clubs. Better, ask for every shot to be kept. `dropped:` takes the answer.
2. When nobody knows, lead with the average that leaves bad shots out (A-143), which deletion hardly changes, and call the other less certain.
3. v4 stays the default. v5 is worth considering only where someone says shots were deleted. No real session has tested it there.

**Lead with the comparison, not with predicted distance.** Predicted carry is the engine. An error common to both clubs mostly cancels between them, and a stated carry is the first thing a golfer finds wrong. In this order:

1. The verdict and its odds, with "too close to call" as an ordinary answer.
2. What drives it: longer, tighter, or fewer bad misses.
3. What would settle it. Seldom more shots: going to 20 with each makes about 2% of toss-ups clear (`docs/report.md`).
4. Distance as the golfer's own measured averages, and the gap between clubs as a range. Predicted carry in the details, if anywhere.

**What may be claimed.** The odds hold in simulation: where v4 is at least 65% sure it says 75%, and 75% are helped. On real club changes the evidence is thin (`docs/video_results.md`): guesses made before the second club was hit beat "no
difference" by almost nothing, and newer clubs went about 4 yd farther than any network expected. So: a second opinion on the shots that were hit, tested in simulation. Not a prediction, and not proven on real golfers.

**Before going public:** real golfers hitting both clubs, every shot kept, launch angle measured, the prediction written down first (item 5). Predicted distance stays an internal test, because real shots can prove it wrong.

## Smaller things

- **Advice a little too cautious.** v2 says 75% for changes to the same head that help 80% of the time.
- **Amateurs' iron gaps are about half the real ones** (`docs/design.md`, "Known gaps after Phase 1").
- **Men's driver spin axis varies 1.56 times as much as published** in v3's simulator; v2's was 1.47. No sourced cause found.
- **A second training seed** would show how much of any difference between networks is luck. Worth it only when two are close.
- **Sources still to open:** Betzler 2012 (closed, and largely covered by Jones 2019), and the Waikato thesis once its site is back.
- `configs/experiments/ranking.yaml` still names `cor_speed_share`, which v3 removed, so `scripts/rank_assumptions.py` needs a small fix first.

## Ideas to explore, not planned

Raised with the owner on 2026-12-31. The tool stays as it is: it compares one club with its possible replacements, and going from a swing to a full bag was judged too complicated for now.

- **Suggesting a club from shots with the current one.** Try many lofts, lengths and shafts with the network as it is and name the two or three most worth hitting, or none. The best of
  many looks better than it is, so its odds would need their own calibration. Drivers first: with irons, a search would lean toward stronger lofts under the distance credit (A-141).
- **Gapping.** Each club is judged alone; nothing charges an iron for overlapping its neighbor. A target carry typed in by the golfer would be simple, but the owner finds such targets
  too subjective. Scoring the whole set over the distances a golfer faces would avoid them, but needs every club's carry and a source for those distances.
