# Next steps

Written 2026-12-30, after simulator v3 and the switch to the v2 network. Ideas, not commitments. Each says why, the first thing to try,
and what would settle it. Evidence is in `docs/simulator_v3_results.md` unless another file is named.

## 1. Why the network leaves information unused when several clubs are hit

**Why first.** A fitting is several clubs hit side by side, and that is where the network falls furthest short. On simplified golfers with every
candidate hit, it gets 30% of the best gain and exact inference 58%; with only the golfer's own club hit, both get 44%. Two nights of better
simulator physics (v2 to v3) changed the network's predictions hardly at all, so this gap is the larger prize.

**What is not known.** The check is on 104 golfers looked at after the fact, on the simplified (Tier S) network, never on v2.

**First.**
- Repeat it on more golfers, with the group chosen beforehand and one golfer's weight limited in the marks.
- Fit a simple rule to the same sessions (each club's own average, shrunk). If it beats the network there, the shots hold the answer and the network
  misses it.
- Then change one thing at a time on Tier S, where a run takes 75 minutes: a larger network, longer training (the loss had nearly levelled
  off), more sessions with many clubs, and a loss that weighs the difference between clubs rather than each club's shots alone.

**Settled when** the network is within 0.002 strokes a shot of exact inference on several-club sessions.

## 2. Train on true walk-ins

**Why.** Every training session has a club that is the golfer's own. When nobody's club is current, the tool asks both ways and corrects for the head start
afterward (`docs/design.md`, "Club tests, head to head"). That works in simulation but is a patch, and all three clubs are then new to the golfer.

**First.** A session type with no current club, a flag that says so, and marks for "chance of being the best" written before training. Can share a
training run with items 3 and 4.

## 3. How often golfers hit a disaster

**Why.** v3 expects 6.9% of CaddieSet's drives to fall under 70% of the golfer's usual carry; 1.1% do. v2, now the default, expects 3.5%, and 5.3% of
their irons, where none did. The owner's shots show no such excess (7.8% real, 7.3% expected by v2).

**First.** Find a source for topped and badly mishit shots by handicap, and for how much golfers of one handicap differ. If rates differ a lot, some
golfers almost never do it, and a clean session should count for more. CaddieSet and the owner's sessions stay a check, never a target.

## 4. Topped shots that roll rightly

A ball that never leaves the ground feels no air drag, and most topped drives end behind the tee. Worth at most 0.004 strokes a drive, but
it is a plain error. Needs the ground and flight constants refitted, so do it with the next simulator change.

## 5. Real golfers changing clubs

**Why.** Nothing above can show that the advice is right for real people. The real evidence is fifteen video comparisons, picked by others, and same-club
shots.

- **The owner's two sets of irons in one session**, at least 10 full swings with each matching pair, alternating every few shots. The Phase 8 and v2
  networks now disagree about them, which makes it a sharper test. Their predictions are written down, outside this repository.
- Shot-level data from authors who have it: Loughborough, S. MacKenzie, Plugged In Golf. The owner's call, since it means writing to them.
- New videos with every shot shown, chosen by a rule written beforehand. The ten old-against-new ones have now been scored by three networks and are
  worn out as a test.

## 6. Decisions only the owner can make

- **Train with the irons' distance credit of 0.06 strokes per 10 yd.** Decided and built (A-141), but no network has learned it. Set
  `iron_credit: true` in the training experiment and in every set that evaluates or calibrates that network; training refuses to start if the
  experiment does not say. Older experiments leave it off, so older networks are judged as they were trained. Why it is worth doing: real scores put it at
  0.046 to 0.068, and consistency still counts for more (`docs/simulator_evidence.md`, section 9). It changes what the network is trained on, so it
  belongs in the next retraining, with its marks committed first.
- **Which failures matter.** Six of the ten old-against-new gaps would have to fall in range; no network has managed more than five.

## Smaller things

- **Advice a little too cautious.** v2 says 75% for changes to the same head that help 80% of the time.
- **Amateurs' iron gaps are about half the real ones** (`docs/design.md`, "Known gaps after Phase 1").
- **Men's driver spin axis varies 1.56 times as much as published** in v3's simulator; v2's was 1.47. No sourced cause found.
- **A second training seed** would show how much of any difference between networks is luck. Worth it only when two are close.
- **Sources still to open:** Betzler 2012 (closed, and largely covered by Jones 2019), and the Waikato thesis once its site is back.
- `configs/experiments/ranking.yaml` still names `cor_speed_share`, which v3 removed, so `scripts/rank_assumptions.py` needs a small fix first.
