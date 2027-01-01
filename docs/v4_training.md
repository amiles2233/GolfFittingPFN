# The next full training: v4

Trained 2026-12-31. Marks: `configs/experiments/v4_marks.yaml`, committed first (`88bd778`).

**Since then, the same day:** pass marks gave way to a head to head against v2, which v4 wins (`docs/head_to_head.md`). Installing it is the owner's decision.

**Verdict by its marks: not installed; v2 stays.** v4 picks clubs better when several are hit and passes every check on real shots that has a mark, but it missed 3 of
its 69 marks in simulation. Results are at the end; the plan before them is as written before the training.

## What changes from v3

| | v3 | v4 | Why |
|---|---|---|---|
| Loss | single shots | also the differences between a golfer's clubs | `docs/several_clubs.md` |
| Steps | 100,000 | 200,000 | same |
| Irons | earn nothing for distance | 0.06 strokes per 10 yd (A-141) | the owner's decision |
| Simulator, network size, sessions | | unchanged | |

Three changes at once, so a difference from v2 or v3 cannot be put down to one of them. The first two were tested apart on simplified golfers; the
credit was not.

**Speed.** The extra shots the new loss needs would have made this a 24-hour run. Simulating 1,024 golfers at a time and cutting them into batches of 64
(`batch_tasks`) is 3.4 times faster, and the golfers are independent either way.

**During training** the log now shows how good the club picks are on several-club sessions ("picks", the share of the best possible gain), because the
overall loss hides it.

## How it is judged

Against v2, the network in use. The older networks were never taught the iron credit, so it is added to their picks from their own predicted distances;
otherwise the new one would win for being asked its own question. On v2's simulator, which has no credit, it is taken off the new network's picks.

- **Several clubs hit** (6,144 golfers): v4's picks at least 0.001 strokes a shot better than v2's, and better on v2's simulator too.
- **Everything else no worse:** picks over all kinds of session, carry error within 1% of v2's, and v3's marks for ranges, advice and cold starts.
- **Real shots,** once, at the end, by hand.

## A known risk

**v4 may beat v2 in simulation and still not be fit to install.** Simulator v3 expects too many disastrous drives: its network predicted real golfers' average
drive 7.9 yd short (v2: 2.5). The simulator has not changed, so v4 is likely to do the same, and the mark (5 yd) would then keep it out. Fixing it first means finding
a source for how often golfers of each handicap badly mishit (`docs/next_steps.md`, item 3).

## Running it

`scripts/v4_sets.sh` makes the simulated golfers. `scripts/v4_tonight.sh` does the rest in order: training, no-context baseline, calibrations, gate, checks. It does not
install the network or touch real data.

```bash
nohup caffeinate -i zsh scripts/v4_tonight.sh > runs/logs/v4_tonight.out 2>&1 &
```

Then `runs/v4_gate/report.md`, and by hand `scripts/real_same_club.py` and `scripts/public_data.py` with the `v4_` configs.

## Results

`runs/v4_tier_f_train/best.pt`: 200,000 steps in 7.1 h, every step of the script exit 0. Calibrations in `artifacts/v4_tier_f_train/`. Gate:
`runs/v4_gate/report.md`, 66 of 69 marks.

### Failed

1. **Picks over all kinds of session are level with v2's, not better.** 41% of the best gain against 40%, difference -2.2 to +3.4 points; the lower end had to be above 0.
2. **Several clubs hit, on v2's simulator: too close to call.** Regret lower by 0.0007 strokes a shot (-0.0002 to +0.0016); the interval had to be above 0.
3. **Carry ranges on Phase 8's kind of session hold 82.3% of shots; the limit is 82%.** Slightly too wide. v3 missed the same mark at 82.1%.

### Passed

- **Several clubs hit, on its own simulator:** regret 0.0257 against v2's 0.0280, lower by 0.0024 (0.0013 to 0.0035); the mark was 0.001.
- Carry error 0.1% above v2's (limit 1%), advice within 5 points of the truth, and every other range, device and cold-start mark.

### Did the recipe work?

Yes, but by less than on simplified golfers. v4 against v3 is the closest comparison, because both learned from the same simulator (the iron credit differs
too). Looked at after the verdict; 6,144 golfers a set, every candidate hit. Regret, strokes a shot:

| Sessions from | v2 | v3 | v4 | v4 better than v3 by | v4 better than v2 by |
|---|---|---|---|---|---|
| v4's (v3's simulator, irons credited) | 0.0280 | 0.0273 | 0.0257 | 0.0017 (0.0006 to 0.0028) | 0.0024 (0.0013 to 0.0035) |
| v3's, no credit | 0.0235 | 0.0233 | 0.0206 | 0.0028 (0.0019 to 0.0036) | 0.0029 (0.0020 to 0.0039) |
| v2's, no credit | 0.0218 | 0.0226 | 0.0211 | 0.0015 (0.0006 to 0.0024) | 0.0007 (-0.0002 to 0.0016) |

- v4 beats v3 on all three, and without the credit too, so the credit is not what it wins by.
- The recipe cut regret by 6 to 12% here, against 37% on simplified golfers (0.0145 to 0.0092). There is no exact answer on the full simulator, so how much is still
  missing is not known.
- Against v2, much of the gain goes when the sessions come from v2's simulator. Part of what v4 wins is its simulator's own assumptions.

### Real shots, scored once

| Check | v2 | v3 | v4 | Mark |
|---|---|---|---|---|
| Owner's sessions, 64 shots, carry CRPS | 13.44 yd | 13.42 | 13.26 | at most 13.74: pass |
| CaddieSet from 5 swings, carry CRPS | 11.9 yd | 12.1 | 12.0 | at most 12.2: pass |
| CaddieSet drivers from 15 swings: predicted minus real mean carry | -2.5 yd | -7.9 | -2.9 | within 5: pass |
| Old clubs against new (videos), true gap inside the 80% range | 5 of 10 | 3 | **2** | reported |
| Clubs of similar age (videos) | 5 of 5 | 5 | 5 | reported |

- **The driver check was expected to fail and passed.** The prediction above was wrong. The flaw behind it is smaller, not gone: v4 gives CaddieSet's
  drives a 6.0% chance of falling under 70% of the golfer's usual carry (v3 7.1%, v2 3.6%), and 1.1% do. Why the average came right is not known.
- **The old-against-new videos are the worst yet.** v4 expects +3.2 yd on average where the videos show +13.5, as v3 did, and its ranges would need to be 2.2 times as
  wide. Ten videos picked for big gaps cannot rank networks, but they do not favor v4.
- None of these real checks tests whether the picks are better.

### What next

Keep the recipe, not this network. It beat v3 on every simulator, so the next training should use it, but after the simulator changes in `docs/next_steps.md` (items 3 and
4), not by training longer on this one. One training seed only.

**Corrected the same day** (`docs/bad_shots.md`): "disastrous drives" are not too common in the simulator. Measured tee shots on real courses show at least as many, and CaddieSet may have
left them out. What the next training needs is sessions with the bad shots deleted, not fewer bad shots.
