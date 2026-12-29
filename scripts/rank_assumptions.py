"""Rank assumptions by how far they move true carry gaps and the best club.

    uv run python scripts/rank_assumptions.py                 # print; writes runs/ranking/report.md
    uv run python scripts/rank_assumptions.py --golfers 500   # quicker

Each assumption in configs/experiments/ranking.yaml is moved from the low end of its evidence-based
range to the high end, in the simulator as it stands, with everything else and every random draw
held fixed. For simulated golfers hitting club A and three candidates it reports

- gap: how far the true carry gap (candidate minus club A) moves, as the mean and the root mean
  square over golfers and candidates, in yards;
- best: the share of golfers whose best club (highest expected strokes gained) is a different one.

An assumption is applied in one of a few ways (`how`):

- adaptation: the population mean of a per-golfer response coefficient (every golfer shifts);
- adaptation_sd: the spread of that coefficient between golfers, as a multiple of today's;
- candidate: a property of the candidates' head or shaft that club A does not share, as a change
  from club A's (another head, another generation). A driver's bulge follows its inertia, as a
  designer would match it;
- impact: a constant of configs/physics/impact.yaml, for every club;
- effect_sd: what no spec explains about another head (configs/prior/club_effects.yaml), as a
  multiple of today's sd;
- golfer_sd: a golfer's shot-to-shot scatter in a channel, as a multiple;
- session_speed: a change in club speed during the session that the candidates get and club A does
  not (hit first, cold), as a log change. It moves the *observed* gap, not the true one, so its row
  says how wrong a gap read off the session would be.

Nothing here is fitted to anything; it only measures sensitivity. It reads no test data.

It was run on the simulator before the changes it ranked (docs/simulator_ranking.md). Assumptions
whose parameter has since been replaced are skipped.
"""

import argparse
import dataclasses
from dataclasses import replace
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_yaml
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.sim.club import EFFECTS, ClubSpec
from golfpfn.sim.delivery import deliver
from golfpfn.sim.golfer import SHOT_CHANNELS, Golfers
from golfpfn.sim.impact import impact
from golfpfn.sim.pipeline import _per_shot
from golfpfn.tasks.generator import Experiment, Generator, Tier
from golfpfn.units import YARD, to_si

CONFIG = CONFIG_DIR / "experiments" / "ranking.yaml"


@dataclasses.dataclass(frozen=True)
class Setting:
    """One end of one assumption's range."""

    how: str
    target: str
    value: float  # SI, or a plain multiple


def outcomes(
    gen: Generator,
    golfers: Golfers,
    slot: str,
    clubs: list[ClubSpec],
    setting: Setting | None,
    shots: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean carry (m, c) and expected strokes gained (m, c), the same draws for every club."""
    sim = gen.sim
    reference = sim.catalogue[slot]
    params = sim.impact_params
    how, target, value = (setting.how, setting.target, setting.value) if setting else ("", "", 0.0)

    if how == "adaptation":
        spec = sim.population.adaptation[target]
        shift = value - spec.spec.mean * spec.to_si
        golfers = replace(
            golfers, adaptation=golfers.adaptation | {target: golfers.adaptation[target] + shift}
        )
    elif how == "adaptation_sd":
        spec = sim.population.adaptation[target]
        mean = spec.spec.mean * spec.to_si
        scaled = mean + value * (golfers.adaptation[target] - mean)
        golfers = replace(golfers, adaptation=golfers.adaptation | {target: scaled})
    elif how == "golfer_sd":
        scale = torch.ones(len(SHOT_CHANNELS), dtype=torch.float64)
        scale[SHOT_CHANNELS.index(target)] = value
        golfers = replace(golfers, shot_sd=golfers.shot_sd * scale)
    elif how == "impact":
        params = replace(params, **{target: value})

    out = []
    for j, club in enumerate(clubs):
        candidate = j > 0
        p = params
        if candidate and how == "candidate":
            before = getattr(club, target)
            club = club.with_(**{target: before + value})
            if target == "moi_vertical":
                bulge = club.face_curvature_h * before / (before + value)
                club = club.with_(face_curvature_h=bulge)
        if candidate and how == "effect_sd":
            name = f"effect_{target}"
            club = club.with_(**{name: getattr(club, name) * value})
        g = make_generator(seed, 1)
        d = deliver(golfers, club, reference, sim.catalogue["7i"], shots, g)
        if candidate and how == "session_speed":
            d = replace(d, club_speed=d.club_speed * torch.exp(torch.tensor(value)))
        f = sim.fly(impact(d, _per_shot(club, golfers.n), p))
        out.append(torch.stack([f.carry, f.total, f.total_lateral], -1))
    shot = torch.stack(out, 1)  # (m, c, shots, 3)
    mean = torch.zeros(*shot.shape[:2], 4, dtype=torch.float64)
    mean[..., 1], mean[..., 3] = shot[..., 1].mean(-1), shot[..., 2].mean(-1)
    if slot == "driver":
        hole = gen.holes.driver_multiple[1] * mean[:, 0, 1]
        pin = torch.full_like(mean[..., 1], torch.nan)
    else:
        hole, pin = torch.full_like(mean[:, 0, 1], torch.nan), mean[..., 1]
    sg = gen.score(slot, shot[..., 1], shot[..., 2], mean, hole, pin)
    return shot[..., 0].mean(-1), sg.mean(-1)


def session(gen: Generator, slot: str, m: int, seed: int) -> tuple[Golfers, list[ClubSpec]]:
    """m golfers, their club A and three candidates, as a training session draws them."""
    g = make_generator(seed, 0)
    kind = "driver" if slot == "driver" else "iron"
    golfers = gen.sim.population.sample(m, g)
    club_a = gen.perturb(gen.sim.catalogue[slot], m, gen.perturb.p_club_a, g)
    others = [gen.perturb(club_a, m, gen.perturb.p_candidate, g) for _ in range(3)]
    other_head = torch.rand(m, 3, generator=g) >= gen.knowledge.same_head
    others = [gen.effects.apply(c, other_head[:, j], kind, g) for j, c in enumerate(others)]
    for name in EFFECTS:  # every candidate gets a draw, so that `effect_sd` has something to scale
        assert all(getattr(c, f"effect_{name}").shape == (m,) for c in others)
    return golfers, [club_a, *others]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golfers", type=int, default=1500)
    parser.add_argument("--shots", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20281228)
    args = parser.parse_args()
    raw = load_yaml(CONFIG)
    exp = Experiment.load(Path(raw["experiment"]))
    gen = Generator.build(exp, Tier.load(exp.tier))

    rows = []
    for slot in raw["slots"]:
        golfers, clubs = session(gen, slot, args.golfers, args.seed)
        for name, a in raw["assumptions"].items():
            if slot not in a.get("slots", raw["slots"]):
                continue
            gone = a["how"].startswith("adaptation") and (
                a["target"] not in gen.sim.population.adaptation
            )
            if gone or (a["how"] == "candidate" and not hasattr(clubs[0], a["target"])):
                print(f"{name}: {a['target']} is no longer a parameter; skipped")
                continue
            unit = to_si(a["unit"])
            ends = [
                outcomes(gen, golfers, slot, clubs,
                         Setting(a["how"], a["target"], a[end] * unit), args.shots, args.seed)
                for end in ("low", "high")
            ]  # fmt: skip
            (carry_lo, sg_lo), (carry_hi, sg_hi) = ends
            gap_lo, gap_hi = (c[:, 1:] - c[:, :1] for c in (carry_lo, carry_hi))
            moved = (gap_hi - gap_lo) / YARD
            best = (sg_lo.argmax(1) != sg_hi.argmax(1)).double().mean()
            rows.append((name, slot, a["section"], f"{a['low']:g} to {a['high']:g} {a['unit']}",
                         a["confidence"], float(moved.mean()), float(moved.pow(2).mean().sqrt()),
                         float(best)))  # fmt: skip
            print(f"{name:34s} {slot:6s} gap {rows[-1][5]:+6.2f} mean {rows[-1][6]:5.2f} rms yd  "
                  f"best club changes {rows[-1][7]:.1%}", flush=True)  # fmt: skip

    rows.sort(key=lambda r: -r[6])
    lines = [
        "# Assumptions ranked by effect on true carry gaps",
        "",
        f"{args.golfers} simulated golfers per club, {args.shots} shots a club, seed {args.seed}; "
        "`scripts/rank_assumptions.py`. Each assumption moved from the low to the high end of its "
        "range, all else fixed.",
        "",
        "| Assumption | Club | Section | Range | Confidence | Gap moves, mean yd | rms yd "
        "| Best club changes |",
        "|---|---|---|---|---|---|---|---|",
        *(f"| {n} | {s} | {sec} | {rng} | {conf} | {mean:+.2f} | {rms:.2f} | {best:.1%} |"
          for n, s, sec, rng, conf, mean, rms, best in rows),
    ]  # fmt: skip
    out = RUNS / "ranking"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
