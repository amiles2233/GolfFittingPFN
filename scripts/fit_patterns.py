"""Measure how readings vary from shot to shot in the simulator, and check that on real shots.

The typical spreads and correlations fill in made-up swings when only averages are known
(src/golfpfn/averages.py). Two checks use the real sessions in git-ignored data/: do real golfers'
spreads and correlations look like these, and are a golfer's other shots predicted as well from an
average as from the shots behind it? Writes report.md to runs/<config>-seed<seed>/; with --write,
saves patterns.json with the calibrations of the network the config names. --no-real skips the
checks.

uv run python scripts/fit_patterns.py configs/experiments/patterns.yaml --write
"""

import argparse
import json
from pathlib import Path

import torch
from public_data import caddieset

from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import KINDS, Patterns, Settings, club_stats, made_up
from golfpfn.config import load_yaml
from golfpfn.eval.real import Group, groups
from golfpfn.eval.scores import coverage, crps_bars, pit
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import of
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, start_run
from golfpfn.sim.measurement import CHANNELS
from golfpfn.sim.pipeline import Simulator
from golfpfn.tasks.encoding import CLUB_FEATURES, decode_context, encode_context
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import to_si

UNITS = {"ball_speed": "mph", "club_speed": "mph", "carry": "yd", "lateral": "yd", "apex": "yd",
         "spin_rate": "rpm", "strike_toe": "mm", "strike_high": "mm"}  # fmt: skip
PAIRS = (
    ("ball_speed", "carry"),
    ("launch_angle", "spin_rate"),
    ("launch_angle", "carry"),
    ("azimuth", "lateral"),
    ("spin_axis", "lateral"),
    ("club_speed", "ball_speed"),
)
# CaddieSet has no launch angle or club speed: public_data.py works them out from other readings.
DERIVED = {"CaddieSet": ("launch_angle", "club_speed")}


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def spread_check(patterns: Patterns, real: dict[str, list[Group]], least: int) -> list[str]:
    """Median real spread over the simulator's typical one, and correlations side by side."""
    out = []
    for kind in KINDS:
        measured = {}
        for name, data in real.items():
            sds, scores, seen = [], [], []
            for x in data:
                if (x.slot == "driver") != (kind == "driver") or x.n < least:
                    continue
                d = decode_context(x.context)
                present = d["mask"].clone()
                for c in DERIVED.get(name, ()):
                    present[..., CHANNELS.index(c)] = False
                on = torch.ones(present.shape[:2], dtype=torch.bool)
                mean, sd, n = club_stats(d["values"], present, on)
                enough = (n >= least) & (sd > 0)
                sds.append(torch.where(enough, sd, torch.nan))
                use = present & enough[:, None]
                z = (d["values"] - mean[:, None]) / sd.nan_to_num(1.0).clamp(min=1e-12)[:, None]
                scores.append(torch.where(use, z, 0.0)[0])
                seen.append(use[0].double())
            if sds:
                measured[name] = torch.cat(sds), torch.cat(scores), torch.cat(seen)
        if not measured:
            continue
        head = ["Typical spread", "Simulator", *(f"{k} ({len(v[0])} clubs)"
                                                for k, v in measured.items())]  # fmt: skip
        rows = []
        for i, c in enumerate(CHANNELS):
            unit = UNITS.get(c, "deg")
            cells = [float(v[0][:, i].nanmedian()) / to_si(unit) for v in measured.values()]
            if any(x == x for x in cells):
                rows.append([f"{c} ({unit})", f"{patterns.sd[kind][i] / to_si(unit):.1f}",
                             *("-" if x != x else f"{x:.1f}" for x in cells)])  # fmt: skip
        out += [f"### {kind}", "", *table(head, rows)]
        rows = []
        for a, b in PAIRS:
            i, j = CHANNELS.index(a), CHANNELS.index(b)
            cells = []
            for _, z, seen in measured.values():
                both = (seen[:, i] * seen[:, j]) > 0
                zi, zj = z[both][:, i], z[both][:, j]
                cells.append(f"{float((zi * zj).mean() / (zi.std() * zj.std())):+.2f}"
                             if both.sum() > 10 else "-")  # fmt: skip
            rows.append([f"{a}, {b}", f"{patterns.correlation[kind][i][j]:+.2f}", *cells])
        out += table(["Correlation", *head[1:]], rows)
    return out


def same_club(
    patterns: Patterns, real: dict[str, list[Group]], model: Trained, st: dict, g: torch.Generator
) -> list[str]:
    """Carry of half of a club's real shots, predicted from the other half told in three ways."""
    settings, carry = Settings.load(), TARGETS.index("carry")
    bars, yard = model.bars[carry].to("cpu", torch.float64), to_si("yd")
    rows = []
    for name, data in real.items():
        scores = {"every shot": [], "average only": [], "average as one shot": []}
        inside = {k: [] for k in scores}
        used = [x for x in data if x.n >= st["min_shots"]]
        for x in used:
            d = decode_context(x.context)
            order = torch.stack([torch.randperm(x.n, generator=g) for _ in range(st["splits"])])
            told, held = order[:, : x.n // 2], order[:, x.n // 2 :]
            shots = x.context[0][told]
            y = x.outcomes[0, :, 0][held].double()
            values, present = d["values"][0][told], d["mask"][0][told]
            on = torch.ones(told.shape, dtype=torch.bool)
            mean, _, _ = club_stats(values, present, on)
            club = x.context[0, :1, : len(CLUB_FEATURES)].expand(len(told), -1)
            state = d["state"][0][told].amax(1)
            driver = torch.full((len(told),), x.slot == "driver")
            typical, factor = patterns.of(driver)

            def rows_of(v: torch.Tensor, club=club, state=state) -> torch.Tensor:
                n = v.shape[1]
                return encode_context(
                    club[:, None].expand(-1, n, -1), v, state[:, None].expand(-1, n, -1)
                )

            n = settings.assumed_shots
            count = torch.full((len(told),), n)
            versions = {
                "every shot": [shots],
                "average only": [rows_of(made_up(mean, typical, count, factor, n, g)[0])
                                 for _ in range(settings.sets)],
                "average as one shot": [rows_of(mean[:, None])],
            }  # fmt: skip
            for k, contexts in versions.items():
                p = torch.stack([
                    model.logits({"context": c, "query": club[:, None],
                                  "context_mask": torch.ones(c.shape[:2], dtype=torch.bool)})
                    [:, 0, carry].double().cpu().softmax(-1)
                    for c in contexts
                ]).mean(0).clamp(min=1e-30).log()  # fmt: skip
                u = torch.rand(y.shape, generator=g, dtype=torch.float64)
                scores[k].append(crps_bars(bars, p, y).flatten() / yard)
                inside[k].append(pit(bars, p, y, u).flatten())
        for k in scores:
            if used:
                rows.append([f"{name} ({len(used)} clubs)", k,
                             f"{float(torch.cat(scores[k]).mean()):.1f}",
                             f"{coverage(torch.cat(inside[k]))[0.8]:.0%}"])  # fmt: skip
    return table(["Real shots", "Told", "Error in carry (CRPS, yd)", "80% range holds"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--no-real", action="store_true")
    args = parser.parse_args()
    st = load_yaml(args.config)
    manifest = json.loads((RUNS / st["run"] / "manifest.json").read_text())
    patterns = Patterns.fit(load_run(RUNS / st["run"]), st["run"], manifest["physics_hash"],
                            st["least"])  # fmt: skip
    run = start_run(f"{args.config.stem}-seed{st['seed']}", {"kind": "patterns", **st},
                    overwrite=True)  # fmt: skip
    patterns.save(run / "patterns.json")
    if args.write:
        path = of(RUNS / st["model"], PATTERNS)
        path.parent.mkdir(exist_ok=True)
        patterns.save(path)
    lines = ["# Typical readings", "", f"Measured on {st['run']}.", ""]
    if not args.no_real:
        sim = Simulator.load(fast=True)
        sessions = read_sessions(
            st["golftec"]["notes"], HistoryMapping.load(st["golftec"]["mapping"])
        )
        public = load_yaml(st["public_data"])["same_club"]
        real = {
            "Owner's practice": groups(sessions, sim.catalogue, st["least"]),
            "CaddieSet": groups(caddieset(public, sim), sim.catalogue, st["least"]),
        }
        lines += ["## Against real shots", "", *spread_check(patterns, real, st["least"])]
        model = Trained.load(RUNS / st["model"])
        g = make_generator(st["seed"])
        lines += ["## Predicting a golfer's other shots", ""]
        lines += same_club(patterns, real, model, st["same_club"], g)
    text = "\n".join(lines)
    (run / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
