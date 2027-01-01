"""Fit what the one-page report adds to the advice (src/golfpfn/behind.py), and test it.

Which of two clubs is straighter, which gives fewer bad shots, and how likely 20 shots with each are
to settle which is better. Fitted on the `fit` set's golfers, tested on those of `run`. Prints and
writes report.md to runs/<config>-seed<seed>/. With --write, saves the calibrations. Generate both
sets first:

uv run python scripts/generate_tasks.py configs/experiments/report_fit.yaml
uv run python scripts/generate_tasks.py configs/experiments/report_fresh.yaml
uv run python scripts/fit_report.py configs/experiments/v4_report.yaml --write
"""

import argparse
import dataclasses
from pathlib import Path

import torch
from fit_advice import table

from golfpfn.behind import (
    BEHIND,
    FULL,
    QUANTITIES,
    Behind,
    Settle,
    against,
    of_shots,
    predicted,
    sized,
)
from golfpfn.config import load_yaml
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    CLUB_TESTS,
    DRIVER,
    Calibration,
    ClubTests,
    Scale,
    evenly,
    features,
    of,
    predicted_gain,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.tasks.club_tests import club_tests, swapped
from golfpfn.tasks.encoding import MAX_CLUBS, decode_clubs, decode_context
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch


def keep(batch: TaskBatch, shots: torch.Tensor) -> TaskBatch:
    """Each session's first shots with each club, `shots` (n, MAX_CLUBS) of them."""
    club = decode_context(batch.context)["club"]
    mask = torch.zeros_like(batch.context_mask)
    for c in range(MAX_CLUBS):
        on = batch.context_mask & (club == c)
        mask |= on & (on.cumsum(1) <= shots[:, c : c + 1])
    return dataclasses.replace(batch, context_mask=mask)


def two(batch: TaskBatch) -> TaskBatch:
    """The golfer's own club and the first candidate asked about; the third stays in the session."""
    return dataclasses.replace(
        batch, query=batch.query[:, :2], targets=batch.targets[:, :2],
        true_sg=batch.true_sg[:, :2],
    )  # fmt: skip


def ask(model: Trained, b: TaskBatch, query: torch.Tensor, context: torch.Tensor) -> dict:
    logits = model.logits({"context": context, "context_mask": b.context_mask, "query": query})
    gain = predicted_gain(model, logits)
    x, _ = features(context, b.context_mask, query, gain)
    return {"x": x[:, 0], "gain": gain[:, 0],
            **{k: v[:, 0] for k, v in against(predicted(model, logits)).items()}}  # fmt: skip


def both_ways(model: Trained, b: TaskBatch, test: bool) -> dict:
    """Features and prediction for the gain and each quantity, as the tool gets them."""
    there = ask(model, b, b.query, b.context)
    if not test:
        return {k: (there["x"] if k == "gain" else sized(there["x"], there[k]), there[k])
                for k in ("gain", *QUANTITIES)}  # fmt: skip
    context, query = swapped(b.context, b.context_mask, b.query)
    back = ask(model, b, query, context)
    return {k: evenly(there["x"], there[k], back["x"], back[k]) for k in ("gain", *QUANTITIES)}


def sessions(batch: TaskBatch, st: dict, test: bool, g: torch.Generator) -> tuple:
    """The batch cut short, and the same with FULL shots of the two clubs asked about alone; and
    how many shots there were with each of the two (n, 2)."""
    low, high = st["shots"]
    n = torch.randint(low, high + 1, (batch.n, MAX_CLUBS), generator=g)
    full = torch.full_like(n, FULL)
    if test:  # the pair is drawn inside, alike for both: cut afterwards, by the clubs asked about
        state = g.get_state()
        whole = club_tests(batch, True, 0.0, g)
        g.set_state(state)
        now = club_tests(batch, True, st["p_third"], g)
    else:
        whole, now = two(batch), two(batch)
    asked = decode_clubs(now.query)["club"]
    keep_rows = torch.arange(now.n)
    n, full = n[: now.n], full[: now.n]
    third = torch.randint(1, st["third"] + 1, (now.n, MAX_CLUBS), generator=g)
    third *= torch.rand(now.n, 1, generator=g) < (1.0 if test else st["p_third"])
    is_asked = torch.zeros(now.n, MAX_CLUBS, dtype=torch.bool)
    is_asked[keep_rows[:, None], asked] = True
    short = torch.where(is_asked, n, third)
    bare = torch.where(is_asked, full, 0)
    return keep(now, short), keep(whole, bare), n.gather(1, asked), is_asked


def truth(b: TaskBatch) -> dict:
    t = b.targets.double()
    carry, side = t[..., TARGETS.index("carry")], t[..., TARGETS.index("lateral")]
    true = {k: v[:, 0] for k, v in against(of_shots(carry, side)).items()}
    return true | {"gain": (b.true_sg[:, 1] - b.true_sg[:, 0]).double()}


def collect(model: Trained, batch: TaskBatch, st: dict, test: bool, odds: Calibration,
            draw: int) -> dict:  # fmt: skip
    g = make_generator(st["seed"], int(test), draw)
    now, whole, n, asked = sessions(batch, st, test, g)
    got, true = both_ways(model, now, test), truth(now)
    settle, count = got, n
    if not test:  # some candidates nobody has hit yet
        none = n.clone()
        none[:, 1] *= torch.rand(now.n, generator=g) >= st["p_unhit"]
        per_club = torch.zeros(now.n, MAX_CLUBS, dtype=torch.long)
        per_club.scatter_(1, decode_clubs(now.query)["club"], none)
        settle, count = both_ways(model, keep(now, per_club), test), none
    later = both_ways(model, whole, test)
    out = {"n": n, "count": count, "driver": got["gain"][0][:, DRIVER] > 0.5}
    for k in QUANTITIES:
        out[f"x_{k}"], out[k], out[f"true_{k}"] = *got[k], true[k]
    out["now"], out["later"] = (odds.chance(*v["gain"]) for v in (settle, later))
    fine = out["width"].isfinite() & out["true_width"].isfinite()  # not one who tops every shot
    return {k: v[fine] for k, v in out.items()}


def judged(d: dict, cal: dict[str, Calibration], scale: Scale) -> list[str]:
    rows = []
    for k in QUANTITIES:
        less = 1 - cal[k].chance(d[f"x_{k}"], d[k])
        low, high = cal[k].interval(d[f"x_{k}"], d[k])
        true = d[f"true_{k}"]
        few = d["n"].min(1).values < 8
        for name, m in (("drivers, fewer than 8 shots with either", d["driver"] & few),
                        ("drivers, 8 or more", d["driver"] & ~few),
                        ("irons, fewer than 8", ~d["driver"] & few),
                        ("irons, 8 or more", ~d["driver"] & ~few)):  # fmt: skip
            said = m & ((less >= scale.leans) | (less <= 1 - scale.leans)) & (true != 0)
            right = ((less > 0.5) == (true < 0))[said].double()
            inside = ((true >= low) & (true <= high))[m].double()
            rows.append([
                {"width": "straighter", "bad": "fewer bad shots"}[k], name, str(int(m.sum())),
                f"{float(said.sum() / m.sum()):.0%}",
                f"{float(torch.maximum(less, 1 - less)[said].mean()):.0%} / "
                f"{float(right.mean()):.0%}", f"{float(inside.mean()):.0%}",
            ])  # fmt: skip
    return table(["Which club", "Golfers", "Comparisons", "Says which",
                  "Then: stated / right", "Held in the 80% range"], rows)  # fmt: skip


def settled(d: dict, settle: Settle, scale: Scale) -> list[str]:
    f = Settle.features(d["driver"], *d["count"].T)
    said = settle.clear(f, d["now"], scale.likely)
    clear = ((d["later"] >= scale.likely) | (d["later"] <= 1 - scale.likely)).double()
    sure = torch.maximum(d["now"], 1 - d["now"])
    few, unhit = d["count"].min(1).values < 8, d["count"][:, 1] == 0
    open_ = sure < scale.likely
    groups = {
        "toss-up (35 to 65%)": sure < scale.leans,
        "leaning (65 to 80%)": open_ & (sure >= scale.leans),
        "clear already": ~open_,
        "toss-up, drivers": (sure < scale.leans) & d["driver"],
        "toss-up, irons": (sure < scale.leans) & ~d["driver"],
        "leaning, drivers": open_ & (sure >= scale.leans) & d["driver"],
        "leaning, irons": open_ & (sure >= scale.leans) & ~d["driver"],
        "not clear, fewer than 8 shots with either": open_ & few & ~unhit,
        "not clear, 8 or more": open_ & ~few,
        "not clear, second club not hit": open_ & unhit,
    }
    rows = [[k, str(int(m.sum())), f"{float(said[m].mean()):.0%}", f"{float(clear[m].mean()):.0%}"]
            for k, m in groups.items() if m.sum() >= 30]  # fmt: skip
    for low, high in ((0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 1.01)):
        m = open_ & (said >= low) & (said < high)
        if m.sum() >= 30:
            shares = (f"{float(v[m].mean()):.0%}" for v in (said, clear))
            name = f"not clear, said {low:.0%} to {min(high, 1):.0%}"
            rows.append([name, str(int(m.sum())), *shares])
    return table(["Odds now", "Comparisons", f"Said to be clear after {FULL} each", "Were"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--write", action="store_true", help="save the calibrations")
    args = parser.parse_args()
    st = load_yaml(args.config)
    checkpoint, scale = RUNS / st["model"], Scale.load()
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    hashed = file_hash(checkpoint)
    odds = {False: Calibration.load(checkpoint, of(checkpoint, ARTIFACT)),
            True: ClubTests.load(checkpoint, of(checkpoint, CLUB_TESTS)).odds}  # fmt: skip
    fit, run = load_run(RUNS / st["fit"]), load_run(RUNS / st["run"])
    cals, settles = {}, {}
    lines = ["# What the one-page report adds", ""]
    for test, label in ((False, "Against the golfer's own club"), (True, "Club tests")):
        parts = [collect(model, fit, st, test, odds[test], i) for i in range(st["draws"])]
        d = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        cals[test] = {k: Calibration.fit(d[f"x_{k}"], d[k], d[f"true_{k}"], hashed)
                      for k in QUANTITIES}  # fmt: skip
        f = Settle.features(d["driver"], *d["count"].T)
        settles[test] = Settle.fit(f, d["now"], d["later"], odds[test].df)
        t = collect(model, run, st, test, odds[test], 100)
        lines += [f"## {label}", "", f"Fitted on {len(d['now'])} sessions of {fit.n} golfers, "
                  f"tested on {len(t['now'])} others.", "", *judged(t, cals[test], scale),
                  *settled(t, settles[test], scale)]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    out = start_run(f"{args.config.stem}-seed{st['seed']}", st, overwrite=True)
    (out / "report.md").write_text(text)
    if args.write:
        behind = Behind(cals[False], cals[True], settles[False], settles[True], hashed)
        behind.save(of(checkpoint, BEHIND))


if __name__ == "__main__":
    main()
