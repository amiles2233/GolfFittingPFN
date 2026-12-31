"""Several clubs hit: the network against the exact posterior and simple rules, on Tier S.

Marks: configs/experiments/several_clubs_marks.yaml. First fit the two exact sets with
scripts/fit_reference.py and make the other two with scripts/generate_tasks.py. Then:

uv run python scripts/several_clubs.py exact    # values the posterior draws, once per exact set
uv run python scripts/several_clubs.py score    # the network, the rules, any changes trained so far
uv run python scripts/several_clubs.py detail   # where the gap lies; looked at after the verdict

`score` prints and writes runs/several_clubs/report.md.
"""

import argparse
import multiprocessing as mp
from pathlib import Path

import torch

from golfpfn.config import load_yaml
from golfpfn.eval.report import expected_sg
from golfpfn.eval.scores import coverage, crps_bars, pit
from golfpfn.eval.several import Linear, ShrunkAverages, exact_sg, interval, posterior_gap
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.tasks.generator import Generator
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.units import YARD

EXPERIMENTS = Path("configs/experiments")
MARKS = EXPERIMENTS / "several_clubs_marks.yaml"
MARKED = ("carry", "lateral", "sg")


def folder(name: str) -> Path:
    return RUNS / f"{name}-seed{load_yaml(EXPERIMENTS / f'{name}.yaml')['seed']}"


def _value(args: tuple) -> torch.Tensor:
    name, tasks, shots, seed = args
    torch.set_num_threads(1)
    gen = Generator.load(EXPERIMENTS / f"{name}.yaml")
    run = folder(name)
    saved = torch.load(run / "reference.pt", weights_only=False)["results"]
    batch = TaskBatch.load(run / "tasks.pt")
    out = []
    for i in tasks:
        latent = torch.from_numpy(saved["latent_thin"][i])
        out.append(exact_sg(gen, latent, batch.query[saved["task"][i]], shots, (seed, 1, i)))
    return torch.stack(out)


def exact(st: dict, workers: int) -> None:
    for name in [v for k, v in st["sets"].items() if k.endswith("exact")]:
        saved = torch.load(folder(name) / "reference.pt", weights_only=False)["results"]
        n = len(saved["task"])
        blocks = [range(i, min(i + 8, n)) for i in range(0, n, 8)]
        jobs = [(name, b, st["exact"]["shots"], st["seed"]) for b in blocks]
        with mp.get_context("spawn").Pool(workers) as pool:
            draws = torch.cat(pool.map(_value, jobs, chunksize=1))
        torch.save(draws, folder(name) / "exact_sg.pt")
        print(
            f"{name}: {tuple(draws.shape)}; R-hat at most {saved['max_rhat'].max():.3f}, "
            f"{(saved['max_rhat'] > 1.02).sum()} above 1.02; "
            f"{saved['divergences'].sum()} divergences"
        )


def predictions(model: Trained, batch: TaskBatch) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Expected strokes gained (n, c); carry CRPS (yd) and 80% coverage of changed candidates."""
    logits = model.logits(batch).float().cpu()
    n, c, q, _ = batch.targets.shape

    def flat(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = batch.targets[:, 1:, :, t].reshape(n * (c - 1), q)
        return logits[:, 1:, t].reshape(n * (c - 1), -1), y

    u = torch.rand(n * (c - 1), q, generator=make_generator(0, 5), dtype=torch.float64)
    cover = {}
    for name in MARKED:
        t = TARGETS.index(name)
        cover[name] = coverage(pit(model.bars[t], *flat(t), u), (0.8,))[0.8]
    carry = TARGETS.index("carry")
    crps = float(crps_bars(model.bars[carry], *flat(carry)).mean()) / YARD
    return expected_sg(model, logits), crps, cover


def score(st: dict, change_checkpoint: str) -> None:
    marks, limit = st["marks"], st["exact"]["limit"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    networks = {"network": Trained.load(RUNS / st["network"], device)}
    for label, run in (st["changes"] | st["follow_ups"]).items():
        if (path := RUNS / run / "last.pt").exists():  # written when training ends
            networks[label] = Trained.load(path.with_name(change_checkpoint), device)
    many = load_run(folder(st["sets"]["several clubs, many"]))
    fitting = load_run(folder(st["sets"]["rules"]))
    holes = Generator.load(EXPERIMENTS / f"{st['sets']['rules']}.yaml").holes
    averages = ShrunkAverages.fit(fitting, holes)
    rules = {"rule: shrunk averages": averages, "rule: linear": Linear.fit(fitting, averages)}

    lines = ["# Several clubs hit", "", f"Rule constants: {averages.noise}", ""]
    # Many golfers, against the simulated truth.
    truth, rows = many.true_sg, torch.arange(many.n)
    best = truth.max(-1).values
    values, extra = {"keep club A": torch.zeros_like(truth)}, {}
    for name, model in networks.items():
        values[name], crps, cover = predictions(model, many)
        extra[name] = (crps, cover)
    values |= {name: rule(many) for name, rule in rules.items()}
    regret = {k: best - truth[rows, v.argmax(-1)] for k, v in values.items()}
    lines += [f"## {many.n:,} golfers, every candidate hit, simulated truth", "",
              "| Picked by | Regret | Share of best gain | Network's regret minus its (95%) | "
              "Correlation with true gain | Carry CRPS, yd | 80% coverage, carry / lateral / "
              "strokes |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    gain = (truth[:, 1:] - truth[:, :1]).flatten()
    for name, r in regret.items():
        m, low, high = interval(regret["network"] - r)
        shown = (values[name][:, 1:] - values[name][:, :1]).flatten()
        corr = float(torch.corrcoef(torch.stack([gain, shown]))[0, 1]) if shown.std() > 0 else 0.0
        crps, cover = extra.get(name, (None, None))
        tail = f"{crps:.3f} | " + " / ".join(f"{v:.3f}" for v in cover.values()) if cover else " | "
        captured = 1 - float(r.mean() / regret["keep club A"].mean())
        lines.append(f"| {name} | {float(r.mean()):.4f} | {captured:.0%} | {m:+.4f} ({low:+.4f} to "
                     f"{high:+.4f}) | {corr:.2f} | {tail} |")  # fmt: skip

    # Against the exact posterior.
    for title, name in [(k, v) for k, v in st["sets"].items() if k.endswith("exact")]:
        run = folder(name)
        if not (run / "exact_sg.pt").exists():
            lines += ["", f"{title}: not ready."]
            continue
        saved = torch.load(run / "reference.pt", weights_only=False)["results"]
        batch = TaskBatch.load(run / "tasks.pt")[saved["task"]]
        draws = torch.load(run / "exact_sg.pt")
        rows, own = torch.arange(batch.n), draws.mean(1).argmax(-1)
        oracle = (batch.true_sg.max(-1).values - batch.true_sg[:, 0]).mean()
        lines += ["", f"## {title}: {batch.n} golfers", "",
                  "| Picked by | Gap to the exact posterior, each golfer at most "
                  f"{limit:g} (95%) | Unlimited (95%) | In the simulated truth (95%) | "
                  "Share of best gain | Verdict |", "|---|---|---|---|---|---|"]  # fmt: skip
        picks = {k: predictions(m, batch)[0].argmax(-1) for k, m in networks.items()}
        if title.startswith("several"):
            picks |= {k: rule(batch).argmax(-1) for k, rule in rules.items()}
        picks |= {"keep club A": torch.zeros(batch.n).long(), "exact posterior": own}
        for k, pick in picks.items():
            gap = posterior_gap(draws, pick, make_generator(st["seed"], 2))
            real = batch.true_sg[rows, own] - batch.true_sg[rows, pick]
            gained = float((batch.true_sg[rows, pick] - batch.true_sg[:, 0]).mean() / oracle)
            m, low, high = interval(gap.clamp(-limit, limit))
            verdict = ""
            if k in networks:
                verdict = "undecided"
                verdict = "real" if low > marks["gap_confirmed"] else verdict
                verdict = "closed" if high < marks["gap_settled"] else verdict
            cells = [f"{a:+.4f} ({b:+.4f} to {c:+.4f})" for a, b, c in
                     ((m, low, high), interval(gap), interval(real))]  # fmt: skip
            lines.append(f"| {k} | " + " | ".join(cells) + f" | {gained:.0%} | {verdict} |")
    text = "\n".join(lines)
    out = RUNS / "several_clubs"
    out.mkdir(exist_ok=True)
    (out / "report.md").write_text(text + "\n")
    print(text)


def detail(st: dict, change_checkpoint: str) -> None:
    """The gap on the several-club golfers by sampler quality and number of shots, and how far each
    picker's differences between clubs follow the exact ones. No marks: it looks for causes."""
    limit, run = st["exact"]["limit"], folder(st["sets"]["several clubs, exact"])
    networks = {"network": Trained.load(RUNS / st["network"], "cpu")}
    for label, name in (st["changes"] | st["follow_ups"]).items():
        if (path := RUNS / name / "last.pt").exists():
            networks[label] = Trained.load(path.with_name(change_checkpoint), "cpu")
    fitting = load_run(folder(st["sets"]["rules"]))
    holes = Generator.load(EXPERIMENTS / f"{st['sets']['rules']}.yaml").holes
    saved = torch.load(run / "reference.pt", weights_only=False)["results"]
    batch = TaskBatch.load(run / "tasks.pt")[saved["task"]]
    draws = torch.load(run / "exact_sg.pt")
    values = {k: predictions(m, batch)[0] for k, m in networks.items()}
    values["rule: linear"] = Linear.fit(fitting, ShrunkAverages.fit(fitting, holes))(batch)
    clean = torch.as_tensor((saved["divergences"] == 0) & (saved["max_rhat"] <= 1.01))
    shots = batch.context_mask.sum(1)
    few = shots <= shots.median()
    groups = {"all": few | ~few, "clean sampling": clean, "fewer shots": few, "more shots": ~few}
    exact_mean = draws.mean(1).double()
    centered = exact_mean - exact_mean.mean(1, keepdim=True)
    print(f"Median shots {int(shots.median())}")
    for name, v in values.items():
        gap = posterior_gap(draws, v.argmax(-1), make_generator(st["seed"], 2)).clamp(-limit, limit)
        print(name)
        for group, rows in groups.items():
            m, low, high = interval(gap[rows])
            print(f"  {group}, {int(rows.sum())}: {m:+.4f} ({low:+.4f} to {high:+.4f})")
        mine = v.double() - v.double().mean(1, keepdim=True)
        both = (mine * centered).sum()
        r = float(both / ((mine**2).sum() * (centered**2).sum()).sqrt())
        slope = float(both / (centered**2).sum())
        print(f"  differences between clubs: correlation with exact {r:.2f}, slope {slope:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["exact", "score", "detail"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint", default="best.pt", help="of the changed networks")
    args = parser.parse_args()
    st = load_yaml(MARKS)
    if args.step == "exact":
        exact(st, args.workers)
    elif args.step == "score":
        score(st, args.checkpoint)
    else:
        detail(st, args.checkpoint)


if __name__ == "__main__":
    main()
