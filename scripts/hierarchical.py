"""Simple hierarchical Bayesian models against the Phase 8 network, on the CatBoost comparison's
golfers and rules (configs/experiments/boosting_marks.yaml; the model is in
src/golfpfn/models/bayes/hierarchical.py). Versions: `hierarchical` reads carry and lateral,
`hierarchical_all` every channel, `hierarchical_all_6m` the same on 6.4M sessions,
`hierarchical_types` a mixture of such models with a better noise for a club's scatter
(configs/model/hierarchical.yaml).

uv run python scripts/hierarchical.py summaries   # the training sessions, summarized
uv run python scripts/hierarchical.py summaries --extend hierarchical_all_6m   # more of them
uv run python scripts/hierarchical.py fit hierarchical_all            # the population of golfers
uv run python scripts/hierarchical.py predict hierarchical_all tune   # then "new prior", ...
uv run --group boosting python scripts/boosting.py score
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from boosting import MARKS, TRAIN, extend_from, levels, picks

from golfpfn.config import load_yaml
from golfpfn.eval.regret import regret
from golfpfn.eval.report import SCALE
from golfpfn.eval.scores import crps_samples
from golfpfn.models.bayes.hierarchical import (
    OUTCOMES,
    Hierarchical,
    Scales,
    Sessions,
    Types,
    fit,
    noise_correlation,
    reading_correlation,
    standardized_shots,
)
from golfpfn.rng import make_generator
from golfpfn.runs import ROOT, RUNS, git_state, start_run
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import decode_context, unchanged
from golfpfn.tasks.generator import Generator
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.utility.holes import Holes

SUMMARIES = RUNS / "hierarchical_train"
KINDS = ("driver", "iron")
VERSIONS = ("hierarchical", "hierarchical_all", "hierarchical_all_6m", "hierarchical_types")

BUILD = ("pool", "channels", "rank", "own_noise")  # what a model is built from, besides scales

_GENERATOR: Generator | None = None


def _init(experiment: str) -> None:
    global _GENERATOR
    torch.set_num_threads(1)
    _GENERATOR = Generator.load(Path(experiment))


def _summary(args: tuple[int, str, bool]) -> None:
    shard, out, raw = args
    b = _GENERATOR.shard(shard)
    s = Sessions.from_batch(b, settings()["scatter_floor"])
    kept = {}
    if raw:
        d = decode_context(b.context)
        kept = {"y": b.targets[..., : len(OUTCOMES)].float(), "x": d["values"], "there": d["mask"],
                "club": torch.where(b.context_mask, d["club"], -1)}  # fmt: skip
    torch.save({"sessions": s.__dict__, **kept}, Path(out) / f"summary_{shard:04d}.pt")


def settings(version: str = "hierarchical") -> dict:
    st = load_yaml(ROOT / load_yaml(MARKS)[version]["settings"])
    return st | st.pop("versions")[version]


def summaries(args) -> None:
    """The first shards of CatBoost's training run, made again: its tables lack the scatter of a
    club that was hit but is not a candidate."""
    st, exp = settings(args.extend or "hierarchical"), Generator.load(TRAIN).experiment
    shards = st.get("fit_sessions", st["sessions"]) // exp.tasks_per_shard
    extend_from(RUNS / load_yaml(MARKS)["train"], exp.seed)  # stops if the simulator has changed
    if args.extend:
        run, first = SUMMARIES, len(list(SUMMARIES.glob("summary_*.pt")))
        same_summaries(run, st)
    else:
        run, first = start_run(SUMMARIES.name, {"kind": "session summaries",
                               "experiment": str(TRAIN), "seed": exp.seed, "shards": shards},
                               args.overwrite), 0  # fmt: skip
    t0 = time.perf_counter()
    jobs = [(i, str(run), i < st["raw_shards"]) for i in range(first, shards)]
    with mp.get_context("spawn").Pool(args.workers, _init, (str(TRAIN),)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_summary, jobs), 1):
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} files, {time.perf_counter() - t0:.0f} s", flush=True)
    if args.extend:
        manifest = json.loads((run / "manifest.json").read_text())
        manifest.setdefault("extended", []).append({**git_state(), "from": first, "to": shards})
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def same_summaries(run: Path, st: dict) -> None:
    """Stops unless the last summary there comes out the same when it is made again."""
    last = sorted(run.glob("summary_*.pt"))[-1]
    b = Generator.load(TRAIN).shard(int(last.stem.split("_")[1]))
    again = Sessions.from_batch(b, st["scatter_floor"]).__dict__
    kept = torch.load(last, weights_only=True)["sessions"]
    if not all(torch.equal(kept[k], v) for k, v in again.items()):
        raise SystemExit(f"{run} was made by another version of the simulator or the summaries")


def load_kinds(sessions: int) -> dict[str, Sessions]:
    """The first sessions of each kind of club, in single precision: millions then fit in memory."""
    parts, n = {k: [] for k in KINDS}, 0
    for p in sorted(SUMMARIES.glob("summary_*.pt")):
        if n >= sessions:
            break
        s = Sessions(**torch.load(p, weights_only=True)["sessions"])[: sessions - n].to(torch.float)
        n += len(s.number)
        for k in KINDS:
            parts[k].append(s[(s.number == 1) == (k == "driver")])
    if n < sessions:
        raise SystemExit(f"only {n} sessions; run the summaries command with --extend")
    return {k: Sessions.cat(parts.pop(k)) for k in KINDS}


def load_summaries(sessions: int) -> tuple[Sessions, dict[str, torch.Tensor]]:
    """The first sessions, and the raw shards' single shots: simulated ones with each candidate y
    (n, c, q, 4), readings x (n, k, C) with `there` and `club`, and the club `number`."""
    parts, raw, n = [], [], 0
    for p in sorted(SUMMARIES.glob("summary_*.pt")):
        if n >= sessions:
            break
        d = torch.load(p, weights_only=True)
        parts.append(Sessions(**d["sessions"])[: sessions - n])
        n += len(parts[-1].number)
        if "y" in d:
            raw.append({k: d[k] for k in ("y", "x", "there", "club")})
            raw[-1]["number"] = d["sessions"]["number"]
    return Sessions.cat(parts), {k: torch.cat([r[k] for r in raw]) for k in raw[0]}


def build(kind: str, s: Sessions, raw: dict[str, torch.Tensor], st: dict):
    """The model of one kind of club before fitting, its sessions and its standardized shots."""
    driver = kind == "driver"
    s = s[(s.number == 1) == driver]
    raw = {k: v[(raw["number"] == 1) == driver] for k, v in raw.items()}
    z = standardized_shots(raw["y"].double(), st["scatter_floor"]["carry"])
    at = [CHANNELS.index(c) for c in st["channels"]]
    read_corr = torch.eye(len(at), dtype=z.dtype)
    if st["shots_correlate"]:
        floor = torch.tensor([st["scatter_floor"][c] for c in st["channels"]], dtype=z.dtype)
        x, there = raw["x"][..., at].double(), raw["there"][..., at]
        read_corr = reading_correlation(x, there, raw["club"], floor)
    scales = Scales.fit(s, torch.corrcoef(z.T), raw["y"].shape[2], st["channels"], read_corr)
    if st.get("own_noise"):
        y = raw["y"].double().flatten(0, 1)
        one = torch.full((len(OUTCOMES),), st["scatter_floor"]["carry"], dtype=z.dtype)
        every = torch.ones_like(y, dtype=torch.bool)
        label = noise_correlation(y, every, torch.zeros(y.shape[:2]), one)
        read = noise_correlation(x, there, raw["club"], floor)
        scales = dataclasses.replace(scales, label_noise=label, read_noise=read)
    model = Hierarchical(scales, **{k: st[k] for k in BUILD if k in st})
    if st["rank"]:
        model.start_from(s, make_generator(st["seed"], 30 + KINDS.index(kind)))
    return model, s, z


def fit_all(args) -> None:
    st = settings(args.version)
    st |= {
        k: v
        for k in ("steps", "rank", "learning_rate", "batch", "types", "type_steps")
        if (v := getattr(args, k)) is not None
    }
    s, raw = load_summaries(args.sessions or st["sessions"])
    more = load_kinds(st["fit_sessions"]) if "fit_sessions" in st and not args.sessions else {}
    start = load_models(RUNS / args.start) if args.start else {}
    run = start_run(args.name or args.version, {"kind": "hierarchical model", "seed": st["seed"],
                    "settings": st, "sessions": st.get("fit_sessions", len(s.number))},
                    args.overwrite)  # fmt: skip

    def one(kind: str) -> dict:
        i = KINDS.index(kind)
        model, mine, z = build(kind, s, raw, st)
        scales = model.scales
        mine = more.get(kind, mine)
        t0 = time.perf_counter()

        def say(m: str) -> None:
            print(kind, m, flush=True)

        history = []
        if args.start:
            model = start[kind][0]
        else:
            history = fit(model, mine, st, make_generator(st["seed"], i), log=say)
        if (types := st.get("types", 1)) > 1:
            model = Types.split(model, types, make_generator(st["seed"], 40 + i))
            again = st | {"steps": st["type_steps"]}
            history += fit(model, mine, again, make_generator(st["seed"], 50 + i), log=say)
        g = make_generator(st["seed"], 10 + i)
        bank = z[torch.randint(len(z), (200_000,), generator=g)]
        return {"scales": scales.__dict__, "model": model.state_dict(), "bank": bank,
                "build": {k: st[k] for k in (*BUILD, "types") if k in st}, "history": history,
                "sessions": len(mine.number), "seconds": time.perf_counter() - t0}  # fmt: skip

    torch.set_num_threads(args.threads)
    with ThreadPoolExecutor(2) as pool:
        out = dict(zip(KINDS, pool.map(one, KINDS), strict=True))
    torch.save(out, run / "model.pt")
    for k, v in out.items():
        print(f"{k}: {v['sessions']:,} sessions, {v['seconds']:.0f} s")


def load_models(path: Path) -> dict[str, tuple[Hierarchical | Types, torch.Tensor]]:
    out = {}
    for kind, d in torch.load(path / "model.pt", weights_only=True).items():
        types = d["build"].pop("types", 1)
        parts = [Hierarchical(Scales(**d["scales"]), **d["build"]) for _ in range(types)]
        model = Types(parts) if types > 1 else parts[0]
        model.load_state_dict(d["model"])
        out[kind] = model, d["bank"]
    return out


def simulate(
    mean: torch.Tensor, cov: torch.Tensor, z: torch.Tensor, driver: bool, holes: Holes,
    st: dict, g: torch.Generator, weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:  # fmt: skip
    """Posterior predictive shots of n golfers with each candidate, scored on the template holes:
    samples (n, c, draws * shots) per target. Every candidate gets the same draws of the shots'
    shape `z` (N, 4), so that identical clubs tie. With `weight` (n, types), mean and cov hold one
    posterior per type along a first axis, and each type gets its share of the draws."""
    n, c, d = mean.shape[-3:]
    draws, shots, half = st["draws"], st["shots_per_draw"], len(OUTCOMES)
    values, vectors = torch.linalg.eigh(cov)  # singular when a candidate is club A itself
    root = (
        vectors * values.clamp(min=0).sqrt()[..., None, :] @ vectors.mT
    )  # the symmetric root is unique
    e = torch.randn(n, draws, c * d, generator=g, dtype=mean.dtype)
    theta = mean[..., None, :, :] + (e @ root.mT).reshape(*mean.shape[:-2], draws, c, d)
    if weight is not None:
        at = ((torch.arange(draws, dtype=mean.dtype) + 0.5) / draws).expand(n, draws).contiguous()
        of = torch.searchsorted(weight.cumsum(-1), at).clamp(max=weight.shape[-1] - 1)
        theta = theta[of, torch.arange(n)[:, None], torch.arange(draws)]
    shape = z[torch.randint(len(z), (n, draws, 1, shots), generator=g)]
    centre, sd = theta[..., :half], theta[..., half:].exp()
    y = centre[..., None, :] + sd[..., None, :] * shape  # (n, draws, c, shots, 4)
    aim = holes.aim(centre[..., 3])[..., None]
    total, across = y[..., 1], y[..., 3] + aim
    if driver:  # the hole is not shown to any model, so average over the three lengths
        a = centre[:, :, :1, 1]
        sg = torch.stack([holes.tee_shot((m * a)[..., None], total, across)
                          for m in holes.driver_multiple])  # fmt: skip
        expected = sg.mean((0, 2, 4))
        pick = torch.randint(len(sg), (n, draws, 1, shots), generator=g).expand(total.shape)
        sg = sg.gather(0, pick[None])[0]
    else:
        pin = centre[..., 1]
        start = pin if holes.iron_distance_credit else pin[:, :, :1].expand_as(pin)
        sg = holes.approach(start[..., None], pin[..., None], total, across)
        expected = sg.mean((1, 3))

    def flat(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).reshape(n, c, -1)

    return {"carry": flat(y[..., 0]), "lateral": flat(y[..., 2]), "sg": flat(sg),
            "expected": expected}  # fmt: skip


def predict_set(
    b: TaskBatch, models: dict, holes: Holes, st: dict, at: np.ndarray, targets: list[str],
    size: int = 64,
) -> dict[str, np.ndarray]:  # fmt: skip
    """`gain` (n, c), expected strokes gained minus club A's, and quantiles (n, c, len(at))."""
    s = Sessions.from_batch(b, st["scatter_floor"])
    n, c = b.query.shape[:2]
    out = {"gain": np.zeros((n, c))} | {t: np.zeros((n, c, len(at))) for t in targets}
    jobs = []
    for i, kind in enumerate(KINDS):
        rows = ((s.number == 1) == (kind == "driver")).nonzero()[:, 0]
        jobs += [(i, kind, j, chunk) for j, chunk in enumerate(rows.split(size))]

    def run(job) -> None:
        i, kind, j, rows = job
        model, bank = models[kind]
        g = make_generator(st["seed"], 20 + i, j)
        z = bank
        if st["shots"] == "normal":
            z = torch.randn(len(bank), 4, generator=g, dtype=bank.dtype)
            z = z @ torch.linalg.cholesky(torch.cov(bank.T)).T
        mean, cov, *weight = model.posterior(s[rows])
        r = simulate(mean, cov, z, kind == "driver", holes, st, g, *weight)
        out["gain"][rows] = (r["expected"] - r["expected"][:, :1]).numpy()
        for t in targets:
            x = r[t].sort(-1).values
            out[t][rows] = x[..., (torch.as_tensor(at) * x.shape[-1]).long()].numpy()

    torch.set_num_threads(1)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, jobs))
    return out


def predict(args) -> None:
    marks = load_yaml(MARKS)
    st = settings(args.version) | ({"shots": args.shots} if args.shots else {})
    path = marks["tune"] if args.set == "tune" else marks["sets"][args.set]
    b = load_run(RUNS / path, args.tasks)
    at = levels(marks["quantiles"])
    t0 = time.perf_counter()
    p = predict_set(
        b, load_models(RUNS / (args.name or args.version)), Holes.load(), st, at, marks["targets"]
    )
    seconds = time.perf_counter() - t0
    if args.set == "tune":
        r = regret(b.true_sg, b.true_sg_diff_se, picks("gain", p["gain"][:, 1:]))
        print(f"{st['shots']} shots: {r.captured:.1%} of the best gain, {b.n} golfers, "
              f"{seconds:.0f} s")  # fmt: skip
        changed = ~unchanged(b.query)
        low, high = (int(np.abs(at - v).argmin()) for v in (0.1, 0.9))
        for t in marks["targets"]:
            z, y = torch.as_tensor(p[t]), b.targets[..., TARGETS.index(t)].double()
            crps = crps_samples(z.flatten(0, 1), y.flatten(0, 1)).reshape(y.shape)[changed].mean()
            inside = ((y >= z[..., [low]]) & (y <= z[..., [high]]))[changed].double().mean()
            print(f"  {t}: CRPS {crps / SCALE[t]:.4f}, 80% interval holds {inside:.1%}")
        return
    np.savez(RUNS / (args.name or args.version) / f"{args.set.replace(' ', '_')}.npz", **p)
    print(f"{args.set}: {b.n} golfers, {seconds:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("summaries")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--extend", choices=VERSIONS, help="add the sessions this version lacks")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(run=summaries)
    p = sub.add_parser("fit")
    p.add_argument("version", choices=VERSIONS)
    p.add_argument("--sessions", type=int, help="fewer sessions, for tuning")
    p.add_argument("--steps", type=int, help="for tuning")
    p.add_argument("--rank", type=int, help="for tuning")
    p.add_argument("--batch", type=int, help="for tuning")
    p.add_argument("--learning-rate", type=float, help="for tuning")
    p.add_argument("--types", type=int, help="for tuning")
    p.add_argument("--type-steps", type=int, help="for tuning")
    p.add_argument("--start", help="for tuning: split this fitted run instead of fitting one first")
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--name", help="another run directory than the version's")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(run=fit_all)
    p = sub.add_parser("predict")
    p.add_argument("version", choices=VERSIONS)
    p.add_argument("set", choices=["tune", *load_yaml(MARKS)["sets"]])
    p.add_argument("--shots", choices=["shaped", "normal"], help="for tuning")
    p.add_argument("--tasks", type=int)
    p.add_argument("--name", help="another run directory than the version's")
    p.set_defaults(run=predict)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
