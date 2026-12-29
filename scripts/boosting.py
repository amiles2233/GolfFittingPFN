r"""CatBoost and TabPFN-4 against the Phase 8 network: does fitting need a custom network?

Both learn the simulator once, from simulated sessions, and then answer from one golfer's session.
The network reads every shot; CatBoost reads a summary row per candidate (tasks/summary.py). Rules
fixed beforehand: configs/experiments/boosting_marks.yaml. CatBoost is optional, like TabPFN, and
golfpfn never imports it.

uv run python scripts/boosting.py tables                    # summary rows of the training sessions
uv run python scripts/boosting.py tables --extend --shards 1563     # more, for 6.4M sessions
uv run python scripts/generate_tasks.py configs/experiments/boosting_tune.yaml   # and boosting_test
uv run --group boosting python scripts/boosting.py fit      # trains and tunes; reads no test set
UV_PROJECT_ENVIRONMENT=.venv-tabpfn-client uv run --group tabpfn-client \
    python scripts/boosting.py tabpfn gain                  # and carry, lateral, sg: TabPFN-4
uv run --group boosting python scripts/boosting.py score    # writes runs/boosting/report.md
"""

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from golfpfn.config import load_yaml
from golfpfn.eval.regret import paired_difference, regret
from golfpfn.eval.report import SCALE, expected_sg, hidden
from golfpfn.eval.scores import crps_bars, crps_samples
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, git_state, start_run
from golfpfn.tasks.encoding import unchanged
from golfpfn.tasks.generator import SESSIONS, Generator
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.tasks.summary import SUMMARY_FEATURES, summarize

MARKS = Path("configs/experiments/boosting_marks.yaml")
SETTINGS = Path("configs/model/catboost.yaml")
TRAIN = Path("configs/experiments/boosting_train.yaml")

_GENERATOR: Generator | None = None


def _init(experiment: str) -> None:
    global _GENERATOR
    torch.set_num_threads(1)
    _GENERATOR = Generator.load(Path(experiment))


def _table(args: tuple[int, str]) -> None:
    shard, out = args
    b = _GENERATOR.shard(shard)
    np.savez(Path(out) / f"table_{shard:04d}.npz", x=summarize(b).float().numpy(),
             y=b.targets.float().numpy())  # fmt: skip


def tables(args) -> None:
    exp = Generator.load(TRAIN).experiment
    shards = args.shards or exp.shards
    name = load_yaml(MARKS)["train"]
    if args.extend:
        run, first = RUNS / name, extend_from(RUNS / name, exp.seed)
    else:
        run, first = start_run(name, {"kind": "summary tables", "experiment": str(TRAIN),
                               "seed": exp.seed, "shards": shards}, args.overwrite), 0  # fmt: skip
    t0 = time.perf_counter()
    jobs = [(s, str(run)) for s in range(first, shards)]
    with mp.get_context("spawn").Pool(args.workers, _init, (str(TRAIN),)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_table, jobs), 1):
            if k % 25 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} files, {time.perf_counter() - t0:.0f} s", flush=True)
    if args.extend:
        manifest = json.loads((run / "manifest.json").read_text())
        manifest.setdefault("extended", []).append({**git_state(), "from": first, "to": shards})
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def extend_from(run: Path, seed: int) -> int:
    """The first missing shard of a run of tables. A shard depends only on the seed, its number and
    the simulator, so the first one is made again to show that the simulator has not changed."""
    done = len(list(run.glob("table_*.npz")))
    if json.loads((run / "manifest.json").read_text())["seed"] != seed:
        raise SystemExit(f"{run} was made with another seed")
    b = Generator.load(TRAIN).shard(0)
    with np.load(run / "table_0000.npz") as f:
        if not np.array_equal(f["x"], summarize(b).float().numpy(), equal_nan=True):
            raise SystemExit(f"{run} was made by another version of the simulator")
    return done


SG = TARGETS.index("sg")


def levels(k: int) -> np.ndarray:
    return (np.arange(k) + 0.5) / k


def load_tables(sessions: int) -> tuple[np.ndarray, np.ndarray]:
    """Summary rows (n, c, features) and true shots (n, c, q, targets) of the first sessions."""
    x, y, n = [], [], 0
    for p in sorted((RUNS / load_yaml(MARKS)["train"]).glob("table_*.npz")):
        if n >= sessions:
            break
        with np.load(p) as f:
            x.append(f["x"][: sessions - n])
            y.append(f["y"][: sessions - n])
        n += len(x[-1])
    if n < sessions:
        raise SystemExit(f"only {n} training sessions; run the tables command")
    return np.concatenate(x), np.concatenate(y)


def gain_rows(sessions: int) -> tuple[np.ndarray, np.ndarray]:
    """training_rows("gain", ...) for every changed candidate, filled one file at a time in column
    order, which CatBoost reads without a second copy: millions of sessions then fit in memory."""
    x = y = None
    n = 0
    for p in sorted((RUNS / load_yaml(MARKS)["train"]).glob("table_*.npz")):
        if n >= sessions:
            break
        with np.load(p) as f:
            a, t = f["x"][: sessions - n], f["y"][: sessions - n]
        c = a.shape[1] - 1
        if x is None:
            x = np.empty((sessions * c, a.shape[-1]), np.float32, order="F")
            y = np.empty(sessions * c, np.float32)
        mean = t[..., SG].mean(-1)
        rows = slice(n * c, (n + len(a)) * c)
        x[rows] = a[:, 1:].reshape(-1, a.shape[-1])
        y[rows] = (mean[:, 1:] - mean[:, :1]).reshape(-1)
        n += len(a)
    if n < sessions:
        raise SystemExit(f"only {n} training sessions; run the tables command with --extend")
    return x, y


def training_rows(kind: str, arm: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels. `level` and `gain` predict strokes gained: its own value, or minus club
    A's. Any other kind is a target whose single shots are the labels."""
    x, y = load_tables(arm["sessions"])
    n, c, q, _ = y.shape
    g = np.random.default_rng([seed, arm["sessions"]])
    if arm["one_row"]:
        rows, cand, shot = np.arange(n), g.integers(c, size=n), g.integers(q, size=n)
        if kind == "gain":
            cand = g.integers(1, c, size=n)
            mean = y[..., SG].mean(-1)
            return x[rows, cand], mean[rows, cand] - mean[:, 0]
        t = SG if kind == "level" else TARGETS.index(kind)
        return x[rows, cand], y[rows, cand, shot, t]
    if kind == "level":
        return x.reshape(n * c, -1), y[..., SG].mean(-1).reshape(-1)
    if kind == "gain":
        mean = y[..., SG].mean(-1)
        return x[:, 1:].reshape(n * (c - 1), -1), (mean[:, 1:] - mean[:, :1]).reshape(-1)
    shot = g.integers(q, size=(n, c, 1))
    label = np.take_along_axis(y[..., TARGETS.index(kind)], shot, -1)
    return x.reshape(n * c, -1), label.reshape(-1)


def gains(kind: str, predicted: np.ndarray, n: int) -> np.ndarray:
    """Predicted gain over club A (n, c - 1) from a choice model's output for every candidate."""
    p = predicted.reshape(n, -1)
    return p[:, 1:] - p[:, :1] if kind == "level" else p[:, 1:]


def fit(args) -> None:
    """Every final model, `lanes` at a time, each in its own process. Reads no test set."""
    st = load_yaml(MARKS)
    out = start_run("boosting", {"kind": "catboost", "marks": str(MARKS), "settings": str(SETTINGS),
                    "seed": load_yaml(SETTINGS)["seed"]}, args.overwrite)  # fmt: skip
    jobs = []
    for name, arm in sorted(st["arms"].items(), key=lambda a: -a[1]["sessions"]):
        kinds = ("level" if arm["one_row"] else "gain", *st["targets"])
        jobs += [(name, k) for k in arm.get("kinds", kinds)]

    def run(job: tuple[str, str]) -> int:
        return subprocess.run([sys.executable, __file__, "one", *job, "--out", str(out),
                               "--threads", str(args.threads)]).returncode  # fmt: skip

    with ThreadPoolExecutor(args.lanes) as pool:
        if any(pool.map(run, jobs)):
            raise SystemExit("a model failed to train")


def fit_one(args) -> None:
    """Train one model of one arm, choose its number of trees on the tuning golfers, save it."""
    from catboost import CatBoostRegressor, Pool

    st, cfg = load_yaml(MARKS), load_yaml(SETTINGS)
    arm, kind = st["arms"][args.arm], args.kind
    choice = kind in ("level", "gain")
    if not choice and (args.distribution or arm["distribution"]) == "staged":
        return fit_staged(args, st, cfg)
    part = cfg["choice" if choice else "direct"]
    params = part["params"] | json.loads(args.params)
    trees = args.iterations or arm.get("iterations", part["iterations"])
    t0 = time.perf_counter()
    tune = load_run(RUNS / st["tune"])
    arm = arm if not args.sessions else arm | {"sessions": args.sessions}
    if kind == "gain" and not arm["one_row"]:
        x, y = gain_rows(arm["sessions"])
    else:
        x, y = training_rows(kind, arm, cfg["seed"])
    xt = summarize(tune).float().numpy().reshape(-1, x.shape[-1])
    pool = Pool(x, y, feature_names=list(SUMMARY_FEATURES))
    rows = len(y)
    del x
    q = ",".join(f"{a:.6g}" for a in levels(st["quantiles"]))
    model = CatBoostRegressor(
        loss_function="RMSE" if choice else f"MultiQuantile:alpha={q}", iterations=trees,
        random_seed=cfg["seed"], thread_count=args.threads, allow_writing_files=False,
        verbose=False, **params,
    )  # fmt: skip
    t1 = time.perf_counter()
    model.fit(pool)
    seconds = time.perf_counter() - t1
    step = max(1, trees // 40)
    curve = []
    truth = (tune.true_sg[:, 1:] - tune.true_sg[:, :1]).numpy()
    if not choice:
        yt = tune.targets[..., TARGETS.index(kind)].reshape(len(xt), -1)
    for k, p in enumerate(model.staged_predict(xt, eval_period=step, thread_count=args.threads), 1):
        if choice:
            score = float(((gains(kind, p, tune.n) - truth) ** 2).mean() ** 0.5)
        else:
            score = float(crps_samples(torch.as_tensor(p), yt).mean() / SCALE[kind])
        curve.append((min(k * step, trees), score))
    best_trees, best = min(curve, key=lambda r: r[1])
    model.shrink(best_trees)
    out = {"arm": args.arm, "kind": kind, "rows": rows, "trees": best_trees, "of": trees,
           "tune_score": best, "fit_seconds": round(seconds, 1), "params": params}  # fmt: skip
    if choice:
        pick = picks(kind, gains(kind, model.predict(xt), tune.n))
        out["tune_captured"] = regret(tune.true_sg, tune.true_sg_diff_se, pick).captured
    if args.out:
        path = Path(args.out) / f"{args.arm.replace(' ', '_')}-{kind}"
        model.save_model(f"{path}.cbm")
        Path(f"{path}.json").write_text(json.dumps(out | {"curve": curve}, indent=1))
    out["total_seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(out), flush=True)


def fit_staged(args, st: dict, cfg: dict) -> None:
    """A target's distribution in three models: the mean (on most sessions), the log spread of shots
    around it and the quantiles of the standardized shots (on the sessions the mean never saw)."""
    from catboost import CatBoostRegressor, Pool

    kind, part, t0 = args.kind, cfg["staged"], time.perf_counter()
    x, y = load_tables(args.sessions or st["arms"][args.arm]["sessions"])
    n, c, q, _ = y.shape
    y = y[..., TARGETS.index(kind)].reshape(n * c, q)
    x = x.reshape(n * c, -1)
    cut = int(n * (1 - part["held_out"])) * c
    tune = load_run(RUNS / st["tune"])
    xt = summarize(tune).float().numpy().reshape(-1, x.shape[-1])
    yt = tune.targets[..., TARGETS.index(kind)].reshape(len(xt), -1)
    k = ",".join(f"{a:.6g}" for a in levels(st["quantiles"]))

    def train(name: str, rows: np.ndarray, label: np.ndarray, loss: str = "RMSE", **fit):
        step = part[name]
        model = CatBoostRegressor(
            loss_function=loss, iterations=step["iterations"], random_seed=cfg["seed"],
            thread_count=args.threads, allow_writing_files=False, verbose=False,
            **step["params"],
        )  # fmt: skip
        return model.fit(Pool(rows, label, feature_names=list(SUMMARY_FEATURES)), **fit)

    check = Pool(xt, yt.numpy().mean(-1), feature_names=list(SUMMARY_FEATURES))
    mean = train("mean", x[:cut], y[:cut].mean(-1), eval_set=check, use_best_model=True,
                 early_stopping_rounds=part["mean"]["patience"])  # fmt: skip
    x, y = x[cut:], y[cut:]
    residual = y - mean.predict(x)[:, None]
    spread = train("spread", x, np.log(np.sqrt((residual**2).mean(-1))))
    z = residual / np.exp(spread.predict(x))[:, None]
    g = np.random.default_rng([cfg["seed"], TARGETS.index(kind)])
    use = g.choice(len(x), min(len(x), part["shape"]["rows"]), replace=False)
    shape = train("shape", x[use], z[use, g.integers(q, size=len(use))], f"MultiQuantile:alpha={k}")
    models = {"mean": mean, "spread": spread, "shape": shape}
    crps = crps_samples(torch.as_tensor(staged_quantiles(models, xt)), yt).mean() / SCALE[kind]
    out = {"arm": args.arm, "kind": kind, "rows": n * c, "trees": mean.tree_count_,
           "of": part["mean"]["iterations"], "tune_score": float(crps), "distribution": "staged",
           "total_seconds": round(time.perf_counter() - t0)}  # fmt: skip
    if args.out:
        path = f"{args.out}/{args.arm.replace(' ', '_')}-{kind}"
        for name, m in models.items():
            m.save_model(f"{path}.{name}.cbm")
        Path(f"{path}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


def tabpfn(args) -> None:
    """Fit TabPFN-4 on one kind of label through Prior Labs' API and save its predictions.

    Uploads simulated sessions and spends tokens; quotes first (docs/tabpfn_license.md)."""
    import os

    from dotenv import load_dotenv

    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    from tabpfn_client import TabPFNRegressor
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.cost import estimate_cost

    st, kind = load_yaml(MARKS), args.kind
    tab = st["tabpfn"]
    x, y = training_rows(kind, st["arms"][tab["arm"]], load_yaml(SETTINGS)["seed"])
    test = [summarize(load_run(RUNS / st["sets"][k])).float().numpy() for k in tab["sets"]]
    test = np.concatenate([t.reshape(-1, x.shape[-1]) for t in test])
    quote = estimate_cost(x, test, model_version=tab["version"],
                          n_estimators=tab["estimators"]).estimated_cost  # fmt: skip

    def used() -> int:
        return ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])["daily_tokens_used"]

    before = used()
    print(f"{kind}: {x.shape} rows, {len(test)} to predict, quoted {quote:,} tokens", flush=True)
    if before + quote > tab["max_tokens"]:
        raise SystemExit(f"{before:,} tokens used today; this would pass {tab['max_tokens']:,}")
    t0 = time.perf_counter()
    model = TabPFNRegressor(
        model_path=tab["model_path"], n_estimators=tab["estimators"], random_state=0
    )
    model.fit(x, y)
    if kind == "gain":
        out = np.asarray(model.predict(test, output_type="mean"))
    else:
        at = levels(st["quantiles"]).tolist()
        out = np.stack(model.predict(test, output_type="quantiles", quantiles=at), -1)
    seconds = time.perf_counter() - t0
    np.savez(RUNS / "boosting" / f"tabpfn-{tab['version']}-{kind}.npz", prediction=out)
    print(f"{kind}: {out.shape}, {seconds:.0f} s, day's tokens {before:,} to {used():,}")


def tabpfn_predictions(st: dict, name: str, sizes: dict[str, int]) -> dict[str, np.ndarray]:
    """TabPFN-4's saved predictions for one evaluation set, by kind."""
    tab, out = st["tabpfn"], {}
    if name not in tab["sets"]:
        return out
    start = sum(sizes[k] for k in tab["sets"][: tab["sets"].index(name)])
    for kind in tab["kinds"]:
        path = RUNS / "boosting" / f"tabpfn-{tab['version']}-{kind}.npz"
        if path.exists():
            p = np.load(path)["prediction"]
            if len(p) != sum(sizes[k] for k in tab["sets"]):
                raise ValueError(f"{path} was made for other evaluation sets")
            out[kind] = p[start : start + sizes[name]]
    return out


def staged_quantiles(models: dict, x: np.ndarray) -> np.ndarray:
    z = np.sort(models["shape"].predict(x), -1)
    return models["mean"].predict(x)[:, None] + np.exp(models["spread"].predict(x))[:, None] * z


def picks(kind: str, gain: np.ndarray) -> torch.Tensor:
    """The candidate with the highest predicted gain, or club A (gain 0)."""
    return torch.as_tensor(np.concatenate([np.zeros((len(gain), 1)), gain], 1)).argmax(-1)


def bars_quantiles(bars: Bars, logits: torch.Tensor, at: np.ndarray) -> torch.Tensor:
    """Quantiles (N, len(at)) of binned predictives (N, L), by bisection of the CDF."""
    bars = bars.to("cpu", torch.float64)
    lg, p = logits.double().cpu(), torch.as_tensor(at)
    span = bars.borders[-1] - bars.borders[0]
    lo = (bars.borders[0] - span).expand(len(lg), len(p)).clone()
    hi = (bars.borders[-1] + span).expand(len(lg), len(p)).clone()
    for _ in range(40):
        mid = (lo + hi) / 2
        below = bars.cdf(lg[:, None, :], mid) < p
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return hi


def judge(low: float, high: float, tie: float, names=("CatBoost ahead", "network ahead")) -> str:
    if -tie <= low and high <= tie:
        return "tie"
    return names[0] if low > 0 else names[1] if high < 0 else "unresolved"


def score(args) -> None:
    """CatBoost, the network and the baselines on each evaluation set, under the marks."""
    from catboost import CatBoostRegressor

    st, out = load_yaml(MARKS), RUNS / "boosting"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = Trained.load(RUNS / st["model"], device)
    base = Trained.load(RUNS / st["baseline"], device)
    at, tie = levels(st["quantiles"]), st["marks"]["choice_tie"]
    low80, high80 = (int(np.abs(at - v).argmin()) for v in (0.1, 0.9))
    results, lines = {}, ["# CatBoost and TabPFN-4 against the Phase 8 network", ""]
    data = {k: load_run(RUNS / v) for k, v in st["sets"].items()}
    sizes = {k: b.query.shape[0] * b.query.shape[1] for k, b in data.items()}
    for name, b in data.items():
        n, c, q, _ = b.targets.shape
        x = summarize(b).float().numpy().reshape(n * c, -1)
        changed = ~unchanged(b.query)
        logits = net.logits(b).float().cpu()
        chosen = {
            "network": expected_sg(net, logits).argmax(-1),
            "specs only": expected_sg(base, base.logits(hidden(b)).float().cpu()).argmax(-1),
        }
        quantiles = {("network", t): bars_quantiles(
            net.bars[TARGETS.index(t)], logits[:, :, TARGETS.index(t)].reshape(n * c, -1), at)
            for t in st["targets"]}  # fmt: skip
        for arm in st["arms"]:
            stem = out / arm.replace(" ", "_")
            for kind in ("gain", "level"):
                path = Path(f"{stem}-{kind}.cbm")
                if path.exists():
                    m = CatBoostRegressor().load_model(str(path))
                    label = f"CatBoost, {arm}"
                    if kind == "gain" and st["arms"][arm]["one_row"]:
                        label += ", gain labels"
                    chosen[label] = picks(kind, gains(kind, m.predict(x), n))
            for t in st["targets"]:
                path = Path(f"{stem}-{t}.cbm")
                parts = {k: Path(f"{stem}-{t}.{k}.cbm") for k in ("mean", "spread", "shape")}
                if all(p.exists() for p in parts.values()):
                    m = {k: CatBoostRegressor().load_model(str(p)) for k, p in parts.items()}
                    quantiles[f"CatBoost, {arm}", t] = torch.as_tensor(staged_quantiles(m, x))
                elif path.exists():
                    m = CatBoostRegressor().load_model(str(path))
                    quantiles[f"CatBoost, {arm}", t] = torch.as_tensor(m.predict(x)).sort(-1).values

        for kind, p in tabpfn_predictions(st, name, sizes).items():
            p = p.astype(np.float64)
            if kind in st["targets"]:
                quantiles["TabPFN-4", kind] = torch.as_tensor(p).sort(-1).values
            if kind == "gain":
                chosen["TabPFN-4, gain labels"] = picks("gain", gains("gain", p, n))
            elif kind == "sg":
                from_sg = gains("level", p.mean(-1), n)
                chosen["TabPFN-4, from its SG shots"] = picks("level", from_sg)

        bayes = []
        # scripts/hierarchical.py
        for version in (
            "hierarchical",
            "hierarchical_all",
            "hierarchical_all_6m",
            "hierarchical_types",
        ):
            path = RUNS / version / f"{name.replace(' ', '_')}.npz"
            if path.exists():
                bayes.append(st[version]["label"])
                with np.load(path) as p:
                    chosen[bayes[-1]] = picks("gain", p["gain"][:, 1:])
                    quantiles |= {(bayes[-1], t): torch.as_tensor(p[t]).flatten(0, 1)
                                  for t in st["targets"]}  # fmt: skip

        gain = (b.true_sg - b.true_sg[:, :1]).double()
        rows, best = torch.arange(n), gain.max(1).values
        draws = torch.randint(n, (st["resamples"], n), generator=make_generator(st["seed"]))
        r: dict = {"tasks": n, "choice": {}, "crps": {}, "coverage": {}, "by_session": {}}
        lines += [f"## {name} ({n:,} golfers)", "",
                  "| Rule | Share of best gain | Minus network (95% interval) | Verdict |"
                  " Regret minus network's (SE) | Changes that hurt |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for rule, pick in chosen.items():
            got = gain[rows, pick]
            share = float(got.sum() / best.sum())
            diff = (got - gain[rows, chosen["network"]])[draws].sum(1) / best[draws].sum(1)
            lo, hi = diff.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
            d, se = paired_difference(b.true_sg, pick, chosen["network"])
            hurt = float((got[pick > 0] < 0).double().mean())
            who = rule.split(",")[0]
            judged = who in ("CatBoost", "TabPFN-4") or rule in bayes
            verdict = judge(lo, hi, tie, (f"{who} ahead", "network ahead")) if judged else ""
            r["choice"][rule] = {"share": share, "difference": [lo, hi], "verdict": verdict,
                                 "regret_difference": [d, se], "hurt": hurt}  # fmt: skip
            gap = (
                ""
                if rule == "network"
                else f"{share - r['choice']['network']['share']:+.1%} ({lo:+.1%} to {hi:+.1%})"
            )
            lines.append(f"| {rule} | {share:.1%} | {gap} | {verdict} | {d:+.4f} ({se:.4f}) |"
                         f" {hurt:.0%} |")  # fmt: skip
            r["by_session"][rule] = {
                SESSIONS[k]: float(got[b.session == k].sum() / best[b.session == k].sum())
                for k in range(len(SESSIONS)) if (b.session == k).any()}  # fmt: skip
        tab_rule = "TabPFN-4, gain labels"
        if tab_rule in chosen:
            lines += ["", "| TabPFN-4 (gain labels) minus | Points (95% interval) | Verdict |",
                      "|---|---|---|"]  # fmt: skip
            r["tabpfn_minus"] = {}
            for rule in [k for k in chosen if k.startswith("CatBoost") or k == "specs only"]:
                d = gain[rows, chosen[tab_rule]] - gain[rows, chosen[rule]]
                diff = d[draws].sum(1) / best[draws].sum(1)
                lo, hi = diff.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
                verdict = judge(lo, hi, tie, ("TabPFN-4 ahead", f"{rule.split(',')[0]} ahead"))
                mid = float(d.sum() / best.sum())
                r["tabpfn_minus"][rule] = [mid, lo, hi]
                lines.append(f"| {rule} | {mid:+.1%} ({lo:+.1%} to {hi:+.1%}) | {verdict} |")
        lines += ["", "| Share by session | " + " | ".join(r["by_session"]["network"]) + " |",
                  "|---" * (1 + len(r["by_session"]["network"])) + "|"]  # fmt: skip
        lines += [f"| {k} | " + " | ".join(f"{v:.0%}" for v in d.values()) + " |"
                  for k, d in r["by_session"].items()]  # fmt: skip
        lines += ["", "| Outcome | Model | CRPS | Against network | Verdict | 80% interval holds |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for (model, t), z in quantiles.items():
            y = b.targets[..., TARGETS.index(t)].reshape(n * c, q).double()
            crps = crps_samples(z, y).reshape(n, c, q)[changed].mean() / SCALE[t]
            inside = ((y >= z[:, [low80]]) & (y <= z[:, [high80]])).reshape(n, c, q)
            cover = float(inside[changed].double().mean())
            r["crps"].setdefault(t, {})[model] = float(crps)
            r["coverage"].setdefault(t, {})[model] = cover
            rel = float(crps) / r["crps"][t]["network"] - 1
            if model == "network":
                verdict = f"exact CRPS {crps_exact(net, logits, b, t)[changed].mean():.4f}"
            else:
                tied = abs(rel) <= st["marks"]["crps_tie"]
                ahead = f"{model.split(',')[0]} ahead" if rel < 0 else "network ahead"
                verdict = "tie" if tied else ahead
            lo, hi = st["marks"]["coverage"]
            ok = "" if lo <= cover <= hi else ", outside the limits"
            lines.append(f"| {t} | {model} | {crps:.4f} | {rel:+.1%} | {verdict} |"
                         f" {cover:.1%}{ok} |")  # fmt: skip
        lines.append("")
        results[name] = r
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def crps_exact(net: Trained, logits: torch.Tensor, b: TaskBatch, t: str) -> torch.Tensor:
    """The network's CRPS from its full predictive, to show what 25 quantiles cost."""
    n, c, q, _ = b.targets.shape
    i = TARGETS.index(t)
    y = b.targets[..., i].reshape(n * c, q)
    return crps_bars(net.bars[i], logits[:, :, i].reshape(n * c, -1), y).reshape(n, c, q) / SCALE[t]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tables")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--shards", type=int)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--extend", action="store_true", help="add shards up to --shards to the run")
    p.set_defaults(run=tables)
    p = sub.add_parser("fit")
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(run=fit)
    p = sub.add_parser("one", help="train one model; `fit` calls this")
    p.add_argument("arm")
    p.add_argument("kind")
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--iterations", type=int)
    p.add_argument("--sessions", type=int, help="fewer sessions than the arm's, for tuning")
    p.add_argument("--distribution", choices=["direct", "staged"], help="for tuning")
    p.add_argument("--params", default="{}", help="JSON, over configs/model/catboost.yaml")
    p.add_argument("--out", help="save the model here")
    p.set_defaults(run=fit_one)
    p = sub.add_parser("tabpfn", help="uploads simulated sessions and spends API tokens")
    p.add_argument("kind", choices=load_yaml(MARKS)["tabpfn"]["kinds"])
    p.set_defaults(run=tabpfn)
    sub.add_parser("score").set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
