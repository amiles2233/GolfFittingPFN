"""Phase 6 spike: TabPFN as the fitting model, against the Phase 4 PFN, on Phase 5 evaluation tasks.

TabPFN predicts one target from a row of features, learning in context from a training table. A
single session gives it nothing to learn from (club A's rows all have the same spec), so its
training table is simulated sessions from the tier's prior instead: one row per session, the
session summarized by hand (club A's spec, the mean and sd of each monitor channel over the
club A shots, the shot count, how each reading was made, and the second club's spec change and
channel means when there is one), plus one candidate's spec change against club A; the target
is one of that candidate's true query shots. The same table layout for held-out sessions gives
TabPFN's predictive for each candidate, which is scored exactly as the PFN is (eval/report.py):
CRPS, NLL, PIT coverage and recommendation regret against the true expected strokes gained.

TabPFN is optional; golfpfn's own code never imports it. Weights are not part of this repository,
and TabPFN-3.5 and the hosted API need a Prior Labs account: docs/tabpfn_license.md.

Local (v2, v3.5), from the `tabpfn` group:
    uv run --group tabpfn python scripts/phase6_tabpfn.py --weights v3.5
Hosted (v4, Prior Labs' API; uploads the tables and spends tokens), from the `tabpfn-client` group,
which needs its own environment because the two pin different scikit-learn versions:
    UV_PROJECT_ENVIRONMENT=.venv-tabpfn-client uv run --group tabpfn-client \
        python scripts/phase6_tabpfn.py --weights v4 --train-rows 100000
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TABPFN_NO_BROWSER", "1")  # never open a login page from this script
# TabPFN-3.5's download needs TABPFN_TOKEN (docs/tabpfn_license.md). It may come from the shell or
# from a git-ignored .env at the repository root; TabPFN itself reads only the environment.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from golfpfn.eval.regret import paired_difference, regret  # noqa: E402
from golfpfn.eval.report import SCALE, hidden  # noqa: E402
from golfpfn.eval.scores import coverage, crps_bars, pit  # noqa: E402
from golfpfn.models.pfn.bars import Bars  # noqa: E402
from golfpfn.models.pfn.train import Trained  # noqa: E402
from golfpfn.rng import make_generator  # noqa: E402
from golfpfn.sim.measurement import CHANNELS  # noqa: E402
from golfpfn.tasks.encoding import (  # noqa: E402
    HIDEABLE,
    SPEC_FIELDS,
    decode_clubs,
    decode_context,
    unchanged,
)
from golfpfn.tasks.run import load_run  # noqa: E402
from golfpfn.tasks.schema import TARGETS, TaskBatch  # noqa: E402

RUNS = Path("runs")
WEIGHTS = {
    # (Hugging Face repository, file, revision): read docs/tabpfn_license.md first.
    "v2": ("Prior-Labs/TabPFN-v2-reg", "tabpfn-v2-regressor.ckpt",
           "02a44705ff7790b50cded404bc59adb94da456a1"),
    # TabPFN-3.5 is fetched by the package itself (a bare file name resolves to its cache), which
    # first checks TABPFN_TOKEN and that its holder accepted the TABPFN-3.5 license.
    "v3.5": "tabpfn-v3.5-20260909.safetensors",
    # Hosted only (API-exclusive at its 2026-12-02 release), through tabpfn-client.
    "v4": "v4_default",
}  # fmt: skip
HOSTED = {"v4"}


def known_or_nan(values: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    return torch.where(known, values, torch.nan)


def session_features(batch: TaskBatch) -> np.ndarray:
    """(n, F) per-session features; NaN where a channel or a second club is absent."""
    d = decode_context(batch.context)
    values, mask = d["values"], d["mask"]
    a = decode_clubs(batch.query[:, 0])
    club_a = torch.cat([a["spec"][:, :2], known_or_nan(a["spec"][:, 2:], a["known"])], -1)
    rows_a = (d["club"] == 0) & batch.context_mask
    rows_b = (d["club"] > 0) & batch.context_mask

    def channel_stats(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = mask & rows[..., None]
        count = m.sum(1).double()
        total = torch.where(m, values, 0.0).sum(1)
        mean = total / count
        sq = torch.where(m, (values - mean[:, None]) ** 2, 0.0).sum(1)
        sd = (sq / (count - 1)).sqrt()
        return torch.where(count > 0, mean, torch.nan), torch.where(count > 1, sd, torch.nan)

    mean_a, sd_a = channel_stats(rows_a)
    mean_b, _ = channel_stats(rows_b)
    first_b = rows_b.double().argmax(1)
    at_b = torch.arange(batch.n), first_b
    delta_b = known_or_nan(d["change"][at_b], d["change_known"][at_b])
    delta_b = torch.where(batch.two_clubs[:, None], delta_b, torch.nan)
    state = d["state"].amax(1).double()  # how each reading was made; 0 if the session lacks it
    parts = [club_a, mean_a, sd_a, rows_a.sum(1, keepdim=True).double(), state,
             delta_b, mean_b]  # fmt: skip
    return torch.cat(parts, -1).numpy()


def feature_names() -> list[str]:
    return ([f"a_{f}" for f in SPEC_FIELDS] + [f"mean_{c}" for c in CHANNELS]
            + [f"sd_{c}" for c in CHANNELS] + ["shots"] + [f"state_{c}" for c in CHANNELS]
            + [f"b_minus_a_{f}" for f in HIDEABLE] + [f"b_mean_{c}" for c in CHANNELS]
            + [f"cand_minus_a_{f}" for f in HIDEABLE] + ["cand_same_head"])  # fmt: skip


def rows(batch: TaskBatch, cand: torch.Tensor) -> np.ndarray:
    """Session features plus candidate cand (n,)'s spec change against club A."""
    q = decode_clubs(batch.query[torch.arange(batch.n), cand])
    delta = known_or_nan(q["change"], q["change_known"])
    same = q["same_head"][:, None].double()
    return np.concatenate([session_features(batch), delta.numpy(), same.numpy()], -1)


def training_table(batch: TaskBatch, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One row per session: a random candidate and one of its query shots. y is (n, TARGETS)."""
    g = make_generator(seed, 6)
    batch = batch[:n]
    c, q = batch.query.shape[1], batch.targets.shape[2]
    cand = torch.randint(c, (n,), generator=g)
    shot = torch.randint(q, (n,), generator=g)
    y = batch.targets[torch.arange(n), cand, shot]
    return rows(batch, cand), y.numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", choices=sorted(WEIGHTS), default="v2")
    parser.add_argument("--tiers", default="sf")
    parser.add_argument("--train-rows", type=int, default=10_000)
    parser.add_argument("--test-tasks", type=int, default=1024)
    parser.add_argument("--estimators", type=int, default=8)
    parser.add_argument(
        "--fit-mode",
        default="fit_preprocessors",
        help="local only: fit_with_cache keeps the training pass in memory once",
    )
    parser.add_argument(
        "--test-batch",
        type=int,
        default=0,
        help="local only: predict this many test rows at a time (0: all at once)",
    )
    parser.add_argument("--max-tokens", type=int, default=5_000_000,
                        help="hosted only: refuse to start above this quoted total")  # fmt: skip
    args = parser.parse_args()
    fit_predict = (hosted if args.weights in HOSTED else local)(args)
    suffix = "" if args.train_rows == 10_000 else f"-{args.train_rows // 1000}k"
    suffix += "" if args.test_tasks == 1024 else f"-test{args.test_tasks}"
    out_dir = RUNS / f"phase6_tabpfn-{args.weights}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = {"s": (20261227, 20261225), "f": (20261228, 20261226)}
    results = {}
    for tier in args.tiers:
        train_seed, test_seed = seeds[tier]
        train = load_run(RUNS / f"phase6_tabpfn_{tier}-seed{train_seed}", tasks=args.train_rows)
        test = load_run(RUNS / f"phase5_tier_{tier}-seed{test_seed}")[: args.test_tasks]
        x_train, y_train = training_table(train, args.train_rows, train_seed)
        n, c, q, _ = test.targets.shape
        x_test = np.concatenate([rows(test, torch.full((n,), j)) for j in range(c)])  # cand-major
        logits, bars, seconds = [], [], 0.0
        for t, name in enumerate(TARGETS):
            t0 = time.perf_counter()
            lg, borders = fit_predict(x_train, y_train[:, t], x_test)
            seconds += time.perf_counter() - t0
            logits.append(lg.reshape(c, n, -1).transpose(0, 1))
            bars.append(Bars(borders))
            print(f"Tier {tier.upper()} {name}: {time.perf_counter() - t0:.0f} s", flush=True)
        results[tier] = score(tier, test, logits, bars, seconds)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=1))
    lines = report(results, args)
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def local(args):
    """fit_predict on this machine's GPU with the `tabpfn` package."""
    from huggingface_hub import hf_hub_download
    from tabpfn import TabPFNRegressor

    w = WEIGHTS[args.weights]
    path = w if isinstance(w, str) else hf_hub_download(w[0], w[1], revision=w[2])
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    def fit_predict(x, y, x_test):
        model = TabPFNRegressor(
            model_path=path, device=device, n_estimators=args.estimators, random_state=0,
            ignore_pretraining_limits=args.train_rows > 10_000, fit_mode=args.fit_mode,
        )  # fmt: skip
        model.fit(x, y)
        step = args.test_batch or len(x_test)
        logits, borders = [], None
        for i in range(0, len(x_test), step):
            full = model.predict(x_test[i : i + step], output_type="full")
            logits.append(full["logits"].detach().cpu().double())
            borders = full["criterion"].borders.detach().cpu().double()
            if device == "mps":
                torch.mps.empty_cache()
        return torch.cat(logits), borders

    return fit_predict


def hosted(args):
    """fit_predict on Prior Labs' servers with `tabpfn-client`: uploads the tables, spends tokens.

    Quotes the whole run first (a free call that sends only table sizes) and refuses to start above
    --max-tokens. Standard fits are not charged; each predict is.
    """
    from tabpfn_client import TabPFNRegressor
    from tabpfn_client.cost import estimate_cost

    path = WEIGHTS[args.weights]
    version = args.weights
    n_test = args.test_tasks * 4  # four candidates per task
    per_call = estimate_cost(
        np.zeros((args.train_rows, len(feature_names()))), np.zeros((n_test, len(feature_names()))),
        model_version=version, n_estimators=args.estimators,
    ).estimated_cost  # fmt: skip
    total = per_call * len(TARGETS) * len(args.tiers)
    print(f"Quoted: {per_call:,} tokens per target, {total:,} for the run", flush=True)
    if total > args.max_tokens:
        raise SystemExit(f"Quoted {total:,} tokens, above --max-tokens {args.max_tokens:,}")
    from tabpfn_client.client import ServiceClient

    usage = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    left = min(usage["daily_token_limit"] - usage["daily_tokens_used"],
               usage["monthly_token_limit"] - usage["monthly_tokens_used"])  # fmt: skip
    print(f"Tokens left today: {left:,}", flush=True)
    if total > left:
        raise SystemExit(f"Quoted {total:,} tokens, more than the {left:,} left today")

    def fit_predict(x, y, x_test):
        model = TabPFNRegressor(model_path=path, n_estimators=args.estimators, random_state=0)
        model.fit(x, y)
        full = model.predict(x_test, output_type="full")
        return (torch.as_tensor(np.asarray(full["logits"]), dtype=torch.float64),
                torch.as_tensor(np.asarray(full["borders"]), dtype=torch.float64))  # fmt: skip

    return fit_predict


def score(tier: str, test: TaskBatch, logits: list, bars: list, seconds: float) -> dict:
    """TabPFN against the Phase 4 PFN and the baselines on the same tasks."""
    n, c, q, _ = test.targets.shape
    changed = ~unchanged(test.query)
    pfn = Trained.load(RUNS / f"phase4_tier_{tier}-long" / "best.pt")
    base = Trained.load(RUNS / f"phase4_tier_{tier}-nocontext" / "best.pt")
    pfn_logits = pfn.logits(test).float().cpu()
    base_logits = base.logits(hidden(test)).float().cpu()
    g = make_generator(0, 7)
    u = torch.rand(test.targets.shape, generator=g, dtype=torch.float64)
    out: dict = {"tasks": n, "tabpfn_seconds": seconds, "methods": {}}
    methods = {
        "TabPFN": [(bars[t], logits[t]) for t in range(len(TARGETS))],
        "PFN": [(pfn.bars[t], pfn_logits[:, :, t]) for t in range(len(TARGETS))],
        "no context": [(base.bars[t], base_logits[:, :, t]) for t in range(len(TARGETS))],
    }
    picks = {"keep club A": torch.zeros(n).long()}
    for name, per_target in methods.items():
        m: dict = {"crps": {}, "nll": {}, "cov80": {}}
        for t, target in enumerate(TARGETS):
            b, lg = per_target[t]
            b = b.to("cpu", torch.float64)
            flat = lg.reshape(n * c, -1)
            y = test.targets[..., t].reshape(n * c, q)
            crps = crps_bars(b, flat, y).reshape(n, c, q) / SCALE[target]
            nll = -b.log_prob(flat.double()[:, None, :], y.double()).reshape(n, c, q)
            p = pit(b, flat, y, u[..., t].reshape(n * c, q)).reshape(n, c, q)
            m["crps"][target] = float(crps[changed].mean())
            m["nll"][target] = float(nll[changed].mean())
            m["cov80"][target] = coverage(p[changed], (0.8,))[0.8]
        b, lg = per_target[TARGETS.index("sg")]
        esg = b.to("cpu", torch.float64).mean(lg.double())
        picks[name] = esg.argmax(-1)
        out["methods"][name] = m
    out["regret"] = {
        rule: regret(test.true_sg, test.true_sg_diff_se, p).as_dict() for rule, p in picks.items()
    }
    out["regret_minus_pfn"] = {
        rule: paired_difference(test.true_sg, p, picks["PFN"])
        for rule, p in picks.items()
        if rule != "PFN"
    }
    return out


def report(results: dict, args) -> list[str]:
    w = WEIGHTS[args.weights]
    source = w if isinstance(w, str) else w[0]
    lines = [f"Phase 6 spike: TabPFN {args.weights} ({source}), "
             f"{args.train_rows} simulated sessions as its training table, "
             f"{args.estimators} estimators; first {args.test_tasks} Phase 5 tasks per tier.",
             "Changed candidates. CRPS in yd (SG in strokes); NLL comparable on Tier S only "
             "(Tier F's topped shots: the PFN gives them a probability, TabPFN a density).",
             ""]  # fmt: skip
    for tier, r in results.items():
        lines.append(
            f"Tier {tier.upper()} ({r['tasks']} tasks; TabPFN {r['tabpfn_seconds']:.0f} s)"
        )
        head = f"  {'method':12s} " + " ".join(f"{t[:8]:>8s}" for t in TARGETS)
        for key, label in (("crps", "CRPS"), ("nll", "NLL"), ("cov80", "80% coverage")):
            lines += [f" {label}", head]
            for name, m in r["methods"].items():
                lines.append(f"  {name:12s} " + " ".join(f"{m[key][t]:8.3f}" for t in TARGETS))
        lines.append(" Regret (SE), share of best gain over club A:")
        for rule, g in r["regret"].items():
            lines.append(f"  {rule:12s} {g['mean']:.4f} ({g['se']:.4f})  {g['captured']:4.0%}")
        lines.append(" Regret minus the PFN's, paired (SE):")
        for rule, (d, se) in r["regret_minus_pfn"].items():
            lines.append(f"  {rule:12s} {d:+.4f} ({se:.4f})")
        lines.append("")
    return lines


if __name__ == "__main__":
    main()
