"""Session-size study: the exact Tier S posterior's picks from sessions of several designs.

Fits the reference posterior to every task's session under each design in the study config
(src/golfpfn/eval/session_size.py) in worker processes of four chains each, one design at a time,
saving runs/<name>/design_<design>.pt as each finishes; a rerun skips designs already saved. Then
prints and writes report.md: regret, share of the best gain over club A and paired differences,
next to the Phase 3 sessions (10-25 shots, the Phase 5 "reference posterior, ideal layout" rule),
and, for designs that hit the candidates, the plain-average baseline: each club's own shots
averaged, the same sessions regenerated from their seeds (no sampling).

uv run python scripts/session_size.py configs/experiments/session_size.yaml --workers 3
uv run python scripts/session_size.py configs/experiments/session_size.yaml --report-only
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch

from golfpfn.eval.regret import paired_difference, regret
from golfpfn.eval.session_size import Generator, Study, decide, fit, init_worker, plain_pick
from golfpfn.models.bayes.run import stack
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, git_state, start_run
from golfpfn.tasks.run import load_run


def phase3_picks(st: Study, n: int) -> torch.Tensor:
    """The Phase 3 sessions' picks: saved reference draws, the same decision rule."""
    saved = torch.load(RUNS / "phase3_sbc-seed20261222" / "reference.pt", weights_only=False)
    res = saved["results"]
    gen = Generator.load(Path("configs/experiments") / f"{st.tasks_from}.yaml")
    batch = load_run(RUNS / st.run, tasks=n)
    assert list(res["task"][:n]) == list(range(n))
    picks = []
    for i in range(n):
        thin = torch.from_numpy(res["latent_thin"][i])
        esg = decide(gen, thin, batch.query[i], st.decision_shots, make_generator(st.seed, 999, i))
        picks.append(int(esg.argmax()))
    return torch.tensor(picks)


def plain_picks(st: Study, j: int, n: int) -> torch.Tensor:
    """Design j's plain-average picks, on the very sessions the reference posterior saw."""
    gen = Generator.load(Path("configs/experiments") / f"{st.tasks_from}.yaml")
    batch = load_run(RUNS / st.run, tasks=n)
    d = st.designs[j]
    return torch.tensor([
        plain_pick(gen, batch.latent[i], batch.query[i], d, st.probe_multiple,
                   make_generator(st.seed, j, i))
        for i in range(n)
    ])  # fmt: skip


def report(run: Path, st: Study, n: int) -> None:
    batch = load_run(RUNS / st.run, tasks=n)
    true_sg, se = batch.true_sg[:n], batch.true_sg_diff_se[:n]
    rows: dict[str, dict] = {}
    picks: dict[str, torch.Tensor] = {}
    cache = run / "phase3_picks.pt"
    if not cache.exists():
        torch.save(phase3_picks(st, n), cache)
    picks["Phase 3 sessions (10-25 A)"] = torch.load(cache)
    rows["Phase 3 sessions (10-25 A)"] = {"shots": "10-25"}
    for d in st.designs:
        path = run / f"design_{d.name}.pt"
        if not path.exists():
            continue
        r = torch.load(path, weights_only=False)
        order = r["task"].argsort()
        picks[d.name] = torch.from_numpy(r["pick"][order]).long()
        rows[d.name] = {
            "shots": str(d.shots(batch.query.shape[1])),
            "sample_s": float(r["sample_s"].mean()),
            "divergent_tasks": int((r["divergences"] > 0).sum()),
            "max_rhat": float(r["max_rhat"].max()),
        }
        if d.candidates:
            cache = run / f"plain_{d.name}.pt"
            if not cache.exists():
                torch.save(plain_picks(st, st.designs.index(d), n), cache)
            picks[f"{d.name}, plain average"] = torch.load(cache)
            rows[f"{d.name}, plain average"] = {"shots": rows[d.name]["shots"]}
    base = "A25" if "A25" in picks else next(iter(picks))
    head = (
        f"| Design | Shots | Regret (SE) | Share of best gain | Picks the best | vs {base} (SE) |"
    )
    head += " Sampling s | Divergent tasks |"
    lines = [f"# Session size, Tier S exact posterior ({n} golfers)", "", head, "|---" * 8 + "|"]
    out = {}
    for name, p in picks.items():
        r = regret(true_sg, se, p)
        d, dse = paired_difference(true_sg, p, picks[base])
        row = rows[name]
        out[name] = {**row, **r.as_dict(), "minus_" + base: [d, dse]}
        lines.append(
            f"| {name} | {row['shots']} | {r.mean:.4f} ({r.se:.4f}) | {r.captured:.0%} | "
            f"{r.best:.0%} | {d:+.4f} ({dse:.4f}) | {row.get('sample_s', float('nan')):.0f} | "
            f"{row.get('divergent_tasks', '')} |"
        )
    plain = [name for name in picks if name.endswith(", plain average")]
    if plain:
        lines += ["", "Reference posterior minus plain average, same sessions (regret, SE):"]
        for name in plain:
            design = name.removesuffix(", plain average")
            d, dse = paired_difference(true_sg, picks[design], picks[name])
            out[name]["posterior_minus_plain"] = [d, dse]
            lines.append(f"- {design}: {d:+.4f} ({dse:.4f})")
    r0 = regret(true_sg, se, torch.zeros(n).long())
    lines += ["", f"Keep club A: regret {r0.mean:.4f}. Best available gain over club A: "
              f"{r0.oracle_gain:+.4f} strokes per shot."]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    (run / "report.md").write_text(text + "\n")
    (run / "metrics.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("--workers", type=int, default=3, help="processes of 4 chains each")
    parser.add_argument("--tasks", type=int, help="first tasks only (default: the study's)")
    parser.add_argument("--designs", help="comma-separated subset, in this order")
    parser.add_argument("--name", help="run name; default session_size-seed<seed>")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    st = Study.load(args.study)
    n = args.tasks or st.tasks
    name = args.name or f"{args.study.stem}-seed{st.seed}"
    run = RUNS / name
    if not run.exists():
        start_run(name, {"kind": "session_size", "study": str(args.study), "seed": st.seed,
                         "tasks": n, "workers": args.workers})  # fmt: skip
    if not args.report_only:
        wanted = args.designs.split(",") if args.designs else [d.name for d in st.designs]
        index = {d.name: j for j, d in enumerate(st.designs)}
        context = mp.get_context("spawn")
        with context.Pool(
            args.workers, initializer=init_worker, initargs=(str(args.study),)
        ) as pool:
            for dname in wanted:
                path = run / f"design_{dname}.pt"
                if path.exists():
                    print(f"{dname}: already saved", flush=True)
                    continue
                t0 = time.perf_counter()
                results = pool.map(fit, [(index[dname], i) for i in range(n)], chunksize=1)
                wall = time.perf_counter() - t0
                saved = stack(sorted(results, key=lambda r: r["task"]))
                torch.save(saved | {"wall_s": wall, "git": git_state()}, path)
                print(f"{dname}: {n} tasks in {wall:.0f} s, divergent tasks "
                      f"{int((saved['divergences'] > 0).sum())}", flush=True)  # fmt: skip
    report(run, st, n)


if __name__ == "__main__":
    main()
