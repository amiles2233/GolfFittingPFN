"""The one look at the 16 held-out Shanghai golfers: did the golfer changes help?

    uv run python scripts/holdout_check.py                      # rehearse on the 33 tuning golfers
    uv run python scripts/holdout_check.py --golfers holdout    # the real one, once

For each real golfer, each version of the simulator draws golfers of the same sex and handicap, who
hit as many shots with each club. Each real average is scored against the spread of simulated
averages: the gap from their mean, whether their 80% interval holds it, and CRPS, which rewards
being close and honestly spread (lower is better). Older versions run from their own commits.
Settings and pass marks, fixed before the look: configs/experiments/holdout_check.yaml.
"""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CONFIG = Path("configs/experiments/holdout_check.yaml")


def simulate(request: str) -> None:
    """Run inside one version's source tree: averages of simulated golfers, one file per request."""
    from golfpfn.rng import make_generator
    from golfpfn.sim.pipeline import Simulator
    from golfpfn.units import DEG, MPH, RPM, YARD

    job = json.loads(Path(request).read_text())
    sim, out = Simulator.load(), {}
    for golfer in job["golfers"]:
        g = make_generator(job["seed"], golfer["sid"])
        drawn = sim.population.sample(
            job["draws"], g, handicap=golfer["handicap"], female=golfer["female"]
        )
        for club, slot in job["clubs"].items():
            s = sim.swing(drawn, slot, job["shots"], g)
            values = {
                "clubspeed": s.delivery.club_speed.mean(1) / MPH,
                "attack": s.delivery.attack_angle.mean(1) / DEG,
                "smash": (s.launch.ball_speed / s.delivery.club_speed).mean(1),
                "launch": s.launch.launch_angle.mean(1) / DEG,
                "spin": s.launch.spin_rate.mean(1) / RPM,
                "carry": s.flight.carry.mean(1) / YARD,
            }
            for name, v in values.items():
                out[f"{golfer['sid']}|{club}|{name}"] = v.numpy()
    np.savez(job["out"], **out)


def crps(draws: np.ndarray, real: float) -> float:
    x = np.sort(draws)
    n = len(x)
    spread = (2 * np.arange(1, n + 1) - n - 1) @ x / n**2
    return float(np.abs(x - real).mean() - spread)


def run_version(sha: str | None, job: dict, folder: Path) -> dict[str, np.ndarray]:
    """Simulated averages from the working tree, or from the source at `sha`."""
    name = sha or "now"
    root = Path.cwd()
    if sha:
        root = folder / sha
        tar = subprocess.run(["git", "archive", sha], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(root, filter="data")
    request, out = folder / f"{name}.json", folder / f"{name}.npz"
    request.write_text(json.dumps(job | {"out": str(out)}))
    env = os.environ | {"PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "3"}
    command = [sys.executable, str(Path(__file__).resolve()), "--simulate", str(request)]
    subprocess.run(command, check=True, env=env, cwd=root)
    with np.load(out) as f:
        return {k: f[k] for k in f.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golfers", choices=("tune", "holdout"), default="tune")
    parser.add_argument("--simulate", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.simulate:
        return simulate(args.simulate)

    from golfpfn.config import load_yaml
    from golfpfn.eval.holdout import Split
    from golfpfn.tasks.run import file_hash, start_run

    st = load_yaml(CONFIG)
    split = Split.load(st["split"])
    if file_hash(Path(st["file"])) != split.data_hash:
        raise ValueError(f"{st['file']} is not the file the split was drawn from")
    if args.golfers == "holdout":
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        if dirty.stdout.strip():
            raise SystemExit("commit first: the pass marks and simulator must be fixed in git")
    # Refuses if the run exists, so the holdout cannot be scored twice by accident.
    info = {"kind": "holdout_check", "golfers": args.golfers, "experiment": str(CONFIG)}
    run = start_run(f"holdout_check-{args.golfers}-seed{st['seed']}", info, args.golfers == "tune")

    with Path(st["file"]).open(encoding="utf-8-sig") as f:
        cells = [r for r in csv.DictReader(f) if r["phase"] == "A" and r["club"] in st["clubs"]]
    ids = split.keep({int(r["sid"]) for r in cells}, args.golfers)
    cells = [r for r in cells if int(r["sid"]) in ids]
    golfers = {
        int(r["sid"]): {
            "sid": int(r["sid"]),
            "handicap": float(r["handicap"]),
            "female": r["gender"] == "F",
        }
        for r in cells
    }
    job = {k: st[k] for k in ("seed", "draws", "shots", "clubs")}
    job["golfers"] = [golfers[i] for i in sorted(golfers)]
    with tempfile.TemporaryDirectory() as folder:
        with ThreadPoolExecutor(len(st["versions"])) as pool:
            jobs = {
                k: pool.submit(run_version, v, job, Path(folder)) for k, v in st["versions"].items()
            }
            sims = {k: j.result() for k, j in jobs.items()}

    names = ("clubspeed", "attack", "smash", "launch", "spin", "carry")
    groups = {"driver": ["Driver"], "irons": [c for c in st["clubs"] if c != "Driver"]}
    # score[version][group, quantity] = one row per golfer: gap, CRPS, held by the 80% interval
    score = {v: {} for v in sims}
    for v, draws in sims.items():
        for group, clubs in groups.items():
            for q in names:
                rows = {i: [] for i in sorted(ids)}
                for r in cells:
                    if r["club"] in clubs:
                        d, real = draws[f"{int(r['sid'])}|{r['club']}|{q}"], float(r[q])
                        lo, hi = np.quantile(d, [0.1, 0.9])
                        rows[int(r["sid"])].append(
                            [d.mean() - real, crps(d, real), lo <= real <= hi]
                        )
                score[v][group, q] = np.array([np.mean(x, axis=0) for x in rows.values()])

    lines = [f"# {len(ids)} {args.golfers} golfers: simulated against real", ""]
    lines += ["Gap: simulated minus real, mean over golfers. CRPS: lower is better.", ""]
    head = ["Club", "Quantity", *(f"{m}, {v}" for m in ("Gap", "CRPS", "In 80%") for v in sims)]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key in score["now"]:
        digits = {"smash": 3, "spin": 0}.get(key[1], 1)
        cols = [f"{score[v][key][:, 0].mean():+.{digits}f}" for v in sims]
        cols += [f"{score[v][key][:, 1].mean():.{max(digits, 1) + (digits > 0)}f}" for v in sims]
        cols += [f"{score[v][key][:, 2].mean():.0%}" for v in sims]
        lines.append("| " + " | ".join([*key, *cols]) + " |")

    lines += ["", f"## Pass marks: now against {st['baseline']}", ""]
    base, now = score[st["baseline"]], score["now"]
    # CRPS now over CRPS before, averaged over quantities on the log scale; golfers resampled.
    pick = np.random.default_rng(st["seed"]).integers(len(ids), size=(4000, len(ids)))
    for group, mark in st["pass"]["crps_ratio"].items():
        a, b = (np.stack([s[group, q][:, 1] for q in names]) for s in (base, now))
        ratio = np.log(b[:, pick].mean(-1) / a[:, pick].mean(-1)).mean(0)
        each = b.mean(1) / a.mean(1)
        point, worst = np.log(each).mean(), int(each.argmax())
        lo, hi = np.exp(np.quantile(ratio, [0.05, 0.95]))
        ok = hi < mark
        lines.append(f"- {group}, CRPS ratio {np.exp(point):.2f} (90%: {lo:.2f} to {hi:.2f}); "
                     f"mark: all of it below {mark}: {'pass' if ok else 'FAIL'}")  # fmt: skip
        limit = st["pass"]["worst_crps_ratio"]
        lines.append(f"- {group}, worst single ratio {each[worst]:.2f} ({names[worst]}); mark: "
                     f"below {limit}: {'pass' if each[worst] < limit else 'FAIL'}")  # fmt: skip
    for group, q in (k.split() for k in st["pass"]["smaller_gap"]):
        a, b = (abs(s[group, q][:, 0].mean()) for s in (base, now))
        lines.append(f"- {group} {q}, size of mean gap {a:.1f} to {b:.1f}; mark: smaller: "
                     f"{'pass' if b < a else 'FAIL'}")  # fmt: skip
    low, high = st["pass"]["coverage"]
    for group in groups:
        c = np.mean([now[group, q][:, 2].mean() for q in names])
        lines.append(f"- {group}, 80% intervals hold {c:.0%}; mark: {low:.0%} to {high:.0%}: "
                     f"{'pass' if low <= c <= high else 'FAIL'}")  # fmt: skip
    text = "\n".join(lines)
    (run / "report.md").write_text(text + "\n")
    print(text)
    print(f"written to {run}")


if __name__ == "__main__":
    main()
