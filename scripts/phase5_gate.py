"""Phase 5 gate: evaluate the Phase 4 PFNs on held-out tasks, under the base prior and five prior
shifts, and (Tier S) against the exact reference posterior. One report per evaluation set in
runs/phase5_gate/<set>/, and a summary in runs/phase5_gate/gate.txt.

Generate the sets first (scripts/generate_tasks.py on configs/experiments/phase5_*.yaml, with
--shift for each of configs/shifts/), then:

uv run python scripts/phase5_gate.py

The same evaluation for later models: --prefix phase7 reads configs/experiments/phase7_tier_*.yaml
and phase7_reference.yaml, their task runs, and writes runs/phase7_gate/; pass --pfn, --baseline
and --reference for that phase's runs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from golfpfn.eval.report import against_reference, evaluate, write_report  # noqa: E402
from golfpfn.eval.shift import load_shift, shift_names  # noqa: E402
from golfpfn.models.pfn.train import Trained  # noqa: E402
from golfpfn.tasks.generator import Generator  # noqa: E402
from golfpfn.tasks.run import load_run  # noqa: E402
from golfpfn.tasks.schema import TaskBatch  # noqa: E402

RUNS = Path("runs")


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pfn", default="phase4_tier_{tier}-long", help="run name pattern")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--baseline", default="phase4_tier_{tier}-nocontext")
    parser.add_argument("--reference", type=Path, default=RUNS / "phase3_sbc-seed20261222")
    parser.add_argument(
        "--reference-tasks", type=Path, default=RUNS / "phase5_reference-seed20261222"
    )
    parser.add_argument("--tiers", default="sf")
    parser.add_argument("--prefix", default="phase5", help="configs and runs: <prefix>_tier_*")
    parser.add_argument("--out", help="folder under runs/; default <prefix>_gate")
    args = parser.parse_args()
    out = RUNS / (args.out or f"{args.prefix}_gate")
    summary: dict = {}
    for tier in args.tiers:
        pfn_run = RUNS / args.pfn.format(tier=tier)
        pfn = Trained.load(pfn_run / args.checkpoint, device())
        base_run = RUNS / args.baseline.format(tier=tier)
        baseline = Trained.load(base_run / "best.pt", device()) if base_run.exists() else None
        experiment = Path(f"configs/experiments/{args.prefix}_tier_{tier}.yaml")
        gen = Generator.load(experiment)
        seed = gen.experiment.seed
        slot_names = list(gen.experiment.slots)
        for shift in [None, *shift_names()]:
            name = f"{args.prefix}_tier_{tier}-seed{seed}" + (f"-{shift}" if shift else "")
            if not (RUNS / name / "tasks").exists():
                print(f"skipping {name}: not generated")
                continue
            batch = load_run(RUNS / name)
            label = shift or "base prior"
            print(f"Tier {tier.upper()}, {label}: {batch.n} tasks", flush=True)
            metrics = evaluate(pfn, baseline, batch, slot_names)
            notes = [
                f"PFN: `{pfn_run / args.checkpoint}`. No-context baseline: `{base_run}/best.pt`.",
                f"Tasks: `runs/{name}` ({batch.n} tasks, experiment `{experiment}`).",
                f"Prior: {load_shift(shift)['description'] if shift else 'the training prior'}.",
            ]
            if tier == "s" and shift is None and args.reference.exists():
                saved = torch.load(args.reference / "reference.pt", weights_only=False)["results"]
                tasks = args.reference_tasks
                all_ref = (
                    load_run(tasks)
                    if (tasks / "tasks").exists()
                    else TaskBatch.load(args.reference / "tasks.pt")
                )  # a reference run made by fit_reference.py keeps its own tasks
                ref_batch = all_ref[saved["task"]]
                ref_gen = Generator.load(Path(f"configs/experiments/{args.prefix}_reference.yaml"))
                print("  against the reference posterior", flush=True)
                metrics["reference"] = against_reference(pfn, baseline, ref_batch, saved, ref_gen)
            write_report(metrics, out / name, f"Tier {tier.upper()}, {label}", notes)
            summary[(tier, label)] = json.loads((out / name / "metrics.json").read_text())

    lines = summarize(summary)
    if summary:
        plot(summary, out)
    text = "\n".join(lines)
    (out / "gate.txt").write_text(text + "\n")
    print(text)


def summarize(summary: dict) -> list[str]:
    lines = ["Phase 5 gate. Changed candidates; regret in strokes per shot (SE).", ""]
    head = (f"{'tier/prior':28s} {'NLL PFN':>8s} {'clubA':>7s} {'noctx':>7s} | {'CRPS carry':>10s} "
            f"{'SG':>7s} | {'cov80 carry':>11s} {'SG':>6s} | {'regret PFN':>15s} {'keep A':>15s} "
            f"{'population':>15s} | {'captured':>8s}")  # fmt: skip
    lines += [head, "-" * len(head)]
    for (tier, label), m in summary.items():
        s = m["scores"]
        nll = {k: np.mean(list(v["nll"].values())) for k, v in s.items()}
        cov = m["calibration"]["coverage"]["changed candidates"]
        r = m["regret"]["all"]
        pop = r.get("no context (best for the population)", {"mean": float("nan"), "se": 0})
        lines.append(
            f"{tier.upper() + ' ' + label:28s} {nll['PFN']:8.4f} {nll['club A unchanged']:7.4f} "
            f"{nll.get('no context', float('nan')):7.4f} | {s['PFN']['crps']['carry']:10.2f} "
            f"{s['PFN']['crps']['sg']:7.4f} | {cov['carry']['0.8']:11.3f} "
            f"{cov['sg']['0.8']:6.3f} | "
            f"{r['PFN']['mean']:.4f} ({r['PFN']['se']:.4f}) {r['keep club A']['mean']:.4f} "
            f"({r['keep club A']['se']:.4f}) {pop['mean']:.4f} ({pop['se']:.4f}) | "
            f"{r['PFN']['captured']:8.0%}"
        )
    ref = summary.get(("s", "base prior"), {}).get("reference")
    if ref:
        lines += ["", f"Tier S against the exact reference posterior ({ref['tasks']} tasks):",
                  "  Cramér distance (noise-corrected), carry yd / SG strokes:"]  # fmt: skip
        for name, vals in ref["cramer"].items():
            lines.append(f"    {name:34s} {vals[0]:.4f} / {vals[-1]:.5f}")
        lines.append("  Regret (SE), share of best gain:")
        for rule, r in ref["regret"].items():
            lines.append(f"    {rule:38s} {r['mean']:.4f} ({r['se']:.4f})  {r['captured']:4.0%}")
        lines.append("  Regret minus the PFN's, paired (SE):")
        for rule, (d, se) in ref["regret_minus_pfn"].items():
            lines.append(f"    {rule:38s} {d:+.4f} ({se:.4f})")
        lines.append(
            f"  PFN picks the reference's candidate in {ref['pfn_agrees_with_reference']:.0%} "
            "of tasks"
        )
    return lines


def plot(summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    rules = [("PFN", "#2a6fdb"), ("no context (best for the population)", "#e3872d"),
             ("keep club A", "#8a8a8a")]  # fmt: skip
    for ax, tier in zip(axes, "sf", strict=True):
        keys = [k for k in summary if k[0] == tier]
        if not keys:
            continue
        x = np.arange(len(keys))
        for j, (rule, color) in enumerate(rules):
            vals = [summary[k]["regret"]["all"].get(rule, {}).get("mean", np.nan) for k in keys]
            ses = [summary[k]["regret"]["all"].get(rule, {}).get("se", 0) for k in keys]
            ax.bar(x + (j - 1) * 0.27, vals, 0.25, yerr=ses, color=color, label=rule)
        ax.set_xticks(x, [k[1] for k in keys], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"Tier {tier.upper()}", fontsize=10)
    axes[0].set_ylabel("regret (strokes per shot)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "regret_by_prior.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
