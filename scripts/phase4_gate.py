"""Phase 4 gate: learning curves, and the PFN's NLL against its baselines and the reference.

For each tier, on its held-out validation tasks (validation.pt in the training run):
- the PFN;
- the no-context baseline: the same network trained with the shots hidden (prior predictive given
  the candidate's and club A's specs);
- club A unchanged: the PFN's own prediction for club A, used for every candidate.
On Tier S also against the exact reference posterior (Phase 3) on its 256 tasks, whose predictive
is binned on the PFN's bins from 99 posterior draws x 64 fresh shots per candidate.

NLL is per query shot, in nats, for densities in SI units (m; strokes for SG), so only differences
between methods on the same target mean anything.

uv run python scripts/phase4_gate.py
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from phase2_gate import BLUE, INK2, ORANGE, style  # noqa: E402

from golfpfn.models.bayes.tier_s import predictive  # noqa: E402
from golfpfn.models.pfn.train import Trained  # noqa: E402
from golfpfn.rng import make_generator  # noqa: E402
from golfpfn.tasks.encoding import unchanged  # noqa: E402
from golfpfn.tasks.generator import Generator  # noqa: E402
from golfpfn.tasks.schema import TARGETS, TaskBatch  # noqa: E402
from golfpfn.units import YARD  # noqa: E402

RUNS = Path("runs")
SHORT = {"carry": "carry", "total": "total", "lateral": "lateral", "total_lateral": "tot lat",
         "sg": "SG"}  # fmt: skip


def curves(runs: dict[str, Path], out: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    lines = ["Learning curves (validation NLL, mean over targets)"]
    for ax, tier in zip(axes, ("S", "F"), strict=True):
        for label, colour in (("PFN", BLUE), ("no context", ORANGE)):
            path = runs.get(f"{tier} {label}")
            if path is None or not (path / "metrics.jsonl").exists():
                continue
            rows = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
            steps = [r["step"] for r in rows]
            ax.plot(steps, [r["valid_nll"] for r in rows], color=colour, label=f"{label} valid")
            ax.plot(steps, [r["train_loss"] for r in rows], color=colour, lw=1, ls=":",
                    label=f"{label} train")  # fmt: skip
            best = min(rows, key=lambda r: r["valid_nll"])
            minutes = rows[-1]["seconds"] / 60
            lines.append(
                f"  Tier {tier} {label:10s} best {best['valid_nll']:.4f} at step "
                f"{best['step']} of {steps[-1]}; {minutes:.0f} min"
            )
        ax.set_title(f"Tier {tier}", fontsize=10)
        ax.set_xlabel("step")
        ax.set_ylabel("NLL per target (nats)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "1_learning_curves.png", dpi=150)
    plt.close(fig)
    return lines


def table(name: str, nll: dict[str, torch.Tensor], select: torch.Tensor) -> list[str]:
    """Mean NLL per target over the selected (task, candidate) cells, for each method."""
    head = f"  {name:42s}" + "".join(f"{SHORT[t]:>9s}" for t in TARGETS) + "     mean"
    rows = [head]
    for method, values in nll.items():
        v = values[select]  # (cells, q, targets)
        per = v.mean((0, 1))
        rows.append(f"    {method:40s}" + "".join(f"{x:9.3f}" for x in per) + f"{per.mean():9.3f}")
    return rows


def compare(tier: str, pfn: Path, base: Path | None) -> list[str]:
    valid = TaskBatch.load(pfn / "validation.pt")
    model = Trained.load(pfn / "best.pt")
    logits = model.logits(valid)
    nll = {"PFN": model.nll(logits, valid.targets),
           "club A unchanged (PFN's club A prediction)":
               model.nll(logits[:, :1].expand_as(logits), valid.targets)}  # fmt: skip
    if base is not None and (base / "best.pt").exists():
        baseline = Trained.load(base / "best.pt")
        hidden = dataclasses.replace(valid, context_mask=torch.zeros_like(valid.context_mask))
        nll["no context"] = baseline.nll(baseline.logits(hidden), valid.targets)
    n, c = valid.n, valid.query.shape[1]
    cand = torch.arange(c).expand(n, c)
    differs = ~unchanged(valid.query)
    two = valid.two_clubs[:, None].expand(n, c)
    lines = [f"Tier {tier}: {n} validation tasks, NLL per query shot (lower is better)"]
    lines += table("club A itself", nll, cand == 0)
    lines += table("other candidates, one-club context", nll, differs & ~two)
    lines += table("other candidates, two-club context", nll, differs & two)
    gain = nll["club A unchanged (PFN's club A prediction)"] - nll["PFN"]
    lines.append(
        f"  PFN over club A unchanged on changed candidates: {gain[differs].mean():+.4f} "
        "nats per shot per target"
    )
    # Calibration snapshot: PIT of every query shot (randomized at an atom).
    g = torch.Generator().manual_seed(0)
    pit = torch.stack(
        [
            b.to("cpu", torch.float64).cdf(
                logits[:, :, None, t].double(),
                valid.targets[..., t].double(),
                torch.rand(valid.targets[..., t].shape, generator=g, dtype=torch.float64),
            )
            for t, b in enumerate(model.bars)
        ],
        -1,
    )
    lines.append("  PFN PIT of query shots, share in each tenth (ideal 0.10):")
    for t, name in enumerate(TARGETS):
        share = torch.histc(pit[..., t].float(), bins=10, min=0, max=1) / pit[..., t].numel()
        lines.append(f"    {name:14s}" + " ".join(f"{s:.3f}" for s in share.tolist()))
    return lines


def against_reference(pfn: Path, reference: Path, out: Path) -> list[str]:
    saved = torch.load(reference / "reference.pt", weights_only=False)["results"]
    if "latent_thin" not in saved:
        return ["Reference run has no stored posterior draws; rerun scripts/fit_reference.py"]
    batch = TaskBatch.load(reference / "tasks.pt")[saved["task"]]
    manifest = json.loads((reference / "manifest.json").read_text())
    gen = Generator.load(Path(manifest["experiment"]))
    gen = dataclasses.replace(gen, experiment=dataclasses.replace(gen.experiment, query_shots=64))
    model = Trained.load(pfn / "best.pt")
    bars = [b.to("cpu", torch.float64) for b in model.bars]
    logits = model.logits(batch)
    nll_pfn = model.nll(logits, batch.targets)
    ref_logits = torch.zeros_like(logits, dtype=torch.float64)
    ref_esg = np.zeros(logits.shape[:2])
    ref_carry = np.zeros(logits.shape[:2])
    for i in range(batch.n):
        thin = torch.from_numpy(saved["latent_thin"][i])
        pred = predictive(gen, thin, batch.query[i], make_generator(9, 4, i))
        samples = pred["targets"].permute(1, 3, 0, 2).reshape(*logits.shape[1:3], -1)
        for t, b in enumerate(bars):
            ref_logits[i, :, t] = b.probs_from_samples(samples[:, t]).log()
        ref_esg[i] = pred["targets"][..., 4].mean((0, 2)).numpy()
        ref_carry[i] = pred["targets"][..., 0].mean((0, 2)).numpy()
    nll_ref = model.nll(ref_logits, batch.targets)
    lines = [f"Tier S, PFN against the exact reference posterior on {batch.n} Phase 3 tasks"]
    sel = torch.ones(logits.shape[:2], dtype=torch.bool)
    lines += table("all candidates", {"reference posterior (binned)": nll_ref, "PFN": nll_pfn},
                   sel)  # fmt: skip
    pfn_esg = bars[4].mean(logits[:, :, 4].double()).numpy()
    pfn_carry = bars[0].mean(logits[:, :, 0].double()).numpy()
    g_ref, g_pfn = ref_esg[:, 1:] - ref_esg[:, :1], pfn_esg[:, 1:] - pfn_esg[:, :1]
    carry_diff = (pfn_carry - ref_carry) / YARD
    agree = np.mean(ref_esg.argmax(1) == pfn_esg.argmax(1))
    lines += [
        f"  predictive mean carry, PFN minus reference: mean {carry_diff.mean():+.2f} yd, "
        f"sd {carry_diff.std():.2f} yd",
        f"  expected SG per shot, PFN minus reference: mean {np.mean(pfn_esg - ref_esg):+.4f}, sd "
        f"{np.std(pfn_esg - ref_esg):.4f}",
        f"  gain over club A: reference sd {g_ref.std():.4f}, PFN sd {g_pfn.std():.4f}, corr "
        f"{np.corrcoef(g_ref.ravel(), g_pfn.ravel())[0, 1]:+.2f}",
        f"  best candidate agrees with the reference's in {agree:.0%} of tasks",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    axes[0].scatter(ref_carry.ravel() / YARD, pfn_carry.ravel() / YARD, s=5, color=BLUE)
    axes[0].set_xlabel("reference mean carry (yd)")
    axes[0].set_ylabel("PFN mean carry (yd)")
    axes[1].scatter(g_ref.ravel(), g_pfn.ravel(), s=5, color=BLUE)
    axes[1].set_xlabel("reference E[SG] gain over club A")
    axes[1].set_ylabel("PFN E[SG] gain over club A")
    for ax in axes:
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1)
    fig.tight_layout()
    fig.savefig(out / "2_pfn_vs_reference.png", dpi=150)
    plt.close(fig)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, default=RUNS / "phase3_sbc-seed20261222")
    args = parser.parse_args()
    runs = {}
    for tier in ("s", "f"):
        runs[f"{tier.upper()} PFN"] = RUNS / f"phase4_tier_{tier}"
        runs[f"{tier.upper()} no context"] = RUNS / f"phase4_tier_{tier}-nocontext"
    out = RUNS / "phase4_gate"
    out.mkdir(parents=True, exist_ok=True)
    style()
    lines = curves(runs, out) + [""]
    for tier in ("S", "F"):
        if (runs[f"{tier} PFN"] / "best.pt").exists():
            lines += compare(tier, runs[f"{tier} PFN"], runs[f"{tier} no context"]) + [""]
    if (runs["S PFN"] / "best.pt").exists():
        lines += against_reference(runs["S PFN"], args.reference, out)
    lines.append(f"\nPlots in {out}")
    text = "\n".join(lines)
    (out / "gate.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
