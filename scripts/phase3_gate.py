"""Phase 3 gate: the Tier S reference posterior's runtime, convergence, SBC ranks and recovery.

Reads runs/<run>/reference.pt from fit_reference.py; plots go to runs/<run>/plots/.

uv run python scripts/phase3_gate.py runs/phase3_sbc-seed20261222
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from phase2_gate import BLUE, GRID, INK2, ORANGE, style  # noqa: E402

from golfpfn.models.bayes.tier_s import ReferenceModel  # noqa: E402
from golfpfn.sim.tier_s import GOLFER, latent_names  # noqa: E402
from golfpfn.tasks.generator import Generator  # noqa: E402
from golfpfn.tasks.schema import TARGETS, TaskBatch  # noqa: E402

BINS = 10
AVERAGES = ("carry", "total", "lateral", "total_lateral")
GATES = {"max_rhat": 1.01, "min_ess_bulk": 400, "min_ess_tail": 400}


def uniformity(ranks: np.ndarray, n_values: int) -> float:
    """Chi-square p-value that ranks in 0..n_values-1 are uniform, over BINS equal bins."""
    counts = np.bincount(ranks * BINS // n_values, minlength=BINS)
    return float(stats.chisquare(counts).pvalue)


def band(n: int) -> tuple[float, float]:
    """99% range of one bin's count under uniformity."""
    return stats.binom(n, 1 / BINS).ppf([0.005, 0.995])


def rank_panel(ax, ranks: np.ndarray, n_values: int, title: str) -> None:
    counts = np.bincount(ranks * BINS // n_values, minlength=BINS)
    low, high = band(len(ranks))
    ax.axhspan(low, high, color=GRID, zorder=0)
    ax.bar(np.arange(BINS), counts, width=0.86, color=BLUE, zorder=2)
    ax.set_title(title, fontsize=7)
    ax.set_xticks([])
    ax.grid(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.run / "reference.pt", weights_only=False)
    r, wall = saved["results"], saved["wall_s"]
    batch = TaskBatch.load(args.run / "tasks.pt")[r["task"]]
    manifest = __import__("json").loads((args.run / "manifest.json").read_text())
    generator = Generator.load(Path(manifest["experiment"]))
    model = ReferenceModel.for_generator(generator)
    names = latent_names(generator.sim.population)
    n_values = int(generator.experiment.reference["rank_draws"]) + 1
    n = len(r["task"])
    out = args.run / "plots"
    out.mkdir(exist_ok=True)
    style()
    lines = [f"Tier S reference posterior: {n} tasks ({args.run})", ""]

    # 1. Runtime.
    compile_s = r["compile_s"][r["compile_s"] > 0.5]
    sample = r["sample_s"]
    lines += [
        "Runtime (4 chains of 500 draws after 500 tuning, one process per task)",
        f"  compile, once per number of shots: median {np.median(compile_s):.0f} s, "
        f"max {compile_s.max():.0f} s ({len(compile_s)} models)",
        f"  sampling per task: median {np.median(sample):.1f} s, 90% {np.quantile(sample, 0.9):.1f}"
        f" s, max {sample.max():.1f} s",
        f"  predictive per task ({n_values - 1} draws, all candidates): "
        f"median {np.median(r['predictive_s']):.2f} s",
        f"  wall time {wall / 60:.1f} min for {n} tasks with {manifest['workers']} processes",
        "",
    ]

    # 2. Convergence.
    passed = (r["divergences"] == 0) & np.all(
        [r["max_rhat"] < GATES["max_rhat"]]
        + [r[k] > GATES[k] for k in ("min_ess_bulk", "min_ess_tail")],
        axis=0,
    )
    lines += [
        "Convergence, worst variable per task (golfer, lie, adaptation and every shot's delivery)",
        f"  divergent transitions: {int(r['divergences'].sum())} in "
        f"{int((r['divergences'] > 0).sum())} tasks",
        f"  max R-hat: median {np.median(r['max_rhat']):.4f}, worst {r['max_rhat'].max():.4f}",
        f"  min bulk ESS: median {np.median(r['min_ess_bulk']):.0f}, worst "
        f"{r['min_ess_bulk'].min():.0f}; min tail ESS: worst {r['min_ess_tail'].min():.0f}"
        f" (of {int(r['draws'][0])} draws)",
        f"  tasks passing R-hat < {GATES['max_rhat']}, ESS > {GATES['min_ess_bulk']}, no "
        f"divergences: {int(passed.sum())} of {n}",
        "",
    ]

    # 3. SBC ranks.
    p_latent = np.array([uniformity(r["latent_rank"][:, j], n_values) for j in range(len(names))])
    p_mean = np.array(
        [[uniformity(r["mean_rank"][:, c, j], n_values) for j in range(4)]
         for c in range(r["mean_rank"].shape[1])]
    )  # fmt: skip
    p_esg = np.array(
        [uniformity(r["esg_rank"][:, c], n_values) for c in range(r["esg_rank"].shape[1])]
    )
    p_all = np.concatenate([p_latent, p_mean.ravel(), p_esg])
    tests = len(p_all)
    inside = lambda x: float(((x >= 5) & (x < n_values - 5)).mean())  # noqa: E731
    lines += [
        f"Simulation-based calibration: rank of the truth among {n_values - 1} posterior draws, "
        f"chi-square over {BINS} bins",
        f"  {len(p_latent)} golfer latents: smallest p {p_latent.min():.3f} "
        f"({names[int(p_latent.argmin())]}); p < 0.01 for {int((p_latent < 0.01).sum())}",
        f"  golfer averages with each candidate ({p_mean.size}): smallest p {p_mean.min():.3f}",
        f"  expected SG with each candidate ({len(p_esg)}): p "
        + ", ".join(f"{p:.2f}" for p in p_esg),
        f"  {tests} tests; Bonferroni 5% threshold {0.05 / tests:.4f}; "
        f"below it: {int((p_all < 0.05 / tests).sum())}",
        f"  share of truths inside the central 90%: latents {inside(r['latent_rank']):.3f}, "
        f"averages {inside(r['mean_rank']):.3f}, expected SG {inside(r['esg_rank']):.3f}",
        "",
    ]
    fig, axes = plt.subplots(5, 6, figsize=(11, 8.5))
    for j, ax in enumerate(axes.ravel()):
        rank_panel(ax, r["latent_rank"][:, j], n_values, f"{names[j]}\np={p_latent[j]:.2f}")
    fig.suptitle(f"SBC ranks of golfer latents, {n} tasks; grey: 99% band under uniformity",
                 fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "1_sbc_latents.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 5, figsize=(10, 7))
    for c in range(4):
        for j in range(4):
            label = f"club {'A' if c == 0 else c}: {AVERAGES[j]}\np={p_mean[c, j]:.2f}"
            rank_panel(axes[c, j], r["mean_rank"][:, c, j], n_values, label)
        rank_panel(axes[c, 4], r["esg_rank"][:, c], n_values, f"E[SG]\np={p_esg[c]:.2f}")
    fig.suptitle("SBC ranks of each candidate's golfer averages and expected SG", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "2_sbc_candidates.png", dpi=150)
    plt.close(fig)

    # 4. Posterior predictive PIT of query shots.
    pit = r["pit"]  # (n, c, TARGETS, q)
    lines.append("Posterior predictive PIT of query shots, all candidates (within-task shots are")
    lines.append("  dependent, so no p-value): share in each tenth, ideal 0.10")
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 2.4))
    for t, name in enumerate(TARGETS):
        values = pit[:, :, t].ravel()
        share = np.histogram(values, bins=BINS, range=(0, 1))[0] / len(values)
        lines.append(f"  {name:14s}" + " ".join(f"{s:.3f}" for s in share))
        axes[t].bar(np.arange(BINS), share, width=0.86, color=BLUE)
        axes[t].axhline(0.1, color=INK2, lw=1)
        axes[t].set_title(name, fontsize=9)
        axes[t].set_xticks([])
    fig.tight_layout()
    fig.savefig(out / "3_pit_query_shots.png", dpi=150)
    plt.close(fig)
    lines.append("")

    # 5. Recovery: posterior mean against truth, and how much the data narrow the prior.
    kinds = np.array(["driver" if s == "driver" else "iron" for s in r["slot"]])
    prior_sd = np.zeros((n, len(names)))
    for kind in ("driver", "iron"):
        sd = model.gaussian.cov[kind].diag().sqrt().numpy()
        prior_sd[kinds == kind, : len(GOLFER)] = sd
    prior_sd[:, len(GOLFER)] = model.c.lie_sd
    prior_sd[:, len(GOLFER) + 1 :] = model.c.adaptation_sd
    shrink = 1 - (r["latent_sd"] / prior_sd) ** 2
    truth = batch.latent.numpy()
    lines.append("Recovery: posterior sd as a share of prior sd (median over tasks), and corr of")
    lines.append("  posterior mean with truth")
    for j, name in enumerate(names):
        ratio = np.median(r["latent_sd"][:, j] / prior_sd[:, j])
        corr = np.corrcoef(r["latent_mean"][:, j], truth[:, j])[0, 1]
        if j < len(GOLFER) + 1 or ratio < 0.9:
            lines.append(f"  {name:30s} sd ratio {ratio:.2f}   corr {corr:+.2f}")
    others = [j for j in range(len(GOLFER) + 1, len(names)) if np.median(shrink[:, j]) < 0.19]
    lines.append(f"  the other {len(others)} adaptation coefficients: sd ratio > 0.9 (prior only)")
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for j, ax in enumerate(axes.ravel()):
        for kind, colour in (("driver", BLUE), ("iron", ORANGE)):
            sel = kinds == kind
            ax.errorbar(truth[sel, j], r["latent_mean"][sel, j], yerr=r["latent_sd"][sel, j],
                        fmt="o", ms=2.5, lw=0.6, color=colour, alpha=0.7, label=kind)  # fmt: skip
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1)
        ax.set_title(names[j], fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Recovery: posterior mean and sd against the truth (SI units)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "4_recovery.png", dpi=150)
    plt.close(fig)

    # 6. What the reference says about candidates: expected SG gain over club A.
    gain_true = (batch.expected_sg[:, 1:] - batch.expected_sg[:, :1]).numpy().ravel()
    gain_post = (r["esg_mean"][:, 1:] - r["esg_mean"][:, :1]).ravel()
    lines += [
        "",
        "Expected SG of a candidate minus club A (per shot)",
        f"  true: sd {gain_true.std():.3f}; posterior mean: sd {gain_post.std():.3f}; "
        f"corr {np.corrcoef(gain_true, gain_post)[0, 1]:+.2f}",
        "  (the true gain includes Monte Carlo noise from 64 reference shots per club)",
    ]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.scatter(gain_true, gain_post, s=6, color=BLUE, alpha=0.6)
    lim = max(np.abs(gain_true).max(), np.abs(gain_post).max())
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1)
    ax.set_xlabel("true gain (strokes per shot)")
    ax.set_ylabel("posterior mean gain")
    ax.set_title("Candidate minus club A, expected SG", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "5_sg_gain.png", dpi=150)
    plt.close(fig)

    lines.append(f"\nPlots in {out}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
