"""Phase 2 gate: emulator error bound, generator throughput, prior predictive plots.

uv run python scripts/phase2_gate.py      # about a minute; plots in runs/phase2_gate/plots/
"""

import argparse
import dataclasses
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from golfpfn.rng import make_generator  # noqa: E402
from golfpfn.sim.flight import FlightParams, fly  # noqa: E402
from golfpfn.sim.impact import Launch  # noqa: E402
from golfpfn.sim.pipeline import Simulator  # noqa: E402
from golfpfn.sim.surrogate import FlightSurrogate, sample_domain  # noqa: E402
from golfpfn.tasks.encoding import SPEC_FIELDS  # noqa: E402
from golfpfn.tasks.generator import Experiment, Generator, Tier  # noqa: E402
from golfpfn.tasks.run import generate, load_run  # noqa: E402
from golfpfn.units import DEG, YARD  # noqa: E402

EXPERIMENT = Path("configs/experiments/phase2_smoke.yaml")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
OUTPUTS = ("carry", "lateral", "total", "total_lateral")


def style() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def emulator_bound() -> list[str]:
    surrogate, params = FlightSurrogate.load(), FlightParams.load()
    sim = Simulator.load()
    launches = []
    for i, slot in enumerate(("driver", "4i", "7i", "9i")):
        g = make_generator(1, 4, i)
        launches.append(sim.swing(sim.population.sample(2500, g), slot, 2, g).launch)
    pop = Launch(
        **{k: torch.cat([getattr(x, k).flatten(0, 1) for x in launches]) for k in vars(launches[0])}
    )
    inside = surrogate.inside(pop)
    pop = Launch(**{k: getattr(pop, k)[inside] for k in vars(pop)})
    lines = [
        f"Emulator error vs the ODE, yd (population: {inside.double().mean():.1%} of shots inside "
        "the domain)",
        f"  {'':24s}{'median':>8s}{'99%':>8s}{'max':>8s}",
    ]
    for label, launch in (
        ("uniform over domain", sample_domain(20_000, make_generator(1, 5))),
        ("prior's shots", pop),
    ):
        f, p = fly(launch, params), surrogate.predict(launch)
        for k in OUTPUTS:
            e = (p[k] - getattr(f, k)).abs() / YARD
            q = torch.quantile(e, torch.tensor([0.5, 0.99], dtype=e.dtype))
            lines.append(f"  {label + ', ' + k:24s}{q[0]:8.2f}{q[1]:8.2f}{e.max():8.2f}")
    return lines


def throughput(workers: int) -> tuple[list[str], Path]:
    exp = Experiment.load(EXPERIMENT)
    small = dataclasses.replace(exp, tasks_per_shard=256)
    lines = ["Task generation, tasks/s (one thread unless stated)"]
    torch.set_num_threads(1)
    for label, tier in (
        ("Tier S", Tier.load("tier_s")),
        ("Tier F, emulator", Tier.load("tier_f")),
        ("Tier F, ODE flight", dataclasses.replace(Tier.load("tier_f"), flight="ode")),
    ):
        gen = Generator.build(small, tier)
        t0 = time.perf_counter()
        gen.shard(0)
        lines.append(f"  {label:32s}{256 / (time.perf_counter() - t0):8.0f}")
    torch.set_num_threads(os.cpu_count() or 1)
    run, rate = generate(EXPERIMENT, workers, name="phase2_gate", overwrite=True)
    total = exp.shards * exp.tasks_per_shard
    lines.append(
        f"  {'Tier F, emulator, ' + str(workers) + ' processes':32s}{rate:8.0f}"
        f"  ({total} tasks, startup included)"
    )
    shots = exp.context_shots[1] * (1 + exp.p_two_clubs) + exp.candidates * (
        exp.query_shots + exp.reference_shots
    )
    lines.append(f"  about {shots:.0f} simulated shots per task, most of them for the queries")
    return lines, run


def plots(run: Path) -> list[str]:
    b = load_run(run)
    exp = Experiment.load(EXPERIMENT)
    slots = list(exp.slots)
    out = run / "plots"
    out.mkdir(exist_ok=True)
    driver = b.slot == slots.index("driver")
    yd = b.targets[..., :4] / YARD
    lines = [f"Prior predictive, {b.n} Tier F tasks ({out})"]

    # 1. Distance with club A, by slot.
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharey=False)
    for ax, (i, slot) in zip(axes.flat, enumerate(slots), strict=False):
        sel = b.slot == i
        carry, total = yd[sel, 0, :, 0].flatten(), yd[sel, 0, :, 1].flatten()
        bins = torch.linspace(0, float(total.quantile(0.995)) + 10, 40).numpy()
        ax.hist(carry.numpy(), bins=bins, histtype="step", color=BLUE, linewidth=2, label="carry")
        ax.hist(total.numpy(), bins=bins, histtype="step", color=ORANGE, linewidth=2, label="total")
        ax.set_title(f"{slot}  (median carry {carry.median():.0f} yd)")
        ax.set_xlabel("yd")
        lines.append(
            f"  {slot:6s} carry median {carry.median():5.0f} yd, IQR "
            f"{carry.quantile(0.25):4.0f}-{carry.quantile(0.75):4.0f}; "
            f"total median {total.median():4.0f}"
        )
    axes.flat[-1].axis("off")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("True carry and total with club A, all prior golfers", color=INK)
    fig.tight_layout()
    fig.savefig(out / "1_distance_by_slot.png", dpi=150)
    plt.close(fig)

    # 2. Where the ball stops, offline, and per-shot strokes gained.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    iron7 = b.slot == slots.index("7i")
    for sel, color, label in ((driver, BLUE, "driver"), (iron7, ORANGE, "7-iron")):
        off = yd[sel, 0, :, 3].flatten().clamp(-80, 80)
        a1.hist(off.numpy(), bins=60, histtype="step", color=color, density=True, label=label)
        sg = b.targets[sel, 0, :, 4].flatten()
        a2.hist(sg.numpy(), bins=60, histtype="step", color=color, density=True, label=label)
        lines.append(
            f"  {label:7s} offline sd {yd[sel, 0, :, 3].std():.1f} yd; SG per shot mean "
            f"{sg.mean():+.2f}, sd {sg.std():.2f}, 5% {sg.quantile(0.05):+.2f}"
        )
    a1.set(title="Final offline with club A (clipped at 80 yd)", xlabel="yd, right positive")
    a2.set(title="Strokes gained per shot with club A", xlabel="strokes vs PGA TOUR baseline")
    a1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "2_offline_and_sg.png", dpi=150)
    plt.close(fig)

    # 3. Expected SG with club A against handicap.
    fig, ax = plt.subplots(figsize=(6, 4))
    for sel, color, label in ((driver, BLUE, "driver"), (~driver, ORANGE, "irons")):
        ax.scatter(
            b.handicap[sel].numpy(),
            b.expected_sg[sel, 0].numpy(),
            s=8,
            color=color,
            alpha=0.35,
            linewidths=0,
            label=label,
        )
        r = torch.corrcoef(torch.stack([b.handicap[sel], b.expected_sg[sel, 0]]))[0, 1]
        lines.append(f"  {label:7s} corr(handicap, E[SG] club A) {r:+.2f}")
    ax.set(
        title="Expected strokes gained per shot with club A", xlabel="handicap", ylabel="strokes"
    )
    ax.legend(loc="lower left", markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "3_sg_vs_handicap.png", dpi=150)
    plt.close(fig)

    # 4. How much a candidate changes things.
    gain = b.expected_sg[:, 1:] - b.expected_sg[:, :1]
    dcarry = (b.reference_mean[:, 1:, 0] - b.reference_mean[:, :1, 0]) / YARD
    loft = (
        b.query[:, 1:, SPEC_FIELDS.index("loft")] - b.query[:, :1, SPEC_FIELDS.index("loft")]
    ) / DEG
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for sel, color, label in ((driver, BLUE, "driver"), (~driver, ORANGE, "irons")):
        a1.hist(
            gain[sel].flatten().numpy(),
            bins=60,
            histtype="step",
            color=color,
            density=True,
            label=label,
        )
        a2.scatter(
            loft[sel].flatten().numpy(),
            dcarry[sel].flatten().numpy(),
            s=6,
            color=color,
            alpha=0.3,
            linewidths=0,
            label=label,
        )
        g = gain[sel].flatten()
        x, y = loft[sel].flatten(), dcarry[sel].flatten()
        moved = x != 0
        slope = (x[moved] * y[moved]).sum() / (x[moved] ** 2).sum()
        lines.append(
            f"  {label:7s} carry change per degree of added loft, other specs mixed in: "
            f"{slope:+.1f} yd"
        )
        lines.append(
            f"  {label:7s} E[SG] candidate - club A: sd {g.std():.3f}, |gain| > 0.1 in "
            f"{(g.abs() > 0.1).double().mean():.0%} (includes Monte Carlo noise, sd about 0.09)"
        )
    a1.set(title="Expected SG, candidate minus club A", xlabel="strokes per shot")
    a2.set(
        title="Mean carry change against loft change",
        xlabel="loft change, deg",
        ylabel="carry change, yd (64-shot means)",
    )
    a1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "4_candidate_effects.png", dpi=150)
    plt.close(fig)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    style()
    report = emulator_bound()
    lines, run = throughput(args.workers)
    report += [""] + lines + [""] + plots(run)
    text = "\n".join(report)
    (run / "gate.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
