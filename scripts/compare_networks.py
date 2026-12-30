"""Several networks on the same simulated sessions, in more than one simulator.

    uv run python scripts/compare_networks.py

A network does best on the simulator it was trained on, so the marks alone flatter the newest one.
This scores the Phase 8, v2 and v3 networks on the sets saved from both v2's and v3's simulator:
carry CRPS over changed candidates, how far the predicted carry gap is from the true one (root mean
square), and the share of the best possible gain got by picking the highest predicted strokes
gained. Differences are the newest network's minus v2's, with 95% intervals from resampling golfers.
The networks' own predictions, uncalibrated. Writes runs/compare_networks/report.md. Reported, not
marked (rules: "A world that is not its own" in docs/simulator_v3_results.md).
"""

from pathlib import Path

import torch
from v2_breakdown import SETS, scores

from golfpfn.config import load_yaml
from golfpfn.eval.scores import crps_bars
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.tasks.encoding import unchanged
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import YARD

NETWORKS = {"Phase 8": "phase8_tier_f_train", "v2": "v2_tier_f_train", "v3": "v3_tier_f_train"}
WORLDS = {"v3's simulator": "v3_marks.yaml", "v2's simulator": "v2_marks.yaml"}
RESAMPLES, SEED = 2000, 20300161
# From per-golfer sums `s`, candidates `n` and the golfers `k` drawn.
RULES = {
    "carry CRPS, yd": lambda s, n, k: s["crps"][k].sum(-1) / n[k].sum(-1),
    "carry gap off by, yd": lambda s, n, k: (s["square"][k].sum(-1) / n[k].sum(-1)).sqrt(),
    "share of best gain": lambda s, n, k: s["got"][k].sum(-1) / s["best"][k].sum(-1),
}


def measure(model: Trained, b, changed: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per golfer: sum of carry CRPS, sum of squared gap errors, gain got and best gain."""
    j = TARGETS.index("carry")
    bars = model.bars[j].to("cpu", torch.float64)
    logits = model.logits(b)[:, 1:, j].double().cpu()
    y = b.targets[:, 1:, :, j].double()
    crps = crps_bars(bars, logits.flatten(0, 1), y.flatten(0, 1)).mean(-1).view(logits.shape[:2])
    error, got, best = scores(model, b)
    return {
        "crps": torch.where(changed, crps / YARD, 0.0).sum(1),
        "square": torch.where(changed, error.cpu() ** 2, 0.0).sum(1),
        "got": got.cpu(),
        "best": best.cpu(),
    }


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    models = {k: Trained.load(RUNS / v / "best.pt", device) for k, v in NETWORKS.items()}
    lines = ["# Three networks on two simulators", ""]
    for world, marks in WORLDS.items():
        lines += [f"## {world}", "",
                  "| Set | Measure | Phase 8 | v2 | v3 | v3 minus v2 (95%) |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        sets = load_yaml(Path("configs/experiments") / marks)["sets"]
        for i, name in enumerate(SETS):
            b = load_run(RUNS / sets[name])
            changed = ~unchanged(b.query)[:, 1:]
            n = changed.sum(1).double()
            m = {k: measure(v, b, changed) for k, v in models.items()}
            g = make_generator(SEED, i)
            pick = torch.randint(b.n, (RESAMPLES, b.n), generator=g)
            whole = torch.arange(b.n)
            for label, rule in RULES.items():
                v = [float(rule(m[k], n, whole)) for k in NETWORKS]
                d = rule(m["v3"], n, pick) - rule(m["v2"], n, pick)
                low, high = d.quantile(torch.tensor([0.025, 0.975], dtype=d.dtype)).tolist()
                f = "{:.0%}" if label.startswith("share") else "{:.2f}"
                lines.append(f"| {name} | {label} | " + " | ".join(f.format(x) for x in v)
                             + f" | {low:+.3f} to {high:+.3f} |")  # fmt: skip
        lines.append("")
    out = RUNS / "compare_networks"
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
