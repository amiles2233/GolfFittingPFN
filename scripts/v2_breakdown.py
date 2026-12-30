"""Old network against new on the same simulated sessions, by what kind of comparison it is.

    uv run python scripts/v2_breakdown.py                              # the marks' two networks
    uv run python scripts/v2_breakdown.py --model v2_rehearsal/best.pt

For each candidate that is not the golfer's own club: how far the network's predicted carry gap is
from the true one (root mean square, yards), and for each golfer the share of the best possible
gain got by picking the highest predicted strokes gained. Rows: the same head adjusted, another
head by how far apart the release years are (known or not), and whether the order of the shots was
told. No calibration is involved: these are the networks' own predictions. Writes
runs/v2_breakdown/report.md. Reported, not marked.
"""

import argparse
from pathlib import Path

import torch

from golfpfn.config import load_yaml
from golfpfn.eval.report import expected_sg
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import GAP_UNIT, predicted_gap
from golfpfn.runs import RUNS
from golfpfn.tasks.encoding import HIDEABLE, decode_clubs, decode_context, unchanged
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TaskBatch
from golfpfn.units import YARD

MARKS = Path("configs/experiments/v2_marks.yaml")
YEAR = HIDEABLE.index("year")
SETS = ("new prior", "old against new", "cold start", "as Phase 8")


def rows(b: TaskBatch) -> dict[str, torch.Tensor]:
    """Masks over candidates (n, c - 1), by kind of comparison."""
    q, d = decode_clubs(b.query), decode_context(b.context)
    other = ~q["same_head"][:, 1:]
    known = q["change_known"][:, 1:, YEAR]
    gap = q["change"][:, 1:, YEAR].abs()
    changed = ~unchanged(b.query)[:, 1:]
    told = (d["order_known"] & b.context_mask).any(1)[:, None].expand_as(other)
    return {
        "all": changed,
        "the same head, adjusted": changed & ~other,
        "another head, years within 5": changed & other & known & (gap <= 5),
        "another head, 6 to 15 years apart": changed & other & known & (gap > 5) & (gap <= 15),
        "another head, over 15 years apart": changed & other & known & (gap > 15),
        "another head, years unknown": changed & other & ~known,
        "shot order told": changed & told,
        "shot order not told": changed & ~told,
    }


def scores(model: Trained, b: TaskBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Error of the predicted carry gap (n, c - 1) in yards, the true gain of the club picked
    (n,), and the best gain there was (n,)."""
    logits = model.logits(b)
    predicted, _ = predicted_gap(model, logits)
    true = b.true_carry.double()
    error = predicted * GAP_UNIT / YARD - (true[:, 1:] - true[:, :1]) / YARD
    gain = b.true_sg.double() - b.true_sg[:, :1].double()
    got = gain[torch.arange(b.n), expected_sg(model, logits).argmax(-1)]
    return error, got, gain.max(1).values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="another new network, under runs/")
    parser.add_argument("--marks", type=Path, default=MARKS, help="whose sets and networks")
    parser.add_argument("--out", default="v2_breakdown", help="folder under runs/")
    args = parser.parse_args()
    st = load_yaml(args.marks)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    names = {"new": args.model or st["model"], "Phase 8": st["previous"]}
    models = {k: Trained.load(RUNS / v, device) for k, v in names.items()}
    lines = ["# Old network against new, on the same simulated sessions", "",
             f"New: `{names['new']}`. Old: `{names['Phase 8']}`, which is not told release years "
             "or shot order. The networks' own predictions, uncalibrated.", ""]  # fmt: skip
    for name in SETS:
        run = RUNS / st["sets"][name]
        if not (run / "tasks").exists():
            continue
        b = load_run(run)
        kinds = rows(b)
        s = {k: scores(m, b) for k, m in models.items()}
        true = b.true_carry.double()
        true_gap = (true[:, 1:] - true[:, :1]) / YARD
        head = ("| Comparison | Candidates | True carry gap, sd yd | Predicted gap off by, rms "
                "yd: new / Phase 8 | Share of best gain, golfers with such a candidate: new / "
                "Phase 8 |")  # fmt: skip
        lines += [f"## {name} ({b.n} golfers)", "", head, "|---|---|---|---|---|"]
        for kind, m in kinds.items():
            if m.sum() < 50:
                continue
            rms = {k: float(v[0][m].pow(2).mean().sqrt()) for k, v in s.items()}
            has = m.any(1)
            share = {k: float(v[1][has].sum() / v[2][has].sum()) for k, v in s.items()}
            lines.append(f"| {kind} | {int(m.sum())} | {float(true_gap[m].std()):.1f} | "
                         f"{rms['new']:.1f} / {rms['Phase 8']:.1f} | "
                         f"{share['new']:.0%} / {share['Phase 8']:.0%} |")  # fmt: skip
        lines.append("")
    out = RUNS / args.out
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (out / ("report.md" if args.model is None else "report-other.md")).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
