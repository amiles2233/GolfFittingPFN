"""Phase 5: score a trained PFN on a set of evaluation tasks and write the set's report.

Every number is against simulated truth: the held-out tasks' query shots (16 fresh shots per
candidate) for the predictive scores, and each candidate's expected strokes gained from 4096
paired shots (TaskBatch.true_sg) for the recommendations. Methods:
- PFN: the network's predictive for each candidate;
- no context: the same architecture trained with every shot hidden, i.e. the prior predictive given
  the clubs' specs; its recommendation is the best club for the population;
- club A unchanged: the PFN's prediction for club A, used for every candidate; it recommends club A.
On the Phase 3 tasks (Tier S) also the exact reference posterior (`against_reference`).

Distances are reported in yards, strokes gained in strokes per shot.
"""

import dataclasses
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from golfpfn.eval.regret import paired_difference, regret  # noqa: E402
from golfpfn.eval.scores import (  # noqa: E402
    coverage,
    cramer_bars_samples,
    cramer_two_samples,
    crps_bars,
    crps_samples,
    pit,
)
from golfpfn.models.pfn.train import Trained  # noqa: E402
from golfpfn.rng import make_generator  # noqa: E402
from golfpfn.sim.measurement import CHANNELS  # noqa: E402
from golfpfn.sim.readings import device_names  # noqa: E402
from golfpfn.tasks.encoding import decode_clubs, decode_context, unchanged  # noqa: E402
from golfpfn.tasks.generator import SESSIONS  # noqa: E402
from golfpfn.tasks.schema import TARGETS, TaskBatch  # noqa: E402
from golfpfn.units import YARD  # noqa: E402

SCALE = {"carry": YARD, "total": YARD, "lateral": YARD, "total_lateral": YARD, "sg": 1.0}
UNIT = {"carry": "yd", "total": "yd", "lateral": "yd", "total_lateral": "yd", "sg": "strokes"}
LEVELS = (0.5, 0.8, 0.95)
SG = TARGETS.index("sg")


def expected_sg(model: Trained, logits: torch.Tensor) -> torch.Tensor:
    """Predictive mean strokes gained (n, c)."""
    bars = model.bars[SG].to("cpu", torch.float64)
    return bars.mean(logits[:, :, SG].double().cpu())


def hidden(batch: TaskBatch) -> TaskBatch:
    return dataclasses.replace(batch, context_mask=torch.zeros_like(batch.context_mask))


def strata(batch: TaskBatch, slot_names: list[str]) -> dict[str, torch.Tensor]:
    """Masks over (task, candidate) for calibration by kind of task."""
    n, c = batch.query.shape[:2]
    per_task = {
        "driver": torch.tensor([slot_names[i] == "driver" for i in batch.slot.tolist()]),
        "irons": torch.tensor([slot_names[i] != "driver" for i in batch.slot.tolist()]),
        "one club in context": ~batch.two_clubs,
        "two clubs in context": batch.two_clubs,
        "10-17 shots": batch.context_mask.sum(-1) <= 17,
        "18-25 shots": batch.context_mask.sum(-1) >= 18,
    }
    for m in sorted(set(batch.monitor.tolist())):
        per_task[f"device {device_names()[m]}"] = batch.monitor == m
    if batch.session is not None:
        for d in sorted(set(batch.session.tolist())):
            per_task[f"session: {SESSIONS[d]}"] = batch.session == d
    h = batch.handicap
    if torch.isfinite(h).any():
        bands = {"handicap < 5": (-99, 5), "handicap 5-15": (5, 15),
                 "handicap 15-25": (15, 25), "handicap >= 25": (25, 99)}  # fmt: skip
        for label, (lo, hi) in bands.items():
            per_task[label] = (h >= lo) & (h < hi)
        per_task["women"] = batch.female.bool()
    seen = decode_context(batch.context)["mask"].any(1)  # (n, C): the session has the reading
    for label, c_ in (("spin", "spin_rate"), ("carry", "carry"), ("attack angle", "attack_angle")):
        has = seen[:, CHANNELS.index(c_)]
        if has.any() and not has.all():
            per_task |= {f"with {label}": has, f"without {label}": ~has}
    changed = ~unchanged(batch.query)
    q = decode_clubs(batch.query)
    kinds = {
        "same head, adjusted": q["same_head"] & changed,
        "another head": ~q["same_head"],
        "all changes known": q["change_known"].all(-1) & changed,
        "some changes unknown": ~q["change_known"].all(-1),
    }
    out = {"all candidates": torch.ones(n, c, dtype=torch.bool), "club A itself": ~changed,
           "changed candidates": changed}  # fmt: skip
    out |= {k: v[:, None].expand(n, c) for k, v in per_task.items()}
    if kinds["another head"].any():
        out |= {k: v for k, v in kinds.items() if v.any()}
    return out


def _crps(model: Trained, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(n, c, q, T) in display units."""
    n, c, q, _ = targets.shape
    cols = []
    for t, name in enumerate(TARGETS):
        lg = logits[:, :, t].reshape(n * c, -1)
        y = targets[..., t].reshape(n * c, q)
        cols.append(crps_bars(model.bars[t], lg, y).reshape(n, c, q) / SCALE[name])
    return torch.stack(cols, -1)


def evaluate(
    pfn: Trained, baseline: Trained | None, batch: TaskBatch, slot_names: list[str], seed: int = 0
) -> dict:
    """Scores, calibration and regret of one evaluation set."""
    if batch.true_sg is None:
        raise ValueError("evaluation tasks need true_sg (an experiment with truth_shots)")
    logits = pfn.logits(batch).float().cpu()
    masks = strata(batch, slot_names)
    changed = masks["changed candidates"]
    methods = {"PFN": (pfn, logits), "club A unchanged": (pfn, logits[:, :1].expand_as(logits))}
    if baseline is not None:
        methods["no context"] = (baseline, baseline.logits(hidden(batch)).float().cpu())

    out: dict = {"tasks": batch.n, "scores": {}, "calibration": {}, "regret": {}}
    for name, (model, lg) in methods.items():
        nll = model.nll(lg, batch.targets)  # (n, c, q, T)
        crps = _crps(model, lg, batch.targets)
        out["scores"][name] = {
            "nll": {t: float(nll[..., i][changed].mean()) for i, t in enumerate(TARGETS)},
            "crps": {t: float(crps[..., i][changed].mean()) for i, t in enumerate(TARGETS)},
        }

    g = make_generator(seed, 5)
    u = torch.rand(batch.targets.shape, generator=g, dtype=torch.float64)
    n, c, q, _ = batch.targets.shape
    pits = torch.stack(
        [
            pit(pfn.bars[t], logits[:, :, t].reshape(n * c, -1),
                batch.targets[..., t].reshape(n * c, q), u[..., t].reshape(n * c, q)
                ).reshape(n, c, q)
            for t in range(len(TARGETS))
        ],
        -1,
    )  # fmt: skip
    cal = out["calibration"]
    cal["pit_tenths"] = {
        t: (torch.histc(pits[..., i].float(), 10, 0, 1) / pits[..., i].numel()).tolist()
        for i, t in enumerate(TARGETS)
    }
    cal["coverage"] = {}
    for label, mask in masks.items():
        if mask.any():
            cal["coverage"][label] = {
                "rows": int(mask.sum()),
                **{t: coverage(pits[..., i][mask], LEVELS) for i, t in enumerate(TARGETS)},
            }

    picks = {"PFN": expected_sg(pfn, logits).argmax(-1), "keep club A": torch.zeros(n).long()}
    if baseline is not None:
        picks["no context (best for the population)"] = expected_sg(
            baseline, methods["no context"][1]
        ).argmax(-1)
    picks["random candidate"] = torch.randint(c, (n,), generator=g)
    kinds = {"all": torch.ones(n, dtype=torch.bool), "driver": masks["driver"][:, 0],
             "irons": masks["irons"][:, 0]}  # fmt: skip
    kinds |= {k: v[:, 0] for k, v in masks.items() if k.startswith("session: ")}
    for kind, sel in kinds.items():
        if sel.any():
            out["regret"][kind] = {
                rule: regret(batch.true_sg[sel], batch.true_sg_diff_se[sel], p[sel]).as_dict()
                for rule, p in picks.items()
            }
    out["regret_minus_pfn"] = {
        rule: paired_difference(batch.true_sg, p, picks["PFN"])
        for rule, p in picks.items()
        if rule != "PFN"
    }
    truth_gain = batch.true_sg[:, 1:] - batch.true_sg[:, :1]
    pfn_gain = expected_sg(pfn, logits)
    pfn_gain = pfn_gain[:, 1:] - pfn_gain[:, :1]
    keep = changed[:, 1:]
    out["gain_over_club_a"] = {
        "true_sd": float(truth_gain[keep].std()),
        "pfn_sd": float(pfn_gain[keep].std()),
        "corr": float(np.corrcoef(truth_gain[keep].numpy(), pfn_gain[keep].numpy())[0, 1]),
        "mc_se_median": float(batch.true_sg_diff_se[:, 0, 1:][keep].median()),
    }
    out["_pits"] = pits  # for the plot; dropped from metrics.json
    return out


def against_reference(
    pfn: Trained,
    baseline: Trained | None,
    batch: TaskBatch,
    saved: dict,
    gen,
    ideal_shots: int = 512,
) -> dict:
    """Tier S: the PFN against the exact reference posterior on the Phase 3 tasks.

    The reference predictive is 99 posterior draws x 64 fresh shots per candidate. Its Cramér
    distance to each method is corrected for the reference's own sampling noise, estimated from
    two halves of the draws. The reference's recommendation is made twice: from its predictive
    (the hole laid out from 64 shots of each simulated golfer, the definition the PFN was trained
    on) and with the hole laid out from many shots ("ideal layout", the definition of the truth).
    """
    from golfpfn.models.bayes.tier_s import golfers_from_latent, predictive, query_clubs

    gen64 = dataclasses.replace(
        gen, experiment=dataclasses.replace(gen.experiment, query_shots=64, truth_shots=ideal_shots)
    )
    logits = pfn.logits(batch).float().cpu()
    lg_methods = {"PFN": (pfn, logits), "club A unchanged": (pfn, logits[:, :1].expand_as(logits))}
    if baseline is not None:
        lg_methods["no context"] = (baseline, baseline.logits(hidden(batch)).float().cpu())
    n, c = batch.query.shape[:2]
    names = list(lg_methods)
    raw = torch.zeros(len(names), n, c, len(TARGETS), dtype=torch.float64)
    noise = torch.zeros(n, c, len(TARGETS), dtype=torch.float64)
    ref_crps = torch.zeros(n, c, len(TARGETS), dtype=torch.float64)
    esg_ref = torch.zeros(n, c, dtype=torch.float64)
    esg_ideal = torch.zeros(n, c, dtype=torch.float64)
    for i in range(n):
        thin = torch.from_numpy(saved["latent_thin"][i])
        pred = predictive(gen64, thin, batch.query[i], make_generator(9, 4, i))
        tg = pred["targets"]  # (draws, c, 64, T)
        d, q = tg.shape[0], tg.shape[2]
        samples = tg.permute(1, 3, 0, 2).reshape(c, len(TARGETS), d * q)  # draw-major
        h = d // 2
        noise[i] = cramer_two_samples(samples[..., : h * q], samples[..., h * q : 2 * h * q]) / 4
        ref_crps[i] = crps_samples(samples, batch.targets[i].permute(0, 2, 1)).mean(-1)
        for t in range(len(TARGETS)):
            for j, name in enumerate(names):
                model, lg = lg_methods[name]
                raw[j, i, :, t] = cramer_bars_samples(model.bars[t], lg[i, :, t], samples[:, t])
        esg_ref[i] = tg[..., SG].mean((0, 2))
        golfers = golfers_from_latent(gen64, thin)
        slot, clubs = query_clubs(batch.query[i], gen64.sim.catalogue)
        g = make_generator(9, 5, i)
        hole = torch.full((d,), torch.nan, dtype=torch.float64)
        if slot == "driver":
            m = gen64.holes.driver_multiple
            hole = m[torch.randint(len(m), (d,), generator=g)].double()
        ones = torch.ones(d, c, 4, dtype=torch.float64)
        mean_sg, *_ = gen64.truth(golfers, slot, clubs, (ones, hole, None), g)
        esg_ideal[i] = mean_sg.mean(0)
    scale = torch.tensor([SCALE[t] for t in TARGETS], dtype=torch.float64)
    out: dict = {"tasks": n, "cramer": {}, "regret": {}}
    out["cramer"]["reference noise (subtracted)"] = (noise / scale).mean((0, 1)).tolist()
    for j, name in enumerate(names):
        out["cramer"][name] = ((raw[j] - noise) / scale).mean((0, 1)).tolist()
    out["crps_reference"] = ((ref_crps - noise) / scale).mean((0, 1)).tolist()
    out["crps_pfn"] = _crps(pfn, logits, batch.targets).mean((0, 1, 2)).tolist()
    picks = {
        "PFN": expected_sg(pfn, logits).argmax(-1),
        "reference posterior": esg_ref.argmax(-1),
        "reference posterior, ideal layout": esg_ideal.argmax(-1),
        "keep club A": torch.zeros(n).long(),
    }
    if baseline is not None:
        picks["no context (best for the population)"] = expected_sg(
            baseline, lg_methods["no context"][1]
        ).argmax(-1)
    out["regret"] = {
        rule: regret(batch.true_sg, batch.true_sg_diff_se, p).as_dict() for rule, p in picks.items()
    }
    out["regret_minus_pfn"] = {
        rule: paired_difference(batch.true_sg, p, picks["PFN"])
        for rule, p in picks.items()
        if rule != "PFN"
    }
    out["pfn_agrees_with_reference"] = float(
        (picks["PFN"] == picks["reference posterior"]).double().mean()
    )
    if batch.session is not None:
        out["regret_by_session"] = {
            SESSIONS[d]: {
                rule: regret(batch.true_sg[sel], batch.true_sg_diff_se[sel], p[sel]).as_dict()
                for rule, p in picks.items()
            }
            for d in sorted(set(batch.session.tolist()))
            if (sel := batch.session == d).any()
        }
    pfn_esg = expected_sg(pfn, logits)
    gain = lambda e: (e[:, 1:] - e[:, :1]).flatten()  # noqa: E731
    out["esg_gain_corr_pfn_reference"] = float(
        np.corrcoef(gain(pfn_esg).numpy(), gain(esg_ref).numpy())[0, 1]
    )
    return out


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def _regret_table(rows: dict[str, dict]) -> list[str]:
    lines = [
        "| Rule | Regret (SE) | Gain over club A | Share of best gain | Picks the best | "
        "... on clear tasks | Keeps club A |",
        "|---|---|---|---|---|---|---|",
    ]
    for rule, r in rows.items():
        lines.append(
            f"| {rule} | {r['mean']:.4f} ({r['se']:.4f}) | {r['gain']:+.4f} | "
            f"{r['captured']:.0%} | {r['best']:.0%} | {r['best_decisive']:.0%} | "
            f"{r['keeps_a']:.0%} |"
        )
    any_row = next(iter(rows.values()))
    lines.append(
        f"\nBest available gain over club A: {any_row['oracle_gain']:+.4f} strokes per shot. "
        f"Clear tasks (best candidate ahead of the next by more than 2 Monte Carlo SE): "
        f"{any_row['decisive']:.0%}."
    )
    return lines


def write_report(metrics: dict, out: Path, title: str, notes: list[str]) -> None:
    """report.md, metrics.json and the PIT plot for one evaluation set."""
    out.mkdir(parents=True, exist_ok=True)
    pits = metrics.pop("_pits", None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    lines = [f"# {title}", "", *notes, ""]

    lines += [
        "## Predictive scores",
        "",
        "Changed candidates only (club A's own predictions are not a fitting question). "
        "Lower is better. NLL in nats per shot with densities in SI units, so only "
        "differences between methods mean anything; CRPS in the target's units.",
        "",
    ]
    header = "| Method | " + " | ".join(f"{t} NLL" for t in TARGETS) + " |"
    lines += [header, "|---" * (len(TARGETS) + 1) + "|"]
    for name, s in metrics["scores"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(s["nll"][t]) for t in TARGETS) + " |")
    lines.append("")
    header = "| Method | " + " | ".join(f"{t} CRPS ({UNIT[t]})" for t in TARGETS) + " |"
    lines += [header, "|---" * (len(TARGETS) + 1) + "|"]
    for name, s in metrics["scores"].items():
        lines.append(
            f"| {name} | " + " | ".join(_fmt(s["crps"][t], 2 if t != "sg" else 4) for t in TARGETS)
            + " |"
        )  # fmt: skip

    cov = metrics["calibration"]["coverage"]
    lines += ["", "## Calibration", "",
              "Share of true query shots inside the PFN's central 50%, 80% and 95% intervals "
              "(randomized at Tier F's topped-shot atom), all candidates:", "",
              "| Target | 50% | 80% | 95% |", "|---|---|---|---|"]  # fmt: skip
    for t in TARGETS:
        c = cov["all candidates"][t]
        lines.append(f"| {t} | " + " | ".join(f"{c[lv]:.3f}" for lv in LEVELS) + " |")
    lines += ["", "80% interval coverage by kind of task (ideal 0.800):", "",
              "| Stratum | Rows | " + " | ".join(TARGETS) + " |",
              "|---|---" + "|---" * len(TARGETS) + "|"]  # fmt: skip
    for label, c in cov.items():
        vals = " | ".join(f"{c[t][0.8]:.3f}" for t in TARGETS)
        lines.append(f"| {label} | {c['rows']} | {vals} |")

    lines += [
        "",
        "## Recommendations",
        "",
        "Regret: the true expected strokes gained per shot of the best of the four "
        "candidates minus that of the pick, from 4096 paired shots per candidate.",
        "",
    ]
    for kind, rows in metrics["regret"].items():
        lines += [f"### {kind.capitalize()}", "", *_regret_table(rows), ""]
    lines += ["Each rule's regret minus the PFN's, paired over the same tasks (SE):", ""]
    lines += [
        f"- {rule}: {d:+.4f} ({se:.4f})" for rule, (d, se) in metrics["regret_minus_pfn"].items()
    ]
    lines.append("")
    g = metrics["gain_over_club_a"]
    lines += [
        f"Gain of a changed candidate over club A: true sd {g['true_sd']:.4f}, PFN's predicted sd "
        f"{g['pfn_sd']:.4f}, correlation {g['corr']:+.2f} (Monte Carlo SE of the true gain, "
        f"median {g['mc_se_median']:.4f}).",
        "",
    ]

    ref = metrics.get("reference")
    if ref:
        lines += [
            "## Against the exact reference posterior (Tier S, Phase 3 tasks)",
            "",
            f"{ref['tasks']} tasks. Cramér distance to the reference posterior predictive, "
            "averaged over candidates, after subtracting the reference's own sampling "
            "noise (in the target's units; 0 is identical):",
            "",
            "| Method | " + " | ".join(TARGETS) + " |",
            "|---" * (len(TARGETS) + 1) + "|",
        ]
        for name, vals in ref["cramer"].items():
            lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")

        def listing(values: list[float]) -> str:
            return ", ".join(f"{t} {v:.3f}" for t, v in zip(TARGETS, values, strict=True))

        diffs = ref["regret_minus_pfn"].items()
        lines += [
            "",
            f"CRPS against the true query shots: reference {listing(ref['crps_reference'])}; "
            f"PFN {listing(ref['crps_pfn'])}.",
            "",
            *_regret_table(ref["regret"]),
            "",
            "Each rule's regret minus the PFN's, paired over the same tasks (SE):",
            "",
            *[f"- {rule}: {d:+.4f} ({se:.4f})" for rule, (d, se) in diffs],
            "",
            f"PFN and reference pick the same candidate in "
            f"{ref['pfn_agrees_with_reference']:.0%} of tasks; their predicted gains over club A "
            f"correlate {ref['esg_gain_corr_pfn_reference']:+.2f}.",
            "",
        ]
        for design, rows in ref.get("regret_by_session", {}).items():
            lines += [f"### Session: {design}", "", *_regret_table(rows), ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    if pits is not None:
        fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 2.6), sharey=True)
        for ax, (i, t) in zip(axes, enumerate(TARGETS), strict=True):
            share = torch.histc(pits[..., i].float(), 20, 0, 1) / pits[..., i].numel()
            ax.bar(np.arange(20) / 20 + 0.025, share.numpy(), width=0.047, color="#2a6fdb")
            ax.axhline(0.05, color="#555555", lw=1)
            ax.set_title(t, fontsize=10)
            ax.set_xlabel("PIT")
        axes[0].set_ylabel("share of shots")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "pit.png", dpi=130)
        plt.close(fig)
