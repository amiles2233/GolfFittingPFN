"""Recommendation regret against each golfer's true expected strokes gained.

Each task has c candidate clubs (candidate 0 is club A, the golfer's own). A decision rule picks
one; its regret is the true expected strokes gained per shot of the best candidate minus that of the
pick. True values come from many shots per candidate (TaskBatch.true_sg), with the Monte Carlo
standard error of each pairwise difference (true_sg_diff_se), so a task whose best two candidates
are closer than `tie_se` standard errors is a near tie: no rule can be blamed for missing it.
"""

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class Regret:
    tasks: int
    mean: float  # strokes per shot
    se: float  # standard error of the mean over tasks
    gain: float  # mean true gain of the pick over club A
    oracle_gain: float  # mean true gain of the best candidate over club A
    captured: float  # gain / oracle_gain
    best: float  # share of tasks where the pick is the best candidate
    decisive: float  # share of tasks whose best candidate is clear of the next by tie_se SEs
    best_decisive: float  # share of decisive tasks where the pick is the best candidate
    keeps_a: float  # share of tasks where the rule keeps club A

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def regret(
    true_sg: torch.Tensor, diff_se: torch.Tensor, pick: torch.Tensor, tie_se: float = 2.0
) -> Regret:
    """true_sg (n, c), diff_se (n, c, c), pick (n,) candidate indices."""
    n = true_sg.shape[0]
    rows = torch.arange(n)
    best = true_sg.argmax(-1)
    loss = true_sg[rows, best] - true_sg[rows, pick]
    gain = true_sg[rows, pick] - true_sg[:, 0]
    oracle = true_sg[rows, best] - true_sg[:, 0]
    second = true_sg.clone()
    second[rows, best] = -torch.inf
    runner = second.argmax(-1)
    margin = true_sg[rows, best] - true_sg[rows, runner]
    decisive = margin > tie_se * diff_se[rows, best, runner]
    hit = pick == best
    return Regret(
        tasks=n,
        mean=float(loss.mean()),
        se=float(loss.std() / n**0.5),
        gain=float(gain.mean()),
        oracle_gain=float(oracle.mean()),
        captured=float(gain.mean() / oracle.mean()) if oracle.mean() > 0 else float("nan"),
        best=float(hit.double().mean()),
        decisive=float(decisive.double().mean()),
        best_decisive=float(hit[decisive].double().mean()) if decisive.any() else float("nan"),
        keeps_a=float((pick == 0).double().mean()),
    )


def paired_difference(
    true_sg: torch.Tensor, pick: torch.Tensor, other: torch.Tensor
) -> tuple[float, float]:
    """Mean and standard error over tasks of regret(pick) - regret(other), on the same tasks."""
    rows = torch.arange(true_sg.shape[0])
    diff = true_sg[rows, other] - true_sg[rows, pick]
    return float(diff.mean()), float(diff.std() / diff.numel() ** 0.5)
