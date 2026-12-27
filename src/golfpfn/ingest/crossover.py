"""Crossover data: many golfers, each hitting several clubs.

Each golfer's session becomes fitting pairs: the context is their shots with one club, the query
another club, and the targets are their measured outcomes with it. Unlike simulated tasks, these
targets are monitor readings, not true outcomes, so they carry the monitor's error.
"""

from dataclasses import dataclass

import torch

from golfpfn.ingest.schema import Session
from golfpfn.sim.club import ClubSpec

TARGET_FIELDS = ("carry", "total", "lateral", "total_lateral")


@dataclass(frozen=True)
class FittingPair:
    golfer_id: str
    context_club: str
    query_club: str
    context: torch.Tensor  # (max_shots, CONTEXT_FEATURES)
    context_mask: torch.Tensor  # (max_shots,)
    query: torch.Tensor  # (QUERY_FEATURES,)
    targets: torch.Tensor  # (shots with the query club, TARGET_FIELDS), NaN where not measured


def fitting_pairs(
    sessions: list[Session], catalogue: dict[str, ClubSpec], max_shots: int, min_shots: int = 5
) -> list[FittingPair]:
    """Every ordered pair of distinct clubs a golfer hit at least min_shots times (full swings)."""
    pairs = []
    for session in sessions:
        session = session.right_handed().full_swings()
        counts = {k: sum(s.club == k for s in session.shots) for k in session.clubs}
        clubs = [k for k, n in counts.items() if n >= min_shots]
        for a in clubs:
            with_a = session.only([a])
            context, rows = with_a.encode(catalogue, max_shots)
            queries = with_a.club_rows(catalogue, a)
            for b in clubs:
                if a == b:
                    continue
                values, mask = session.only([b]).values(TARGET_FIELDS)
                targets = torch.where(mask, values, torch.nan)
                pairs.append(
                    FittingPair(session.golfer_id, a, b, context, rows, queries[b], targets)
                )
    return pairs
