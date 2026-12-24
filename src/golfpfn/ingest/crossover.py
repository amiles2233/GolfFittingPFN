"""Crossover data: many golfers, each hitting several clubs.

Each golfer's session becomes fitting pairs: the context is their shots with one club, the query
another club, and the targets are their measured outcomes with it. Unlike simulated tasks, these
targets are monitor readings, not true outcomes, so they carry the monitor's error.
"""

from dataclasses import dataclass

import torch

from golfpfn.ingest.schema import Session
from golfpfn.sim.club import ClubSpec
from golfpfn.tasks.encoding import SPEC_FIELDS

TARGET_FIELDS = ("carry", "total", "lateral", "total_lateral")


@dataclass(frozen=True)
class FittingPair:
    golfer_id: str
    context_club: str
    query_club: str
    context: torch.Tensor  # (max_shots, CONTEXT_FEATURES)
    context_mask: torch.Tensor  # (max_shots,)
    query: torch.Tensor  # (SPEC_FIELDS,)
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
            context, rows = session.only([a]).encode(catalogue, max_shots)
            for b in clubs:
                if a == b:
                    continue
                query_session = session.only([b])
                values, mask = query_session.values(TARGET_FIELDS)
                targets = torch.where(mask, values, torch.nan)
                spec = query_session.spec_rows(catalogue)[0]
                assert spec.shape == (len(SPEC_FIELDS),)
                pairs.append(FittingPair(session.golfer_id, a, b, context, rows, spec, targets))
    return pairs
