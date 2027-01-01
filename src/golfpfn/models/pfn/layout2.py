"""The input layout of Phase 8, so its networks still run on today's tasks.

It had no release year for a club, no place in the session for a shot, and could not be told that
bad shots were deleted. All are left out, which is what such a network would have been given:
nothing. Layout 3, the simulator v2 to v4 networks', lacks only the last (transformer.py).
"""

import torch

from golfpfn.tasks.encoding import CONTEXT_FEATURES, DROPPED, ORDER, QUERY_FEATURES


def _kept(names: tuple[str, ...]) -> list[int]:
    later = (*ORDER, *DROPPED)
    return [i for i, f in enumerate(names) if not f.endswith("_year") and f not in later]


CONTEXT_KEPT, QUERY_KEPT = _kept(CONTEXT_FEATURES), _kept(QUERY_FEATURES)
SPEC, HIDE = 10, 8  # spec fields, and how many of them could be unknown
CONTEXT_SIZE, QUERY_SIZE = len(CONTEXT_KEPT), len(QUERY_KEPT)


def convert(context: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Today's context (n, k, ...) and query (n, c, ...) in the Phase 8 layout."""
    return context[..., CONTEXT_KEPT], query[..., QUERY_KEPT]
