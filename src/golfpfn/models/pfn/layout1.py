"""The input layout of Phases 4 to 7, so networks trained on it still run on today's tasks.

It had a label for the monitor class, 14 readings that were present or absent, and every spec. The
class is read off what a session reports (only the camera class had strike location, only it and the
radar class dynamic loft); states and peak height are dropped; and unknown specs become the
catalogue's, which is what such a network was given for real clubs.
"""

import torch

from golfpfn.sim.club import load_catalogue
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import (
    HIDEABLE,
    SPEC_FIELDS,
    club_number,
    decode_clubs,
    decode_context,
    spec_features,
)

OLD_CHANNELS = CHANNELS[:14]
OLD_SPEC = SPEC_FIELDS[:10]  # before clubs had a release year
OLD_HIDE = len(OLD_SPEC) - (len(SPEC_FIELDS) - len(HIDEABLE))
MONITOR_CLASSES = 3  # camera, radar, ball_only
CONTEXT_SIZE = len(OLD_SPEC) + MONITOR_CLASSES + 2 * len(OLD_CHANNELS)
QUERY_SIZE = len(OLD_SPEC)


def reference_specs() -> torch.Tensor:
    """(10, SPEC_FIELDS): the catalogue's club by its number."""
    table = torch.zeros(10, len(OLD_SPEC), dtype=torch.float64)
    for slot, club in load_catalogue().items():
        table[int(club_number(slot))] = spec_features(club, 1, slot)[0, : len(OLD_SPEC)]
    return table


def _filled(rows: dict, club_a: torch.Tensor | None, table: torch.Tensor) -> torch.Tensor:
    """Specs (..., SPEC_FIELDS), the unknown ones from club A's and the change, or the table."""
    first = len(OLD_SPEC) - OLD_HIDE
    spec = rows["spec"][..., : len(OLD_SPEC)]
    known, change_known, change = (
        rows[k][..., :OLD_HIDE] for k in ("known", "change_known", "change")
    )
    reference = table.to(spec)[spec[..., 0].round().long().clamp(0, len(table) - 1)][..., first:]
    if club_a is not None:
        reference = torch.where(change_known, club_a + change, reference)
    rest = torch.where(known, spec[..., first:], reference)
    return torch.cat([spec[..., :first], rest], -1)


def convert(
    context: torch.Tensor, context_mask: torch.Tensor, query: torch.Tensor, table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Today's context (n, k, ...) and query (n, c, ...) in the old layout. Query 0 is club A."""
    q, d = decode_clubs(query), decode_context(context)
    first = len(OLD_SPEC) - OLD_HIDE
    club_a = {k: v[:, :1] for k, v in q.items()}
    a = _filled(club_a, None, table)[..., first:]
    old = [CHANNELS.index(c) for c in OLD_CHANNELS]
    mask = d["mask"][..., old] & context_mask[..., None]
    has = mask.any(1)
    strike, loft = (has[:, OLD_CHANNELS.index(c)] for c in ("strike_toe", "dynamic_loft"))
    monitor = torch.where(strike, 0, torch.where(loft, 1, 2))
    one_hot = torch.nn.functional.one_hot(monitor, MONITOR_CLASSES)
    one_hot = one_hot[:, None].expand(-1, context.shape[1], -1).to(context)
    values = torch.where(mask, d["values"][..., old], 0.0)
    rows = torch.cat([_filled(d, a, table), one_hot, values, mask.to(context)], -1)
    return rows.to(context), _filled(q, a, table).to(query)
