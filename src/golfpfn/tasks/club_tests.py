"""Club tests made from simulated sessions: two clubs compared, neither of them the golfer's own.

The simulator's golfers are used to club A and adapt to every other club. Someone reviewing clubs,
or a fitting whose own club nobody recorded, compares two clubs the golfer adapts to alike. Such a
test is a session with club A's shots hidden and one of the other clubs called club A, which is
what `recommend.compare` has to do on a real one.
"""

import dataclasses

import torch

from golfpfn.tasks.encoding import (
    CLUB_FEATURES,
    HIDEABLE,
    MAX_CLUBS,
    SPEC_FIELDS,
    decode_clubs,
    unchanged,
)
from golfpfn.tasks.schema import TaskBatch


def recentre(rows: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Club rows (n, k, CLUB_FEATURES) as encode_clubs would write them if `current` (n,
    CLUB_FEATURES), a club that was hit, were club A. The old club A takes over its number."""
    d = decode_clubs(rows.double())
    a = {k: v[:, None] for k, v in decode_clubs(current.double()).items()}
    if (a["club"] < 0).any():
        raise ValueError("the current club must have been hit")
    itself = d["club"] == a["club"]
    same = (d["same_head"] & a["same_head"]) | itself
    both = d["known"] & a["known"]
    first = len(SPEC_FIELDS) - len(HIDEABLE)
    change = torch.where(
        both, d["spec"][..., first:] - a["spec"][..., first:], d["change"] - a["change"]
    )
    change_known = same[..., None] | both
    change = torch.where(change_known & ~itself[..., None], change, 0.0)
    club = torch.where(d["club"] == 0, a["club"], torch.where(itself, 0, d["club"]))
    which = torch.nn.functional.one_hot(club.clamp(min=0), MAX_CLUBS) * (club >= 0)[..., None]
    return torch.cat([
        d["spec"], change, d["known"].double(), change_known.double(),
        same[..., None].double(), which.double(),
    ], -1).to(rows.dtype)  # fmt: skip


def swapped(context: torch.Tensor, mask: torch.Tensor, query: torch.Tensor):
    """The same session and two queries with the second club called club A: (context, query)."""
    c = len(CLUB_FEATURES)
    rows = recentre(context[..., :c], query[:, 1]) * mask[..., None]
    return torch.cat([rows, context[..., c:]], -1), recentre(query, query[:, 1]).flip(1)


def club_tests(batch: TaskBatch, both_hit: bool, p_other: float, g: torch.Generator) -> TaskBatch:
    """One club test per golfer who hit two candidates that differ: two of them drawn at random,
    the first called club A; the golfer's own club is hidden, and any other candidate's shots stay
    with chance `p_other`. Unless `both_hit`, the second club's shots are hidden too."""
    asked, hit = decode_clubs(batch.query)["club"], decode_clubs(batch.context)["club"]
    usable = (asked > 0) & ~unchanged(batch.query)
    keep = usable.sum(1) >= 2
    b, asked, hit = batch[keep], asked[keep], hit[keep]
    pair = torch.multinomial(usable[keep].double(), 2, generator=g)
    others = torch.rand(b.n, MAX_CLUBS, generator=g) < p_other
    return _test(b, asked, hit, pair, others, both_hit)


def all_pairs(batch: TaskBatch) -> dict[tuple[int, int], TaskBatch]:
    """For golfers who hit every candidate, all of them different: the test with every candidate's
    shots and the golfer's own club hidden, once for each two candidates (counted from 1)."""
    asked, hit = decode_clubs(batch.query)["club"], decode_clubs(batch.context)["club"]
    keep = ((asked[:, 1:] > 0) & ~unchanged(batch.query)[:, 1:]).all(1)
    b, asked, hit = batch[keep], asked[keep], hit[keep]
    others = torch.ones(b.n, MAX_CLUBS, dtype=torch.bool)
    k = batch.query.shape[1]
    return {
        (i, j): _test(b, asked, hit, torch.tensor([[i, j]]).expand(b.n, -1), others, True)
        for i in range(1, k)
        for j in range(i + 1, k)
    }


def _test(
    b: TaskBatch,
    asked: torch.Tensor,
    hit: torch.Tensor,
    pair: torch.Tensor,
    others: torch.Tensor,
    both_hit: bool,
) -> TaskBatch:
    """`pair` (n, 2): the two candidates compared. `others` (n, MAX_CLUBS): whose shots stay."""
    row, (i, j) = torch.arange(b.n), pair.T
    first, second = asked[row, i][:, None], asked[row, j][:, None]
    # Clubs in the session that are no candidates stay out with the golfer's own.
    candidate = (hit[..., None] == asked[:, None]).any(-1) & (hit > 0)
    stays = (hit == first) | (candidate & (hit != second) & others.gather(1, hit.clamp(min=0)))
    if both_hit:
        stays |= hit == second
    mask = b.context_mask & stays
    c = len(CLUB_FEATURES)
    current = b.query[row, i]
    context = torch.cat([recentre(b.context[..., :c], current), b.context[..., c:]], -1)
    query = recentre(torch.stack([current, b.query[row, j]], 1), current)
    if not both_hit:  # nobody hit it: it has no number
        query[:, 1, c - MAX_CLUBS :] = 0
    order = (~mask).long().argsort(dim=1, stable=True)[:, : int(mask.sum(1).max())]
    at = row[:, None], order

    def of(v: torch.Tensor | None) -> torch.Tensor | None:
        return None if v is None else v.gather(1, pair)

    return dataclasses.replace(
        b,
        context=(context * mask[..., None])[at],
        context_mask=mask[at],
        query=query,
        targets=b.targets[row[:, None], pair],
        expected_sg=of(b.expected_sg),
        reference_mean=b.reference_mean[row[:, None], pair],
        pin=of(b.pin),
        true_sg=of(b.true_sg),
        true_sg_diff_se=None,
        true_carry=of(b.true_carry),
    )
