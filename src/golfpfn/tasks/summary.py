"""A fitting session as one flat row per candidate club, for models that read tables.

The PFN reads every shot. A boosted tree or TabPFN reads a row, so the session is summarized: the
current club (club A), the candidate, the shots hit with each of them, any other club in the session
(a second or a probe club), and all shots together. Each club's shots are kept apart: the
candidate's own shots are in its own columns, and are missing when it was not hit. Everything here
is computed from what the PFN is shown (`context`, `context_mask`, `query`); NaN is missing.

Trees split on one column at a time and cannot take differences, so the candidate's and the other
club's averages are also given minus club A's.
"""

import torch

from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import (
    HIDEABLE,
    MAX_CLUBS,
    SPEC_FIELDS,
    decode_clubs,
    decode_context,
)
from golfpfn.tasks.schema import TaskBatch

SUMMARY_FEATURES = (
    *(f"a_{f}" for f in SPEC_FIELDS),
    "a_shots",
    *(f"a_mean_{c}" for c in CHANNELS),
    *(f"a_sd_{c}" for c in CHANNELS),
    *(f"state_{c}" for c in CHANNELS),
    *(f"cand_change_{f}" for f in HIDEABLE),
    "cand_same_head",
    "cand_shots",
    *(f"cand_mean_{c}" for c in CHANNELS),
    *(f"cand_sd_{c}" for c in CHANNELS),
    *(f"cand_minus_a_{c}" for c in CHANNELS),
    *(f"other_change_{f}" for f in HIDEABLE),
    "other_same_head",
    "other_shots",
    *(f"other_minus_a_{c}" for c in CHANNELS),
    "all_shots",
    *(f"all_mean_{c}" for c in CHANNELS),
    *(f"all_sd_{c}" for c in CHANNELS),
)


def _nan_unless(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    return torch.where(keep, values, torch.nan)


def summarize(batch: TaskBatch) -> torch.Tensor:
    """(n, c, SUMMARY_FEATURES), float64: one row per task and candidate."""
    n, c = batch.query.shape[:2]
    d, q = decode_context(batch.context), decode_clubs(batch.query)
    shown = batch.context_mask
    on = torch.nn.functional.one_hot(d["club"].clamp(min=0), MAX_CLUBS).bool()
    on = on & (shown & (d["club"] >= 0))[..., None]  # (n, k, clubs)
    shots = on.sum(1)  # (n, clubs)

    w = (on[..., None] & d["mask"][:, :, None]).double()  # (n, k, clubs, channels)
    x = torch.where(d["mask"], d["values"], 0.0)[:, :, None]
    count = w.sum(1)
    mean = _nan_unless((w * x).sum(1) / count.clamp(min=1), count > 0)
    squares = (w * (x - mean.nan_to_num()[:, None]) ** 2).sum(1)
    sd = _nan_unless((squares / (count - 1).clamp(min=1)).sqrt(), count > 1)

    # All shots: their mean, and the scatter around each club's own mean.
    total, free = count.sum(1), (count - 1).clamp(min=0).sum(1)
    all_mean = _nan_unless((w * x).sum((1, 2)) / total.clamp(min=1), total > 0)
    all_sd = _nan_unless((squares.sum(1) / free.clamp(min=1)).sqrt(), free > 0)
    state = torch.where(shown[..., None], d["state"], 0).amax(1).double()

    # A club that was hit but is not a candidate: the second or the probe club.
    asked = torch.nn.functional.one_hot(q["club"].clamp(min=0), MAX_CLUBS).bool()
    asked = (asked & (q["club"] >= 0)[..., None]).any(1)
    spare = (shots > 0) & ~asked
    if (spare.sum(1) > 1).any():
        raise ValueError("a session with two clubs that are not candidates has no column for both")
    has, other = spare.any(1), spare.long().argmax(1)
    rows = torch.arange(n)
    at = rows, on[rows, :, other].long().argmax(1)  # one of its shots
    other_change = _nan_unless(d["change"][at], d["change_known"][at] & has[:, None])
    other_same = _nan_unless(d["same_head"][at].double(), has)
    other_shift = _nan_unless(mean[rows, other] - mean[:, 0], has[:, None])

    a_spec = torch.cat(
        [q["spec"][:, 0, :2], _nan_unless(q["spec"][:, 0, 2:], q["known"][:, 0])], -1
    )
    session = [a_spec, shots[:, :1].double(), mean[:, 0], sd[:, 0], state]
    rest = [other_change, other_same[:, None], (shots[rows, other] * has)[:, None].double(),
            other_shift, shots.sum(1, keepdim=True).double(), all_mean, all_sd]  # fmt: skip

    hit = q["club"] >= 0  # (n, c)
    club = q["club"].clamp(min=0)
    own = rows[:, None], club
    own_mean = _nan_unless(mean[own], hit[..., None])
    candidate = [
        _nan_unless(q["change"], q["change_known"]),
        q["same_head"][..., None].double(),
        (shots[own] * hit)[..., None].double(),
        own_mean,
        _nan_unless(sd[own], hit[..., None]),
        own_mean - mean[:, :1],
    ]

    def spread(parts: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(parts, -1)[:, None].expand(-1, c, -1)

    return torch.cat([spread(session), *candidate, spread(rest)], -1)
