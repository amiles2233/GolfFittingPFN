"""Shared feature layout for simulated tasks and real sessions.

Everything stays in SI here; standardization belongs to the model. A context row is a shot: the
club that hit it, then its readings and the state of each (missing, measured, estimated, or of
unknown origin). A query row is a club alone, in the same columns.

A shot also carries its place in the session, when known, and whether bad shots were deleted from
the shots with its club, and how many, when anyone said. A club's specs include its release year.

A club is described by its specs, and by how they differ from club A's, the current club. Either
may be unknown: nobody weighs a head, but a fitter who adds 4 g to it knows the change exactly. What
is unknown is zero with its flag off. `same_head` marks club A itself and club A adjusted, whose
changes are all known; any other club can differ from A in ways no spec shows (A-114). `club_*` says
which club of the session it is, so shots and questions about the same club can be matched: club_0
is club A, and a queried club that was not hit has none.
"""

import torch

from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import CHANNELS, STATES

# `number` is the club's number (1 for the driver, 4 to 9 for irons): a fitter knows which club a
# golfer is hitting, and the model needs it to tell a strong 7-iron from a weak 6-iron.
SPEC_FIELDS = (
    "number",
    "is_driver",
    "loft",
    "lie",
    "length",
    "head_mass",
    "shaft_mass",
    "shaft_flex",
    "face_address",
    "cg_toe",
    "year",
)
HIDEABLE = SPEC_FIELDS[2:]
MAX_CLUBS = 6  # in one session, club A included
# A shot's place in its session, counted from 1, and whether anyone knows it.
ORDER = ("order", "order_known")
# Whether bad shots were deleted from those with this club (A-142), whether anyone said either way,
# how many were, and whether anyone gave the number.
DROPPED = ("dropped", "dropped_known", "dropped_count", "dropped_count_known")
UNSAID, SOME = -1, -2  # in place of a number: nobody said, and some were but not how many
CLUB_FEATURES = (
    *(f"spec_{f}" for f in SPEC_FIELDS),
    *(f"change_{f}" for f in HIDEABLE),
    *(f"known_{f}" for f in HIDEABLE),
    *(f"change_known_{f}" for f in HIDEABLE),
    "same_head",
    *(f"club_{i}" for i in range(MAX_CLUBS)),
)
CONTEXT_FEATURES = (
    *CLUB_FEATURES,
    *(f"value_{c}" for c in CHANNELS),
    *(f"{s}_{c}" for s in STATES[1:] for c in CHANNELS),
    *ORDER,
    *DROPPED,
)
QUERY_FEATURES = CLUB_FEATURES


def club_number(slot: str) -> float:
    """1 for the driver, the iron's number otherwise (slots are driver, 4i ... 9i)."""
    return 1.0 if slot == "driver" else float(slot.removesuffix("i"))


def spec_features(club: ClubSpec, n: int, slot: str) -> torch.Tensor:
    """(n, len(SPEC_FIELDS)) for a club batch of shape () or (n,), all variants of `slot`."""
    number = torch.full((n,), club_number(slot), dtype=torch.float64)
    rest = [getattr(club, f).expand(n) for f in SPEC_FIELDS[1:]]
    return torch.stack([number, *rest], dim=-1).double()


def encode_clubs(
    spec: torch.Tensor,
    known: torch.Tensor | None = None,
    same_head: torch.Tensor | None = None,
    club: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rows (..., J, CLUB_FEATURES) for J clubs of which the first is club A.

    `spec` (..., J, SPEC_FIELDS) is the truth; `known` (..., J, HIDEABLE) says which specs anyone
    knows and `same_head` (..., J) which clubs are club A adjusted (default: everything known).
    `club` (..., J) is the club's number in the session, -1 for one nobody hit.
    """
    shape = spec.shape[:-1]
    if known is None:
        known = torch.ones(*shape, len(HIDEABLE), dtype=torch.bool)
    if same_head is None:
        same_head = torch.ones(shape, dtype=torch.bool)
    if club is None:
        club = torch.full(shape, -1)
        club[..., 0] = 0
    if (club >= MAX_CLUBS).any():
        raise ValueError(f"at most {MAX_CLUBS} clubs in a session")
    same_head = same_head.clone()
    same_head[..., 0] = True
    known_a = known[..., :1, :]
    known = torch.where(same_head[..., None], known_a, known)
    change_known = same_head[..., None] | (known & known_a)
    first = len(SPEC_FIELDS) - len(HIDEABLE)
    change = spec[..., first:] - spec[..., :1, first:]
    which = torch.nn.functional.one_hot(club.clamp(min=0), MAX_CLUBS) * (club >= 0)[..., None]
    return torch.cat([
        spec[..., :first],
        torch.where(known, spec[..., first:], 0.0),
        torch.where(change_known, change, 0.0),
        known.double(), change_known.double(), same_head[..., None].double(), which.double(),
    ], -1).double()  # fmt: skip


def encode_context(
    clubs: torch.Tensor,
    values: torch.Tensor,
    state: torch.Tensor,
    order: torch.Tensor | None = None,
    dropped: torch.Tensor | None = None,
) -> torch.Tensor:
    """Context rows: club rows (..., k, CLUB_FEATURES), readings and states (..., k, CHANNELS),
    each shot's place in the session (..., k), counted from 1, 0 or None where unknown, and how
    many bad shots were deleted from those with its club (..., k): a number, SOME, or UNSAID (also
    None)."""
    present = state > 0
    clean = torch.where(present, values, torch.zeros_like(values))
    states = [(state == i).double() for i in range(1, len(STATES))]
    if order is None:
        order = torch.zeros(state.shape[:-1])
    order = order.to(clean)[..., None]
    if dropped is None:
        dropped = torch.full(state.shape[:-1], UNSAID)
    dropped = dropped.to(clean)[..., None]
    said = [
        ((dropped > 0) | (dropped == SOME)).to(clean),
        (dropped != UNSAID).to(clean),
        dropped.clamp(min=0),
        (dropped >= 0).to(clean),
    ]
    return torch.cat([clubs, clean, *states, order, (order > 0).to(clean), *said], dim=-1)


def decode_clubs(rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Inverse of encode_clubs. `club` is -1 for a club nobody hit."""
    sizes = [len(SPEC_FIELDS), *[len(HIDEABLE)] * 3, 1, MAX_CLUBS]
    spec, change, known, change_known, same, which = rows[..., : sum(sizes)].split(sizes, -1)
    return {
        "spec": spec,
        "change": change,
        "known": known > 0.5,
        "change_known": change_known > 0.5,
        "same_head": same[..., 0] > 0.5,
        "club": torch.where(which.sum(-1) > 0.5, which.argmax(-1), -1),
    }


def decode_context(context: torch.Tensor) -> dict[str, torch.Tensor]:
    """The clubs (decode_clubs), and readings: values, state and mask (present)."""
    if context.shape[-1] != len(CONTEXT_FEATURES):
        raise ValueError(
            f"{context.shape[-1]} context columns, expected {len(CONTEXT_FEATURES)}: these tasks "
            "are from an older input layout; generate them again"
        )
    c, start = len(CHANNELS), len(CLUB_FEATURES)
    values = context[..., start : start + c]
    end = len(CONTEXT_FEATURES) - len(ORDER) - len(DROPPED)
    flags = context[..., start + c : end].unflatten(-1, (len(STATES) - 1, c)) > 0.5
    state = sum(flags[..., i, :].long() * (i + 1) for i in range(len(STATES) - 1))
    return decode_clubs(context) | {
        "values": values,
        "state": state,
        "mask": state > 0,
        "order": context[..., end],
        "order_known": context[..., end + 1] > 0.5,
        "dropped": context[..., end + 2] > 0.5,
        "dropped_known": context[..., end + 3] > 0.5,
        "dropped_count": context[..., end + 4],
        "dropped_count_known": context[..., end + 5] > 0.5,
    }


def dropped_code(d: dict[str, torch.Tensor]) -> torch.Tensor:
    """What `encode_context` takes as `dropped`, from what `decode_context` gives."""
    count = torch.where(d["dropped_count_known"], d["dropped_count"].round().long(), SOME)
    return torch.where(d["dropped_known"], count, UNSAID)


def unchanged(query: torch.Tensor) -> torch.Tensor:
    """(..., c) bool: the queried club is club A, or has the same head and no change."""
    q = decode_clubs(query)
    return (q["club"] == 0) | (q["same_head"] & (q["change"] == 0).all(-1))
