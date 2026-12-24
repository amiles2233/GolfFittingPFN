"""Shared feature layout for simulated tasks and real sessions.

Everything stays in SI here; standardization belongs to the model (Phase 4). Missing readings are
zero with their mask bit off.
"""

import torch

from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import CHANNELS, MONITORS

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
)
CONTEXT_FEATURES = (
    *(f"spec_{f}" for f in SPEC_FIELDS),
    *(f"monitor_{m}" for m in MONITORS),
    *(f"value_{c}" for c in CHANNELS),
    *(f"observed_{c}" for c in CHANNELS),
)
QUERY_FEATURES = tuple(f"spec_{f}" for f in SPEC_FIELDS)


def club_number(slot: str) -> float:
    """1 for the driver, the iron's number otherwise (slots are driver, 4i ... 9i)."""
    return 1.0 if slot == "driver" else float(slot.removesuffix("i"))


def spec_features(club: ClubSpec, n: int, slot: str) -> torch.Tensor:
    """(n, len(SPEC_FIELDS)) for a club batch of shape () or (n,), all variants of `slot`."""
    number = torch.full((n,), club_number(slot), dtype=torch.float64)
    rest = [getattr(club, f).expand(n) for f in SPEC_FIELDS[1:]]
    return torch.stack([number, *rest], dim=-1).double()


def encode_context(
    spec: torch.Tensor, monitor: torch.Tensor, values: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Context rows: spec (..., k, len(SPEC_FIELDS)), monitor index (...,), readings and mask
    (..., k, len(CHANNELS))."""
    one_hot = torch.nn.functional.one_hot(monitor.long(), len(MONITORS)).double()
    one_hot = one_hot[..., None, :].expand(*values.shape[:-1], len(MONITORS))
    clean = torch.where(mask, values, torch.zeros_like(values))
    return torch.cat([spec, one_hot, clean, mask.double()], dim=-1)


def decode_context(context: torch.Tensor) -> dict[str, torch.Tensor]:
    """Inverse of encode_context: spec, monitor index, values and mask."""
    s, m, c = len(SPEC_FIELDS), len(MONITORS), len(CHANNELS)
    return {
        "spec": context[..., :s],
        "monitor": context[..., s : s + m].argmax(-1),
        "values": context[..., s + m : s + m + c],
        "mask": context[..., s + m + c :] > 0.5,
    }
