"""Club specifications."""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.units import INCH

OUNCE = 0.028349523125  # kg
_ZERO = torch.zeros((), dtype=torch.float64)
_ONE = torch.ones((), dtype=torch.float64)
EFFECTS = ("speed_log", "face", "loft", "strike_toe", "strike_high")


@dataclass(frozen=True)
class ClubSpec:
    """A batch of clubs, SI units. Fields are float64 tensors that broadcast together.

    The strike frame has its origin at the face centre: toe-ward and up the face are positive.
    `cg_toe` and `cg_high` locate the point on the face directly in front of the CG (the sweet
    spot) in that frame; `cg_depth` is how far the CG sits behind the face. A heel-ward `cg_toe` is
    a draw-biased head. `face_address` is where the face points when the club is soled, as an
    adjustable hosel or a closed-faced head sets it.
    """

    is_driver: torch.Tensor  # 1.0 for a driver, 0.0 for an iron
    loft: torch.Tensor
    lie: torch.Tensor
    length: torch.Tensor
    head_mass: torch.Tensor
    cg_depth: torch.Tensor
    cg_toe: torch.Tensor
    cg_high: torch.Tensor
    edge_low: torch.Tensor  # bottom of the face relative to its centre; strikes below are topped
    edge_high: torch.Tensor  # top of the face relative to its centre
    moi_vertical: torch.Tensor  # about the vertical axis; resists heel/toe strikes
    moi_heel_toe: torch.Tensor  # about the heel-toe axis; resists high/low strikes
    moi_normal: torch.Tensor  # about the face normal
    face_curvature_h: torch.Tensor  # 1 / bulge radius, 0 for a flat face
    face_curvature_v: torch.Tensor  # 1 / roll radius, 0 for a flat face
    face_address: torch.Tensor  # face angle at address as soled, right of target positive
    shaft_mass: torch.Tensor
    grip_mass: torch.Tensor
    shaft_flex: torch.Tensor  # ordinal steps: R = 0, S = 1, X = 2
    cor: torch.Tensor  # nominal restitution of the face, as the conformance test would label it
    year: torch.Tensor  # the model's release year
    # What the golfer does differently with this club that no spec explains (A-114).
    effect_speed_log: torch.Tensor = _ZERO
    effect_face: torch.Tensor = _ZERO
    effect_loft: torch.Tensor = _ZERO
    effect_strike_toe: torch.Tensor = _ZERO
    effect_strike_high: torch.Tensor = _ZERO
    # How much speed a fat shot costs with this iron's sole, as a multiple of the reference's.
    sole: torch.Tensor = _ONE

    def with_(self, **changes: torch.Tensor | float) -> "ClubSpec":
        """A copy with some fields replaced, e.g. `spec.with_(loft=9 * DEG)`."""
        return replace(
            self, **{k: torch.as_tensor(v, dtype=torch.float64) for k, v in changes.items()}
        )

    def __getitem__(self, index) -> "ClubSpec":
        return ClubSpec(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @property
    def swingweight(self) -> torch.Tensor:
        """Swingweight in points, where D0 = 0, C9 = -1, D2 = 2.

        Moment about a fulcrum 14 in from the butt, with a uniform shaft and the grip centred
        5 in from the butt. Those two simplifications shift the absolute value by a few points;
        differences between specs are reliable.
        """
        arm = 14.0 * INCH
        moment = (
            self.head_mass * (self.length - arm)
            + self.shaft_mass * (0.5 * self.length - arm)
            + self.grip_mass * (5.0 * INCH - arm)
        )
        return (moment / (OUNCE * INCH) - 213.5) / 1.75


def load_catalogue(path: Path | str = CONFIG_DIR / "prior" / "clubs.yaml") -> dict[str, ClubSpec]:
    """Reference clubs by slot (`driver`, `4i` ... `9i`), each a batch of shape ()."""
    columns = {name: table.si for name, table in load_tables(path).items()}
    slots = columns["loft"].keys()
    catalogue = {}
    for slot in slots:
        row = {name: values[slot] for name, values in columns.items()}
        row["is_driver"] = float(slot == "driver")
        for name in ("h", "v"):
            radius = row.pop("bulge_radius" if name == "h" else "roll_radius")
            row[f"face_curvature_{name}"] = 1.0 / radius if radius else 0.0
        catalogue[slot] = ClubSpec(
            **{k: torch.tensor(v, dtype=torch.float64) for k, v in row.items()}
        )
    return catalogue
