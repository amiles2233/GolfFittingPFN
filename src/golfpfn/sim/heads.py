"""Heads by release year: what a head of a given year is like, and how models of one year differ.

A head is one draw around its year's means (configs/prior/heads.yaml): nominal restitution,
inertias, depth of the centre of gravity, face height, bulge and roll for a driver, with the stock
length and shaft it was sold with; loft, restitution, inertia, sweet spot along the face and sole
for an iron. Everything is expressed through the catalogue's club for the slot, which is what a
typical current head is. A-129 to A-131.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_mixed
from golfpfn.sim.club import ClubSpec

# What a head brings that is added to a club's own adjustments, and what simply replaces.
ADDED = ("loft", "length", "head_mass", "shaft_mass", "cg_toe")
REPLACED = (
    "year", "cor", "sole", "cg_depth", "edge_low", "edge_high", "moi_vertical", "moi_heel_toe",
    "moi_normal", "face_curvature_h", "face_curvature_v",
)  # fmt: skip


@dataclass(frozen=True)
class HeadPrior:
    years: dict[str, torch.Tensor]  # column -> (K,) years
    values: dict[str, torch.Tensor]  # column -> (K,) SI values
    params: dict[str, float]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "prior" / "heads.yaml") -> "HeadPrior":
        params, tables = load_mixed(path)
        years, values = {}, {}
        for name, table in tables.items():
            rows = sorted((float(year), v) for year, v in table.si.items())
            years[name], values[name] = (
                torch.tensor(x, dtype=torch.float64) for x in zip(*rows, strict=True)
            )
        return cls(years, values, {k: p.si for k, p in params.items()})

    def at(self, column: str, year: torch.Tensor) -> torch.Tensor:
        """The column's value in a year: linear between the years listed, held beyond them."""
        x, y = self.years[column], self.values[column]
        t = year.clamp(x[0], x[-1])
        i = torch.searchsorted(x, t, right=True).clamp(1, len(x) - 1)
        w = (t - x[i - 1]) / (x[i] - x[i - 1])
        return y[i - 1] + w * (y[i] - y[i - 1])

    def draw(
        self, reference: ClubSpec, year: torch.Tensor, kind: str, g: torch.Generator
    ) -> ClubSpec:
        """A head released in each `year` (n,), as the catalogue's club for the slot would be
        with it: a ClubSpec of shape (n,)."""
        n = len(year)
        p = self.params

        def z() -> torch.Tensor:
            return torch.randn(n, generator=g, dtype=torch.float64)

        def drawn(column: str) -> torch.Tensor:
            return self.at(column, year) + self.at(f"{column}_sd", year) * z()

        def ref(name: str) -> torch.Tensor:
            return getattr(reference, name).expand(n)

        if kind == "driver":
            moi = drawn("driver_moi_vertical").clamp(
                0.5 * self.values["driver_moi_vertical"][0], p["driver_moi_high"]
            )
            depth = drawn("driver_cg_depth").clamp(min=0.015)
            face = drawn("driver_face_height").clamp(min=0.012)
            heel_toe = ref("moi_heel_toe") * moi / ref("moi_vertical")
            heel_toe = heel_toe * torch.exp(p["driver_moi_heel_toe_sd"] * z())
            # Bulge and roll as a designer matches them: in proportion to depth over inertia.
            match = depth / ref("cg_depth")
            changes = {
                "cor": drawn("driver_cor").clamp(p["cor_low"], p["driver_cor_high"]),
                "moi_vertical": moi,
                "moi_heel_toe": heel_toe,
                "moi_normal": ref("moi_normal") * moi / ref("moi_vertical"),
                "cg_depth": depth,
                "edge_high": face,
                "edge_low": -face,
                "face_curvature_h": ref("face_curvature_h") * match * ref("moi_vertical") / moi
                * torch.exp(p["driver_curvature_sd"] * z()),
                "face_curvature_v": ref("face_curvature_v") * match * ref("moi_heel_toe") / heel_toe
                * torch.exp(p["driver_curvature_sd"] * z()),
                "head_mass": drawn("driver_head_mass").clamp(min=0.15),
                "length": drawn("driver_length"),
                "shaft_mass": drawn("driver_shaft_mass").clamp(min=0.035),
            }  # fmt: skip
        else:
            typical = self.at("iron_loft", year)
            loft = typical + self.at("iron_loft_sd", year) * z()
            scale = self.at("iron_moi", year) * torch.exp(self.at("iron_moi_sd", year) * z())
            # A head's face goes with its type, which shows in its loft against its year's.
            cor = drawn("iron_cor") + p["iron_cor_per_loft"] * (loft - typical)
            changes = {
                "loft": ref("loft") + loft,
                "cor": cor.clamp(p["cor_low"], p["iron_cor_high"]),
                "moi_vertical": ref("moi_vertical") * scale,
                "moi_heel_toe": ref("moi_heel_toe") * scale,
                "moi_normal": ref("moi_normal") * scale,
                # So does where the sweet spot sits along the face.
                "cg_toe": ref("cg_toe") + p["iron_cg_toe_per_loft"] * (loft - typical)
                + p["iron_cg_toe_sd"] * z(),
                "sole": torch.exp(p["iron_sole_sd"] * z()),
            }  # fmt: skip
        fields = {k: v.expand(n) for k, v in vars(reference).items()}
        return ClubSpec(**(fields | changes | {"year": year.double()}))


def rehead(club: ClubSpec, old: ClubSpec, new: ClubSpec, on: torch.Tensor) -> ClubSpec:
    """`club` (n,), an adjustment of the head `old`, as the same adjustment of the head `new`
    where `on` (n,): stock specs move by the difference between the heads, the rest is the new
    head's."""
    fields = dict(vars(club))
    for name in ADDED:
        fields[name] = torch.where(
            on, getattr(club, name) + getattr(new, name) - getattr(old, name), getattr(club, name)
        )
    for name in REPLACED:
        fields[name] = torch.where(on, getattr(new, name), getattr(club, name).expand(len(on)))
    return ClubSpec(**fields)
