"""Golfers: latent traits drawn from the population prior.

A golfer is a mean delivery with the reference driver and the reference 7-iron, a shot-to-shot
covariance built from their skills (see `skill`), and a set of adaptation coefficients saying how
delivery responds to club changes.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, Param, load_params, load_tables
from golfpfn.sim.skill import SkillModel

# Order of the shot-to-shot noise vector.
SHOT_CHANNELS = ("speed", "attack", "path", "face", "loft", "strike_toe", "strike_high")
_CONTROL = ("path", "face")  # channels scaled by control scatter; the rest follow contact


@dataclass(frozen=True)
class Golfers:
    """A batch of golfers. Tensors have leading dimension n; SI units."""

    female: torch.Tensor
    handicap: torch.Tensor
    # Mean delivery, last dim 2 = (driver, 7-iron), with the reference clubs.
    speed: torch.Tensor
    attack: torch.Tensor
    path: torch.Tensor
    face: torch.Tensor
    loft: torch.Tensor  # dynamic loft at the face centre
    strike_toe: torch.Tensor
    strike_high: torch.Tensor
    lie_error: torch.Tensor  # (n,)
    ball_softness: torch.Tensor  # (n,) 0 a tour-type ball, 1 a low-compression one
    shot_sd: torch.Tensor  # (n, 7), driver; speed is a log sd
    shot_corr: torch.Tensor  # (n, 7, 7)
    iron_strike_scale: float
    fat_height: float  # iron strikes above this met the turf before the ball
    fat_log_loss_10mm: float  # log club speed lost by a strike 10 mm above it
    fat_power: float  # how the loss grows with that distance
    iron_speed_log_per_length: float
    iron_attack_per_length: float
    iron_loft_per_static_loft: float
    speed_length_knee: float  # beyond this change of length the second length power applies
    inertia_butt_offset: float  # the point, from the butt, that club inertia is taken about
    inertia_grip_radius: float  # the grip's distance from that point
    adaptation: dict[str, torch.Tensor]  # each (n,)

    @property
    def n(self) -> int:
        return self.handicap.shape[0]


@dataclass(frozen=True)
class Population:
    params: dict[str, Param]
    anchors: dict[str, dict[str, float]]
    skills: SkillModel
    adaptation: dict[str, Param]
    driver_roll: float  # vertical face curvature of the reference driver, 1/m
    iron7_loft: float  # static loft of the reference 7-iron

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "prior") -> "Population":
        clubs = {name: t.si for name, t in load_tables(directory / "clubs.yaml").items()}
        params = load_params(directory / "population.yaml")
        return cls(
            params=params,
            skills=SkillModel(
                tables={k: t.si for k, t in load_tables(directory / "skills.yaml").items()},
                reference_handicap=params["reference_handicap"].si,
                scatter_slope={
                    k: params[f"{k}_log_per_handicap"].si for k in ("contact", "control")
                },
            ),
            anchors={
                name: t.si for name, t in load_tables(directory / "population_anchors.yaml").items()
            },
            adaptation=load_params(directory / "adaptation.yaml"),
            driver_roll=1.0 / clubs["roll_radius"]["driver"],
            iron7_loft=clubs["loft"]["7i"],
        )

    def of_source(self, source: str) -> "Population":
        """Golfers with one source's driver speed and attack angle, for comparing the simulator with
        that source."""
        return replace(self, skills=self.skills.of_source(source))

    def anchor_mean(self, name: str, handicap: torch.Tensor, female: torch.Tensor) -> torch.Tensor:
        """Group mean of a trait, linear in handicap between anchors and flat beyond them."""
        result = torch.empty_like(handicap)
        for prefix, mask in (("m_", ~female), ("f_", female)):
            rows = sorted(
                (h, self.anchors[name][k])
                for k, h in self.anchors["handicap"].items()
                if k.startswith(prefix)
            )
            x, y = torch.tensor(rows, dtype=torch.float64).T.contiguous()
            h = handicap[mask].clamp(x[0], x[-1])
            i = torch.searchsorted(x, h, right=True).clamp(1, len(x) - 1)
            w = (h - x[i - 1]) / (x[i] - x[i - 1])
            result[mask] = y[i - 1] + w * (y[i] - y[i - 1])
        return result

    def amateur(self, handicap: torch.Tensor, female: torch.Tensor) -> torch.Tensor:
        """0 at tour level or better, 1 at scratch or worse, linear between."""
        h = self.anchors["handicap"]
        tour, scratch = (
            torch.where(female, h[f"f_{k}"], h[f"m_{k}"]).to(handicap) for k in ("tour", "scratch")
        )
        return ((handicap - tour) / (scratch - tour)).clamp(0.0, 1.0)

    def sample(
        self,
        n: int,
        generator: torch.Generator,
        *,
        handicap: float | torch.Tensor | None = None,
        female: bool | None = None,
    ) -> Golfers:
        """Draw n golfers. `handicap` and `female` condition the draw, for checks against groups;
        `handicap` may be a tensor (n,), NaN where the golfer's handicap is to be drawn."""

        def draw(name: str) -> torch.Tensor:
            return self.params[name].sample_si((n,), generator)

        def fixed(name: str) -> float:
            return self.params[name].si

        is_female = torch.rand(n, generator=generator, dtype=torch.float64) < fixed("p_female")
        level = torch.randn(n, generator=generator, dtype=torch.float64)
        if female is not None:
            is_female = torch.full_like(is_female, female)
        hcp = self.skills.handicap(level, is_female)
        if handicap is not None:
            given = torch.as_tensor(handicap, dtype=torch.float64).expand(n)
            hcp = torch.where(given.isnan(), hcp, given)
        traits = self.skills.draw_traits(hcp, is_female, generator)

        def mean(name: str) -> torch.Tensor:
            return self.anchor_mean(name, hcp, is_female)

        # Weaker golfers also differ more from each other in technique.
        variety = torch.exp(
            fixed("technique_log_per_handicap") * self.skills.from_reference(hcp, is_female)
        )

        def style(name: str) -> torch.Tensor:
            """A golfer's own value, with its distance from the mean scaled by `variety`."""
            centre = self.params[name].spec.mean * self.params[name].to_si
            return centre + variety * (draw(name) - centre)

        typical = self.skills.tables["driver_speed"]
        driver_speed = torch.where(is_female, typical["female"], typical["male"]) * torch.exp(
            traits["speed"]
        )
        iron_speed = (
            driver_speed * mean("iron_speed_ratio") * torch.exp(draw("iron_speed_log_between"))
        )

        # Driver and iron paths share a golfer-level component.
        rho = fixed("path_driver_iron_corr")
        driver_path = style("driver_path_mean")
        spec_d, spec_i = self.params["driver_path_mean"], self.params["iron_path_mean"]
        z_driver = (driver_path / spec_d.to_si - spec_d.spec.mean) / spec_d.spec.sd / variety
        z_own = torch.randn(n, generator=generator, dtype=torch.float64)
        z_iron = rho * z_driver + (1.0 - rho**2) ** 0.5 * z_own
        iron_path = (spec_i.spec.mean + spec_i.spec.sd * variety * z_iron) * spec_i.to_si

        path = torch.stack([driver_path, iron_path], dim=-1)
        # Women's paths differ more from golfer to golfer than men's, and their faces follow less.
        middle = torch.stack([s.spec.mean * torch.tensor(s.to_si) for s in (spec_d, spec_i)])
        wider = torch.where(is_female, fixed("path_spread_women"), 1.0)[:, None]
        path = middle + wider * (path - middle)
        # One habit of aiming the face open or closed, showing up more with irons than with driver.
        driver_face_dev = style("driver_face_between")
        iron_to_driver = (
            self.params["iron_face_between"].spec.sd / self.params["driver_face_between"].spec.sd
        )
        face_dev = torch.stack([driver_face_dev, iron_to_driver * driver_face_dev], dim=-1)
        follow = draw("face_per_path") + torch.where(
            is_female, fixed("face_per_path_women") - self.params["face_per_path"].spec.mean, 0.0
        )
        face = follow[:, None] * path + face_dev

        # Sources disagree on amateurs' mean driver attack angle: their average is `attack_shift`
        # from the anchors, and their disagreement widens the spread between golfers.
        shift, source_sd = (
            torch.where(is_female, t["female"], t["male"])
            for t in (self.skills.tables[k] for k in ("attack_shift", "attack_source_sd"))
        )
        spec = self.params["driver_attack_between"]
        amateur = self.amateur(hcp, is_female)
        z_attack = draw("driver_attack_between") / (spec.spec.sd * spec.to_si)
        attack_sd = torch.hypot(variety * spec.spec.sd * spec.to_si, amateur * source_sd)
        driver_attack_dev = amateur * shift + attack_sd * z_attack
        iron_attack_dev = style("iron_attack_between")
        driver_high = mean("driver_strike_high") + style("driver_strike_high_between")
        # Published dynamic loft is at the contact point; take face roll out of the group mean.
        driver_loft = (
            mean("driver_dynamic_loft")
            - self.driver_roll * mean("driver_strike_high")
            + fixed("driver_loft_per_attack") * driver_attack_dev
            + style("driver_loft_between")
        )
        iron_loft = (
            self.iron7_loft
            + mean("iron_loft_change")
            + fixed("iron_loft_per_attack") * iron_attack_dev
            + style("iron_loft_between")
        )
        iron_high = mean("iron_strike_high") + style("iron_strike_high_between")
        strike_toe = style("strike_toe_mean")

        scale = torch.exp(
            torch.stack(
                [traits["control" if c in _CONTROL else "contact"] for c in SHOT_CHANNELS], dim=-1
            )
        )
        base_sd = self.base_shot_sd()

        return Golfers(
            female=is_female,
            handicap=hcp,
            speed=torch.stack([driver_speed, iron_speed], dim=-1),
            attack=torch.stack(
                [
                    mean("driver_attack") + driver_attack_dev,
                    mean("iron_attack") + iron_attack_dev,
                ],
                dim=-1,
            ),
            path=path,
            face=face,
            loft=torch.stack([driver_loft, iron_loft], dim=-1),
            strike_toe=torch.stack([strike_toe, strike_toe], dim=-1),
            strike_high=torch.stack([driver_high, iron_high], dim=-1),
            lie_error=draw("lie_error_mean"),
            # Tour players use tour-type balls; amateurs' are softer on average, and differ.
            ball_softness=(amateur * draw("ball_softness_amateur")).clamp(0.0, 1.0),
            shot_sd=scale * base_sd,
            shot_corr=self._shot_correlation(n, generator),
            iron_strike_scale=fixed("iron_strike_scale"),
            fat_height=fixed("fat_height"),
            fat_log_loss_10mm=fixed("fat_log_loss_10mm"),
            fat_power=fixed("fat_power"),
            iron_speed_log_per_length=fixed("iron_speed_log_per_length"),
            iron_attack_per_length=fixed("iron_attack_per_length"),
            iron_loft_per_static_loft=fixed("iron_loft_per_static_loft"),
            speed_length_knee=fixed("speed_length_knee"),
            inertia_butt_offset=fixed("inertia_butt_offset"),
            inertia_grip_radius=fixed("inertia_grip_radius"),
            adaptation={k: p.sample_si((n,), generator) for k, p in self.adaptation.items()},
        )

    def structured_correlation(self) -> torch.Tensor:
        """The shot-to-shot correlation every golfer shares, before their own random part."""
        structured = torch.eye(len(SHOT_CHANNELS), dtype=torch.float64)
        for a, b, name in (
            ("path", "face", "corr_path_face"),
            ("attack", "loft", "corr_attack_loft"),
            ("attack", "strike_high", "corr_attack_high"),
            ("face", "loft", "corr_face_loft"),
            ("face", "strike_toe", "corr_face_toe"),
            ("loft", "strike_high", "corr_loft_high"),
        ):
            i, j = SHOT_CHANNELS.index(a), SHOT_CHANNELS.index(b)
            structured[i, j] = structured[j, i] = self.params[name].si
        return structured

    def base_shot_sd(self) -> torch.Tensor:
        """Shot-to-shot sd of each channel at the reference skill (speed as a log sd)."""
        names = ("speed_log", *SHOT_CHANNELS[1:])
        return torch.tensor([self.params[f"{c}_shot"].si for c in names], dtype=torch.float64)

    def _shot_correlation(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """Convex mix of the structured matrix and a random one, so always a valid correlation."""
        k = len(SHOT_CHANNELS)
        structured = self.structured_correlation()
        z = torch.randn(n, k, 2 * k, generator=generator, dtype=torch.float64)
        z = z / z.norm(dim=-1, keepdim=True)
        w = self.params["corr_random_weight"].si
        return (1.0 - w) * structured + w * (z @ z.mT)
