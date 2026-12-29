"""Tier S golfers: a Gaussian population matched to the full one.

The Tier S reference posterior (`models/bayes`) must condition on exactly the prior its tasks were
drawn from, with NUTS. Three parts of the full population (`golfer.py`) make that slow or fragile:
men and women are a two-component mixture, so a golfer's speed has a bimodal prior; handicap enters
through skewed and piecewise-linear maps; and each golfer's shot correlation has a random part
built from 98 normal draws. Tier S keeps everything else and replaces the golfer with a Gaussian
vector per kind of club, with the full population's mean and covariance (estimated from one large
seeded draw), and the shared structured correlation. Lie error and adaptation keep their own priors.

A golfer's vector is their mean delivery with the reference club (the 7-iron for irons), log club
speed first, then the log scale of their contact scatter and of their face and path scatter.
"""

import dataclasses
from dataclasses import dataclass

import torch

from golfpfn.rng import make_generator
from golfpfn.sim.golfer import SHOT_CHANNELS, Golfers, Population

GOLFER = (
    "speed_log",
    "attack",
    "path",
    "face",
    "loft",
    "strike_toe",
    "strike_high",
    "contact_log",
    "control_log",
)
KINDS = ("driver", "iron")  # the columns of a Golfers' per-club traits


def latent_names(population: Population) -> tuple[str, ...]:
    """A task's golfer-level latent variables: the vector for its kind, lie error, adaptation."""
    return (*GOLFER, "lie_error", *population.adaptation)


def latents(golfers: Golfers, base_sd: torch.Tensor, kind: str) -> torch.Tensor:
    """(n, len(latent_names)) for a batch of golfers, in either tier."""
    a = torch.stack(list(golfers.adaptation.values()), dim=-1)
    return torch.cat([golfer_vectors(golfers, base_sd, kind), golfers.lie_error[:, None], a], -1)


_CONTACT, _CONTROL = SHOT_CHANNELS.index("speed"), SHOT_CHANNELS.index("path")


def golfer_vectors(golfers: Golfers, base_sd: torch.Tensor, kind: str) -> torch.Tensor:
    """(n, len(GOLFER)) for the driver or iron column of a batch of golfers."""
    col = KINDS.index(kind)
    g = golfers
    return torch.stack(
        [
            g.speed[:, col].log(),
            g.attack[:, col],
            g.path[:, col],
            g.face[:, col],
            g.loft[:, col],
            g.strike_toe[:, col],
            g.strike_high[:, col],
            (g.shot_sd[:, _CONTACT] / base_sd[_CONTACT]).log(),
            (g.shot_sd[:, _CONTROL] / base_sd[_CONTROL]).log(),
        ],
        dim=-1,
    )


@dataclass(frozen=True)
class GaussianPopulation:
    full: Population
    mean: dict[str, torch.Tensor]  # kind -> (len(GOLFER),)
    cov: dict[str, torch.Tensor]  # kind -> (len(GOLFER), len(GOLFER))
    corr: torch.Tensor  # shared shot-to-shot correlation
    base_sd: torch.Tensor  # shot-to-shot sd at log scale 0, by SHOT_CHANNELS

    @classmethod
    def fit(cls, full: Population, draws: int, seed: int) -> "GaussianPopulation":
        golfers = full.sample(draws, make_generator(seed))
        base_sd = full.base_shot_sd()
        mean, cov = {}, {}
        for kind in KINDS:
            v = golfer_vectors(golfers, base_sd, kind)
            mean[kind], cov[kind] = v.mean(0), torch.cov(v.T)
        return cls(full, mean, cov, full.structured_correlation(), base_sd)

    def sample(self, n: int, kind: str, generator: torch.Generator) -> Golfers:
        """n golfers for a slot of this kind. Both trait columns hold the same vector; only the
        kind's column is used. Handicap is NaN: Tier S golfers have none."""
        chol = torch.linalg.cholesky(self.cov[kind])
        z = torch.randn(n, len(GOLFER), generator=generator, dtype=torch.float64)
        v = self.mean[kind] + z @ chol.T
        lie = self.full.params["lie_error_mean"].sample_si((n,), generator)
        adaptation = {k: p.sample_si((n,), generator) for k, p in self.full.adaptation.items()}
        return self.golfers(v, lie, adaptation)

    def golfers(
        self, v: torch.Tensor, lie: torch.Tensor, adaptation: dict[str, torch.Tensor]
    ) -> Golfers:
        """Golfers from their vectors (n, len(GOLFER)), lie errors and adaptation coefficients."""
        n = v.shape[0]
        both = {name: torch.stack([v[:, i], v[:, i]], dim=-1) for i, name in enumerate(GOLFER)}
        log_scale = torch.stack(
            [v[:, GOLFER.index("control_log" if c in ("path", "face") else "contact_log")]
             for c in SHOT_CHANNELS],
            dim=-1,
        )  # fmt: skip
        fixed = {k: self.full.params[k].si for k in (
            "iron_strike_scale", "fat_height", "fat_log_loss_10mm", "fat_power",
            "iron_speed_log_per_length", "iron_attack_per_length", "iron_loft_per_static_loft",
            "speed_length_knee", "inertia_butt_offset", "inertia_grip_radius",
        )}  # fmt: skip
        return Golfers(
            female=torch.zeros(n, dtype=torch.bool),
            handicap=torch.full((n,), torch.nan, dtype=torch.float64),
            speed=both["speed_log"].exp(),
            attack=both["attack"],
            path=both["path"],
            face=both["face"],
            loft=both["loft"],
            strike_toe=both["strike_toe"],
            strike_high=both["strike_high"],
            lie_error=lie,
            ball_softness=torch.zeros(n, dtype=torch.float64),  # one tour-type ball
            shot_sd=log_scale.exp() * self.base_sd,
            shot_corr=self.corr.expand(n, -1, -1),
            adaptation=adaptation,
            **fixed,
        )

    def with_mean(self, kind: str, mean: torch.Tensor) -> "GaussianPopulation":
        return dataclasses.replace(self, mean=self.mean | {kind: mean})
