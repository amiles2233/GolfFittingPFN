"""Skills and handicap.

A golfer has three traits a launch monitor can see, all on a log scale: club speed, scatter of
centre contact, and scatter of face and path. Handicap is a result of them and of the rest of the
game (short game, putting, course management):

    level = w . traits + rest,    log(handicap + shift) = mu + s * level

with level ~ N(0, 1), positive being worse. The weights w are not configured, because no source
gives them. The data give the slope b of each trait on handicap, and we assume a covariance R of the
traits among golfers of the same handicap. Those fix the population covariance S = b b' + R and the
weights w = S^-1 b (`weights`), for any R.

- General ability shows up as b b': worse golfers are slower, miss the centre more and control the
  face less, all together.
- Trade-offs show up as R: a fast golfer who still plays off 20 tends to be wild. R also carries any
  direct cost of swinging hard, which these data cannot separate from the trade-off.

Published sources disagree on club speed at a given handicap and sex by more than their sampling
error. The speed line is their average, and their disagreement (`speed_source_sd`) is added to the
spread of speed in R, so it differs between men and women. Mean driver attack angle is treated the
same way (`attack_shift`, `attack_source_sd`, used in golfer.py). `of_source` gives golfers as one
source has them, for comparing the simulator with that source.

Everything is jointly Gaussian, so drawing traits and computing the level is the same as drawing the
level and then the traits given it, N(b * level, R). `draw_traits` does the latter, which makes
conditioning on a handicap exact.
"""

from dataclasses import dataclass, replace
from math import log, sqrt

import torch

TRAITS = ("speed", "contact", "control")  # log speed, log scatter, log scatter
_SEXES = ("male", "female")


@dataclass(frozen=True)
class SkillModel:
    tables: dict[str, dict[str, float]]  # configs/prior/skills.yaml
    reference_handicap: float
    scatter_slope: dict[str, float]  # contact and control, log per stroke at the reference handicap

    def _scale(self, sex: str) -> tuple[float, float, float]:
        """mu, s and shift of the shifted lognormal handicap distribution."""
        mean, sd, shift = (
            self.tables[k][sex] for k in ("handicap_mean", "handicap_sd", "handicap_shift")
        )
        s = sqrt(log(1.0 + (sd / (mean + shift)) ** 2))
        return log(mean + shift) - s**2 / 2.0, s, shift

    def level(self, handicap: torch.Tensor, female: torch.Tensor) -> torch.Tensor:
        (m, sm, cm), (f, sf, cf) = (self._scale(x) for x in _SEXES)
        men = (torch.log((handicap + cm).clamp(min=0.5)) - m) / sm
        return torch.where(female, (torch.log((handicap + cf).clamp(min=0.5)) - f) / sf, men)

    def handicap(self, level: torch.Tensor, female: torch.Tensor) -> torch.Tensor:
        (m, sm, cm), (f, sf, cf) = (self._scale(x) for x in _SEXES)
        return torch.where(female, torch.exp(f + sf * level) - cf, torch.exp(m + sm * level) - cm)

    def strokes_per_level(self, sex: str) -> float:
        """d handicap / d level at the reference handicap."""
        _, s, shift = self._scale(sex)
        return s * (self.reference_handicap + shift)

    def from_reference(self, handicap: torch.Tensor, female: torch.Tensor) -> torch.Tensor:
        """Level relative to the reference handicap, in strokes at that handicap."""
        reference = torch.full_like(handicap, self.reference_handicap)
        strokes = torch.where(
            female, self.strokes_per_level("female"), self.strokes_per_level("male")
        )
        return (self.level(handicap, female) - self.level(reference, female)) * strokes

    def slopes(self, sex: str) -> torch.Tensor:
        """b: change in each trait per unit of level."""
        speed = self.tables["speed_log_per_handicap"][sex]
        per_stroke = [speed, self.scatter_slope["contact"], self.scatter_slope["control"]]
        return torch.tensor(per_stroke, dtype=torch.float64) * self.strokes_per_level(sex)

    def of_source(self, source: str) -> "SkillModel":
        """Golfers with the club speeds and driver attack angles of one source: r22, trackman or
        shanghai."""
        names = ("driver_speed", "speed_log_per_handicap", "attack_shift")
        line = {k: self.tables[f"{source}_{k}"] for k in names}
        agreed = {k: dict.fromkeys(_SEXES, 0.0) for k in ("speed_source_sd", "attack_source_sd")}
        return replace(self, tables=self.tables | line | agreed)

    def same_handicap_covariance(self, sex: str) -> torch.Tensor:
        """R: covariance of the traits among golfers of equal handicap."""
        sd = torch.tensor([self.tables["trait_sd"][t] for t in TRAITS], dtype=torch.float64)
        sd[0] = torch.hypot(sd[0], sd.new_tensor(self.tables["speed_source_sd"][sex]))
        corr = torch.eye(3, dtype=torch.float64)
        for pair, value in self.tables["trait_corr"].items():
            i, j = (TRAITS.index(t) for t in pair.split("_"))
            corr[i, j] = corr[j, i] = value
        return corr * torch.outer(sd, sd)

    def weights(self, sex: str) -> dict[str, float]:
        """Effect of one population sd of each trait on level, and the sd of the rest."""
        b = self.slopes(sex)
        cov = torch.outer(b, b) + self.same_handicap_covariance(sex)
        w = torch.linalg.solve(cov, b)
        effect = (w * cov.diagonal().sqrt()).tolist()
        return dict(zip(TRAITS, effect, strict=True)) | {"rest": sqrt(1.0 - (w @ b).item())}

    def draw_traits(
        self, handicap: torch.Tensor, female: torch.Tensor, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        """Traits relative to an average golfer at the reference handicap."""
        reference = torch.full_like(handicap, self.reference_handicap)
        level = self.level(handicap, female) - self.level(reference, female)
        b = torch.where(female[:, None], self.slopes("female"), self.slopes("male"))
        z = torch.randn(len(handicap), 3, generator=generator, dtype=torch.float64)
        men, women = (
            z @ torch.linalg.cholesky(self.same_handicap_covariance(sex)).T for sex in _SEXES
        )
        traits = level[:, None] * b + torch.where(female[:, None], women, men)
        return dict(zip(TRAITS, traits.unbind(-1), strict=True))
