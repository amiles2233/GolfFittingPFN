"""Config schemas.

A prior parameter or physical constant is a `Param`: a distribution, a unit, a source id and a
confidence level. The source id and confidence are mandatory, so a value cannot enter a config
without saying where it came from and how far to trust it.
"""

import math
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from golfpfn.units import to_si


class Confidence(StrEnum):
    WELL_ESTABLISHED = "well-established"
    PLAUSIBLE = "plausible"
    GUESS = "guess"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fixed(_Strict):
    dist: Literal["fixed"]
    value: float


class Normal(_Strict):
    dist: Literal["normal"]
    mean: float
    sd: float = Field(gt=0)


class LogNormal(_Strict):
    """Parameterized by the median and the sd of the log."""

    dist: Literal["lognormal"]
    median: float = Field(gt=0)
    sigma: float = Field(gt=0)


class HalfNormal(_Strict):
    dist: Literal["halfnormal"]
    sd: float = Field(gt=0)


class Uniform(_Strict):
    dist: Literal["uniform"]
    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> "Uniform":
        if not self.low < self.high:
            raise ValueError("low must be below high")
        return self


class TruncNormal(_Strict):
    """Normal(mean, sd) restricted to [low, high]. mean and sd are those of the parent normal."""

    dist: Literal["truncnormal"]
    mean: float
    sd: float = Field(gt=0)
    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> "TruncNormal":
        if not self.low < self.high:
            raise ValueError("low must be below high")
        return self


DistSpec = Annotated[
    Fixed | Normal | LogNormal | HalfNormal | Uniform | TruncNormal,
    Field(discriminator="dist"),
]

SOURCE_ID_PATTERN = r"^[a-z0-9][a-z0-9-]*$"


class _Sourced(_Strict):
    unit: str
    source_id: str = Field(pattern=SOURCE_ID_PATTERN)
    confidence: Confidence
    note: str | None = None

    @property
    def to_si(self) -> float:
        """SI value of one of this quantity's units."""
        return to_si(self.unit)

    @model_validator(mode="after")
    def _check_provenance(self) -> Self:
        to_si(self.unit)  # raises on an unknown unit
        if self.source_id == "own-judgment" and self.confidence is not Confidence.GUESS:
            raise ValueError("source_id 'own-judgment' requires confidence 'guess'")
        return self


class Param(_Sourced):
    """One sourced quantity. In YAML the distribution fields sit alongside the provenance fields:

    air_density:
      dist: fixed
      value: 1.225
      unit: kg/m^3
      source_id: iso-2533-standard-atmosphere
      confidence: well-established
    """

    spec: DistSpec

    @model_validator(mode="before")
    @classmethod
    def _nest_distribution(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "spec" in data:
            return data
        provenance = {"unit", "source_id", "confidence", "note"}
        return {
            **{k: v for k, v in data.items() if k in provenance},
            "spec": {k: v for k, v in data.items() if k not in provenance},
        }

    def sample(self, shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
        """Draws in the config's own unit."""
        return sample(self.spec, shape, generator)

    def sample_si(self, shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
        return self.sample(shape, generator) * self.to_si

    @property
    def si(self) -> float:
        """SI value of a `fixed` parameter."""
        if not isinstance(self.spec, Fixed):
            raise TypeError(f"expected a fixed parameter, got {self.spec.dist}")
        return self.spec.value * self.to_si


class Table(_Sourced):
    """A column of sourced numbers keyed by row name, e.g. club speed by handicap group."""

    values: dict[str, float]

    @property
    def si(self) -> dict[str, float]:
        return {k: v * self.to_si for k, v in self.values.items()}


def _std_normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sample(spec: DistSpec, shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Draw a float64 CPU tensor of the given shape. `Fixed` consumes no random numbers."""

    def z() -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    def u() -> torch.Tensor:
        return torch.rand(shape, generator=generator, dtype=torch.float64)

    match spec:
        case Fixed():
            return torch.full(shape, spec.value, dtype=torch.float64)
        case Normal():
            return spec.mean + spec.sd * z()
        case LogNormal():
            return spec.median * torch.exp(spec.sigma * z())
        case HalfNormal():
            return spec.sd * z().abs()
        case Uniform():
            return spec.low + (spec.high - spec.low) * u()
        case TruncNormal():
            # Inverse-CDF sampling. Loses precision when [low, high] lies many sd into one tail.
            p_low = _std_normal_cdf((spec.low - spec.mean) / spec.sd)
            p_high = _std_normal_cdf((spec.high - spec.mean) / spec.sd)
            p = p_low + (p_high - p_low) * u()
            x = spec.mean + spec.sd * math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
            return x.clamp(spec.low, spec.high)
    raise TypeError(f"unknown distribution spec: {spec!r}")


_PARAMS = TypeAdapter(dict[str, Param])
_TABLES = TypeAdapter(dict[str, Table])

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(path: Path | str) -> Any:
    with open(path) as f:
        return yaml.safe_load(f)


def load_params(path: Path | str) -> dict[str, Param]:
    """Load a YAML file that is a flat mapping of name -> Param."""
    return _PARAMS.validate_python(load_yaml(path))


def load_tables(path: Path | str) -> dict[str, Table]:
    """Load a YAML file that is a flat mapping of column name -> Table."""
    return _TABLES.validate_python(load_yaml(path))


def load_mixed(path: Path | str) -> tuple[dict[str, Param], dict[str, Table]]:
    """Load a YAML file whose entries are Params (with `dist`) and Tables (with `values`)."""
    raw = load_yaml(path)
    params = {k: v for k, v in raw.items() if isinstance(v, dict) and "dist" in v}
    tables = {k: v for k, v in raw.items() if isinstance(v, dict) and "values" in v}
    other = raw.keys() - params.keys() - tables.keys()
    if other:
        raise ValueError(f"{path}: entries that are neither params nor tables: {sorted(other)}")
    return _PARAMS.validate_python(params), _TABLES.validate_python(tables)


def load_fixed(path: Path | str) -> dict[str, float]:
    """Load a YAML file of `fixed` params as SI floats."""
    return {name: p.si for name, p in load_params(path).items()}
