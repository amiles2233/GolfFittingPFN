import math

import pytest
import torch
from pydantic import ValidationError

from golfpfn.config import Confidence, Param, load_params
from golfpfn.rng import make_generator

PROVENANCE = {"unit": "m/s", "source_id": "own-judgment", "confidence": "guess"}


def param(**dist) -> Param:
    return Param.model_validate({**dist, **PROVENANCE})


def test_param_parses_flat_yaml_form():
    p = param(dist="normal", mean=40.0, sd=5.0)
    assert p.spec.mean == 40.0
    assert p.confidence is Confidence.GUESS


@pytest.mark.parametrize("missing", ["source_id", "confidence", "unit"])
def test_param_requires_provenance(missing):
    data = {"dist": "fixed", "value": 1.0, **PROVENANCE}
    del data[missing]
    with pytest.raises(ValidationError):
        Param.model_validate(data)


def test_param_rejects_unknown_confidence():
    with pytest.raises(ValidationError):
        Param.model_validate({"dist": "fixed", "value": 1.0, **PROVENANCE, "confidence": "likely"})


def test_param_rejects_malformed_source_id():
    with pytest.raises(ValidationError):
        Param.model_validate(
            {"dist": "fixed", "value": 1.0, **PROVENANCE, "source_id": "Smith 1994"}
        )


def test_own_judgment_must_be_a_guess():
    with pytest.raises(ValidationError, match="own-judgment"):
        Param.model_validate(
            {"dist": "fixed", "value": 1.0, **PROVENANCE, "confidence": "well-established"}
        )


def test_param_rejects_unknown_fields_and_distributions():
    with pytest.raises(ValidationError):
        param(dist="normal", mean=0.0, sd=1.0, skew=2.0)
    with pytest.raises(ValidationError):
        param(dist="cauchy", loc=0.0, scale=1.0)


@pytest.mark.parametrize(
    "dist",
    [
        {"dist": "normal", "mean": 0.0, "sd": 0.0},
        {"dist": "lognormal", "median": -1.0, "sigma": 0.3},
        {"dist": "uniform", "low": 2.0, "high": 1.0},
        {"dist": "truncnormal", "mean": 0.0, "sd": 1.0, "low": 1.0, "high": 1.0},
    ],
)
def test_param_rejects_invalid_distribution_parameters(dist):
    with pytest.raises(ValidationError):
        param(**dist)


N = 200_000


def draws(**dist) -> torch.Tensor:
    return param(**dist).sample((N,), make_generator(0))


def test_samples_are_float64_and_deterministic():
    p = param(dist="normal", mean=1.0, sd=2.0)
    a = p.sample((5, 3), make_generator(7))
    b = p.sample((5, 3), make_generator(7))
    assert a.dtype == torch.float64 and a.shape == (5, 3)
    assert torch.equal(a, b)


def test_fixed():
    x = draws(dist="fixed", value=3.5)
    assert torch.all(x == 3.5)


def test_normal_moments():
    x = draws(dist="normal", mean=1.0, sd=2.0)
    assert x.mean().item() == pytest.approx(1.0, abs=0.02)
    assert x.std().item() == pytest.approx(2.0, rel=0.01)


def test_lognormal_median_and_log_sd():
    x = draws(dist="lognormal", median=40.0, sigma=0.25)
    assert x.median().item() == pytest.approx(40.0, rel=0.01)
    assert x.log().std().item() == pytest.approx(0.25, rel=0.01)


def test_halfnormal_mean():
    x = draws(dist="halfnormal", sd=2.0)
    assert x.min().item() >= 0.0
    assert x.mean().item() == pytest.approx(2.0 * math.sqrt(2.0 / math.pi), rel=0.01)


def test_uniform_bounds_and_mean():
    x = draws(dist="uniform", low=-1.0, high=3.0)
    assert x.min().item() >= -1.0 and x.max().item() <= 3.0
    assert x.mean().item() == pytest.approx(1.0, abs=0.02)


def test_truncnormal_bounds_and_mean():
    # Standard normal truncated to [0, inf) has mean sqrt(2/pi); [0, 8] is the same to 1e-15.
    x = draws(dist="truncnormal", mean=0.0, sd=1.0, low=0.0, high=8.0)
    assert x.min().item() >= 0.0 and x.max().item() <= 8.0
    assert x.mean().item() == pytest.approx(math.sqrt(2.0 / math.pi), rel=0.01)


def test_truncnormal_wide_bounds_matches_normal():
    x = draws(dist="truncnormal", mean=5.0, sd=1.5, low=-100.0, high=100.0)
    assert torch.isfinite(x).all()
    assert x.mean().item() == pytest.approx(5.0, abs=0.02)
    assert x.std().item() == pytest.approx(1.5, rel=0.01)


def test_load_params(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(
        "speed:\n"
        "  dist: normal\n"
        "  mean: 40.0\n"
        "  sd: 5.0\n"
        "  unit: m/s\n"
        "  source_id: own-judgment\n"
        "  confidence: guess\n"
    )
    params = load_params(path)
    assert set(params) == {"speed"}
    assert params["speed"].unit == "m/s"


def test_load_params_rejects_unsourced(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("speed:\n  dist: fixed\n  value: 40.0\n  unit: m/s\n")
    with pytest.raises(ValidationError):
        load_params(path)
