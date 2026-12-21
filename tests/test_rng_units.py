import math

import pytest
import torch

from golfpfn import units
from golfpfn.rng import make_generator


def draw(*key: int) -> torch.Tensor:
    return torch.randn(1000, generator=make_generator(*key), dtype=torch.float64)


def test_same_key_same_stream():
    assert torch.equal(draw(1, 2, 3), draw(1, 2, 3))


def test_different_keys_give_different_streams():
    base = draw(1, 2, 3)
    for other in [(2, 2, 3), (1, 3, 3), (1, 2, 4), (1, 2), (1, 2, 3, 0)]:
        assert not torch.equal(base, draw(*other))


def test_streams_are_uncorrelated():
    a, b = draw(0, 0), draw(0, 1)
    corr = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    assert abs(corr) < 0.15  # ~4.7 sd for n=1000


def test_negative_keys_are_rejected():
    with pytest.raises(ValueError):
        make_generator(-1)


def test_unit_factors():
    assert 100.0 * units.MPH == pytest.approx(44.704)
    assert 300.0 * units.YARD == pytest.approx(274.32)
    assert 45.0 * units.INCH == pytest.approx(1.143)
    assert 180.0 * units.DEG == pytest.approx(math.pi)
    assert 60.0 * units.RPM == pytest.approx(2.0 * math.pi)
    assert 45.93 * units.GRAM == pytest.approx(0.04593)


def test_compound_units():
    assert units.to_si("mph/in") == pytest.approx(units.MPH / units.INCH)
    assert units.to_si("1/stroke") == 1.0
    with pytest.raises(ValueError):
        units.to_si("furlong")
