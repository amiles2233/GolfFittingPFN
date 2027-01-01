"""A club's average carry in two numbers (src/golfpfn/carry.py, A-143)."""

import dataclasses

import pytest
import torch

from golfpfn.carry import KINDS, N_FEATURES, Shown, kept_mean, kept_shots, least_carry
from golfpfn.models.pfn.bars import Bars
from golfpfn.rng import make_generator


def test_the_bad_shots_are_taken_out_of_a_prediction():
    """Against the same thing done to a large sample, tops at exactly 0 m included."""
    g = make_generator(1)
    x = 200 + 8 * torch.randn(400_000, generator=g, dtype=torch.float64)
    u = torch.rand(len(x), generator=g)
    x = torch.where(u < 0.1, x * 0.55, x)
    x = torch.where(u < 0.02, 0.0, x)
    bars = Bars.from_samples(x, 200)
    i = torch.bucketize(x, bars.borders[1:-1], right=True)
    i = torch.where(x == 0, bars.n_bins, i)
    logits = torch.bincount(i, minlength=bars.n_logits).double().log()
    kept = x[x >= 0.775 * x.median()]
    assert bars.atom == 0.0
    assert float(kept_mean(bars, logits, 0.775)) == pytest.approx(float(kept.mean()), abs=0.3)
    assert float(bars.mean(logits)) == pytest.approx(float(x.mean()), abs=0.3)
    assert float(kept_mean(bars, logits, 0.0)) == pytest.approx(float(x.mean()), abs=0.3)


def test_the_bad_shots_are_taken_out_of_shots():
    mean, noise = kept_shots(torch.tensor([200.0, 210.0, 190.0, 200.0, 60.0]).double(), 0.775)
    assert float(mean) == pytest.approx(200.0) and float(noise) == pytest.approx(200 / 3 / 4)
    assert 0.65 <= least_carry() <= 0.9  # as fitters' (configs/tasks/dropped.yaml)


def test_the_correction_is_learned_and_the_range_holds_its_share(tmp_path):
    g = make_generator(2)
    m = 20_000
    x = torch.rand(m, 2, N_FEATURES, generator=g, dtype=torch.float64)
    x[..., 0] = 1
    predicted = 150 + 60 * torch.rand(m, 2, generator=g, dtype=torch.float64)
    noise = torch.stack([torch.zeros(m), torch.full((m,), 9.0)], -1).double()
    z = torch.randn(m, 2, 2, generator=g, dtype=torch.float64)
    truth = predicted * 1.03 + 10 * z[..., 0] + noise.sqrt() * z[..., 1]
    net = tmp_path / "net.pt"
    net.write_bytes(b"net")
    from golfpfn.runs import file_hash

    cal = Shown.fit(x, predicted, truth, noise, 0.775, file_hash(net))
    inside, miss = cal.inside(x, predicted, truth, noise)
    assert (inside.double().mean(0) - 0.8).abs().max() < 0.015 and miss.mean(0).abs().max() < 0.3
    r = cal.range(x, predicted)
    assert r.shape == (m, len(KINDS), 3) and (r[..., 1] < r[..., 0]).all()

    cal.save(tmp_path / "carry.json")
    assert Shown.load(net, tmp_path / "carry.json") == cal
    dataclasses.replace(cal, checkpoint="other").save(tmp_path / "carry.json")
    with pytest.raises(RuntimeError, match="another network"):
        Shown.load(net, tmp_path / "carry.json")
