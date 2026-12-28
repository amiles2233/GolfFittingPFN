"""The CatBoost comparison's own arithmetic; CatBoost itself is optional and not needed here."""

import boosting
import numpy as np
import torch
from boosting import bars_quantiles, gain_rows, gains, judge, levels, picks, training_rows

from golfpfn.models.pfn.bars import Bars
from golfpfn.rng import make_generator


def test_quantiles_invert_the_cdf_with_and_without_an_atom():
    g = make_generator(0)
    values = torch.randn(20_000, generator=g, dtype=torch.float64) * 3 + 5
    for atom in (False, True):
        v = torch.where(torch.rand(20_000, generator=g) < 0.05, 0.0, values) if atom else values
        bars = Bars.from_samples(v, 64)
        assert (bars.atom is not None) == atom
        logits = torch.randn(7, 64, generator=g, dtype=torch.float64)
        at = levels(25)
        z = bars_quantiles(bars, logits, at)
        cdf = bars.cdf(logits[:, None, :], z)
        assert (z.diff(dim=-1) >= 0).all()
        assert (cdf >= torch.as_tensor(at) - 1e-6).all()
        off_atom = z.abs() > 1e-6
        torch.testing.assert_close(
            cdf[off_atom], torch.as_tensor(at).expand_as(cdf)[off_atom], atol=1e-6, rtol=0
        )


def test_levels_include_the_80_percent_interval():
    assert np.isclose(levels(25), 0.1).any() and np.isclose(levels(25), 0.9).any()


def test_gains_and_picks():
    level = np.array([1.0, 1.2, 0.9, 1.1, 0.5, 0.4, 0.3, 0.2])
    np.testing.assert_allclose(gains("level", level, 2)[0], [0.2, -0.1, 0.1])
    assert picks("level", gains("level", level, 2)).tolist() == [1, 0]
    np.testing.assert_allclose(gains("gain", level, 2)[1], [0.4, 0.3, 0.2])


def test_verdicts():
    assert judge(-0.02, 0.01, 0.03) == "tie"
    assert judge(-0.06, -0.01, 0.03) == "network ahead"
    assert judge(0.01, 0.06, 0.03) == "CatBoost ahead"
    assert judge(-0.05, 0.01, 0.03) == "unresolved"


def test_gain_rows_match_the_plain_loader(tmp_path, monkeypatch):
    run = tmp_path / boosting.load_yaml(boosting.MARKS)["train"]
    run.mkdir()
    g = np.random.default_rng(0)
    for k in range(3):
        x = g.normal(size=(5, 4, 7)).astype(np.float32)
        y = g.normal(size=(5, 4, 6, len(boosting.TARGETS))).astype(np.float32)
        np.savez(run / f"table_{k:04d}.npz", x=x, y=y)
    monkeypatch.setattr(boosting, "RUNS", tmp_path)
    arm = {"sessions": 12, "one_row": False}
    for a, b in zip(gain_rows(12), training_rows("gain", arm, 0), strict=True):
        np.testing.assert_array_equal(a, b)
