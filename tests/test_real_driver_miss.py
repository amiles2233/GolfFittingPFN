"""The arithmetic behind docs/real_driver_miss.md: quantiles whose average is the predicted mean,
their split into parts, and what v5 is told about deleted shots."""

import pytest
import real_driver_miss as script
import torch

from golfpfn.eval.real import Group
from golfpfn.models.pfn.bars import Bars
from golfpfn.rng import make_generator
from golfpfn.sim.club import load_catalogue
from golfpfn.tasks.encoding import CONTEXT_FEATURES, SOME, decode_context, dropped_code
from golfpfn.units import YARD


@pytest.mark.parametrize("topped", [0.0, 0.05])
def test_quantiles_average_to_the_mean(topped):
    g = make_generator(7)
    carry = 180 + 15 * torch.randn(20000, generator=g, dtype=torch.float64)
    carry[: int(topped * len(carry))] = 0.0
    bars = Bars.from_samples(carry, 64)
    assert (bars.atom is not None) == (topped > 0)
    logits = torch.randn(3, 64, generator=g, dtype=torch.float64)
    q = script.quantiles(bars, logits)
    assert (q.diff(dim=-1) >= 0).all()
    torch.testing.assert_close(q.mean(-1), bars.mean(logits) / YARD, atol=0.1, rtol=0)
    torch.testing.assert_close(sum(script.split(q)), q.mean(-1))


@pytest.mark.parametrize(("count", "code"), [(0, 0), (3, 3), (None, SOME)])
def test_what_is_said_is_what_the_encoder_writes(count, code):
    rows = torch.zeros(1, 4, len(CONTEXT_FEATURES), dtype=torch.float64)
    d = Group("s", "c", "driver", "ball_only", load_catalogue()["driver"], rows, rows[..., :2])
    told = script.said(d, count).context
    assert (dropped_code(decode_context(told)) == code).all()
    assert (rows == 0).all()  # the golfer's own rows are left alone
