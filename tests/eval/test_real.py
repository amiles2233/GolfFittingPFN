"""The same-club check: known answers for its scores, and one pass with an untrained network."""

import math

import pytest
import torch
from scipy import stats

from golfpfn.eval.real import (
    METHODS,
    advantage,
    crps_t,
    groups,
    leave_one_out,
    prior_shots,
    random_contexts,
    score,
    simulate,
    summarize,
)
from golfpfn.ingest.schema import ClubRecord, Session, Shot
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.models.pfn.transformer import PFN, PFNConfig
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.sim.pipeline import Simulator
from golfpfn.tasks.encoding import decode_context
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import YARD


@pytest.mark.parametrize("df", [3.0, 4.0, 19.0])
@pytest.mark.parametrize("y", [-4.0, 0.0, 1.3])
def test_student_t_crps_matches_the_integral(df, y):
    z = torch.linspace(-3000, 3000, 6_000_001, dtype=torch.float64)
    f = torch.from_numpy(stats.t.cdf(z.numpy(), df))
    brute = float(torch.trapezoid((f - (z >= y).double()) ** 2, z))
    assert float(crps_t(torch.tensor(df), torch.tensor(y))) == pytest.approx(brute, abs=1e-3)


def test_contexts_leave_out_what_they_should():
    assert torch.equal(leave_one_out(4).sum(1), torch.full((4,), 3))
    masks = random_contexts(9, 5, 200, make_generator(0))
    assert (masks.sum(1) == 5).all()
    assert (masks.double().mean(0) - 5 / 9).abs().max() < 0.15  # no shot is favoured


CARRIES = [120.0, 130.0, 125.0, 60.0, 135.0, 128.0]


def session() -> Session:
    shots = [
        Shot(club="A", ball_speed=45.0, launch_angle=0.3, azimuth=0.0, spin_rate=600.0,
             spin_axis=0.0, club_speed=33.0, carry=c * YARD, lateral=(i - 2) * YARD,
             partial=c == 60.0)
        for i, c in enumerate(CARRIES)
    ]  # fmt: skip
    shots.append(shots[0].model_copy(update={"club": "B"}))
    clubs = {"A": ClubRecord(slot="8i"), "B": ClubRecord(slot="driver")}
    return Session(golfer_id="g", session_id="s", monitor="ball_only", clubs=clubs, shots=shots)


@pytest.fixture(scope="module")
def fast_sim():
    return Simulator.load(fast=True)


@pytest.fixture(scope="module")
def model(task_generator):
    batch = task_generator.shard(0)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16))
    net.featurizer.fit(batch.context, batch.context_mask, batch.query)
    bars = [Bars.from_samples(batch.targets[..., t], 16) for t in range(len(TARGETS))]
    return Trained(net.eval(), bars)


def test_check_end_to_end(fast_sim, model):
    (group,) = groups([session()], fast_sim.catalogue, 5)  # B was hit once
    assert group.n == 5  # the partial swing is out
    prior = prior_shots(group, fast_sim, 500, make_generator(0))
    out = score(model, group, leave_one_out(5), prior, make_generator(1))
    held_out = ~leave_one_out(5)
    for m in METHODS:
        for v in out[m].values():
            assert v.shape == (1, 5, 5, 2)
            assert torch.equal(~v[0, ..., 0].isnan(), held_out)  # context shots are not scored

    # The own-average baseline, by hand, for the first shot from the other four.
    rest = torch.tensor([130.0, 125.0, 135.0, 128.0], dtype=torch.float64)
    scale = float(rest.std()) * math.sqrt(1 + 1 / 4)
    z = (120 - float(rest.mean())) / scale
    own = out["own average"]
    assert float(own["error"][0, 0, 0, 0]) == pytest.approx(float(rest.mean()) - 120)
    assert float(own["pit"][0, 0, 0, 0]) == pytest.approx(stats.t.cdf(z, 3))
    expected = scale * float(crps_t(torch.tensor(3.0), torch.tensor(z)))
    assert float(own["crps"][0, 0, 0, 0]) == pytest.approx(expected)

    s = summarize([out])
    gain, se = advantage(s, "own average")
    d = s["own average"]["shots"] - s["PFN"]["shots"]
    assert torch.allclose(gain, d.mean(1)) and torch.allclose(se, d.std(1) / 5**0.5)


def test_identical_context_shots_are_a_point_prediction(fast_sim, model):
    same = session()
    shots = [s.model_copy(update={"carry": 100.0}) for s in same.shots[:5]]
    shots[0] = shots[0].model_copy(update={"carry": 107.0})
    (group,) = groups([same.model_copy(update={"shots": shots})], fast_sim.catalogue, 4)
    prior = prior_shots(group, fast_sim, 100, make_generator(0))
    n = group.n
    own = score(model, group, leave_one_out(n), prior, make_generator(1))["own average"]
    assert float(own["crps"][0, 0, 0, 0]) == pytest.approx(7.0 / YARD)
    assert float(own["pit"][0, 0, 0, 0]) == 1.0


def test_held_out_shot_does_not_leak(fast_sim, model):
    (group,) = groups([session()], fast_sim.catalogue, 5)
    context = group.context.clone()
    mask, query = leave_one_out(5)[:1], context[:, :1, : model.model.featurizer.spec_mean.numel()]
    before = model.logits({"context": context, "context_mask": mask, "query": query})
    n_spec = query.shape[-1]
    context[0, 0, n_spec:] = 99.0
    after = model.logits({"context": context, "context_mask": mask, "query": query})
    assert torch.equal(before, after)


def test_simulated_golfers_look_like_the_real_group(fast_sim):
    real = groups([session()], fast_sim.catalogue, 5)
    (fake,) = simulate(real, fast_sim, 50, make_generator(0))
    assert fake.context.shape == (50, *real[0].context.shape[1:])
    a, b = decode_context(real[0].context), decode_context(fake.context)
    assert torch.equal(a["spec"][0], b["spec"][0]) and a["monitor"][0, 0] == b["monitor"][0, 0]
    assert torch.equal(a["mask"][0], b["mask"][0])
    carry = b["values"][..., CHANNELS.index("carry")]
    assert torch.equal(carry, fake.outcomes[..., 0])
