"""Session designs in the task generator: what each design puts in the context."""

from pathlib import Path

import pytest
import torch

from golfpfn.tasks.encoding import SPEC_FIELDS, decode_context
from golfpfn.tasks.generator import MAX_FLEX, PERTURBED, SESSIONS, Generator, SessionMix

FIXTURES = Path(__file__).parents[1] / "fixtures"
SPEC = [SPEC_FIELDS.index(f) for f in SPEC_FIELDS if f != "number"]  # also in query rows


@pytest.fixture(scope="module")
def gen():
    return Generator.load(FIXTURES / "experiment_sessions.yaml")


@pytest.fixture(scope="module")
def batch(gen):
    return gen.shard(0)


def runs(spec_rows: torch.Tensor) -> list[tuple[torch.Tensor, int]]:
    """Consecutive runs of identical spec rows: (spec, length)."""
    out = []
    for row in spec_rows:
        if out and torch.equal(out[-1][0], row):
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((row, 1))
    return out


def test_every_design_drawn_and_shots_in_range(gen, batch):
    mix = SessionMix.from_experiment(gen.experiment)
    assert set(batch.session.tolist()) == set(range(len(SESSIONS)))
    k = batch.context_mask.sum(1)
    assert batch.context.shape[1] == mix.max_shots(gen.experiment.candidates) == 20 + 10
    for i in range(batch.n):
        name = SESSIONS[int(batch.session[i])]
        d = decode_context(batch.context[i, : int(k[i])])
        spec, with_a = d["spec"][:, SPEC], int((d["club"] == 0).sum())
        r = runs(spec)
        assert torch.equal(r[0][0], batch.query[i, 0, SPEC])  # club A first
        assert bool(batch.two_clubs[i]) == (name != "single")
        if name == "single":
            assert len(r) == 1 and 10 <= r[0][1] <= 25
        elif name == "second":  # the second club can match club A in every field
            assert 10 <= int(k[i]) <= 25
            assert len(r) == 1 or r[1][1] == int(k[i]) // 3
        elif name == "probe":
            assert len(r) == 2 and 10 <= r[0][1] <= 20 and 5 <= r[1][1] <= 10
        else:  # candidates, in query order; a candidate may repeat club A's spec
            n_each = (int(k[i]) - with_a) // 3
            rows = spec[-3 * n_each :].reshape(3, n_each, -1)
            assert 3 <= n_each <= 6
            for j in range(3):
                assert (rows[j] == batch.query[i, j + 1, SPEC]).all()


def test_probe_moves_every_field(gen):
    club = gen.sim.catalogue["driver"]
    g = torch.Generator().manual_seed(3)
    probe = gen.perturb.probe(club, 200, 2.0, g)
    for f in PERTURBED:
        moved = (getattr(probe, f) - getattr(club, f)).abs()
        torch.testing.assert_close(moved, torch.full_like(moved, 2.0 * gen.perturb.sd[f]["driver"]))
    step = (probe.shaft_flex - club.shaft_flex).abs()
    assert (step == 1).all() and (probe.shaft_flex >= 0).all()
    assert (probe.shaft_flex <= MAX_FLEX).all()


def test_original_mix_without_sessions(task_generator):
    mix = SessionMix.from_experiment(task_generator.experiment)
    assert set(mix.weight) == {"single", "second"}
    b = task_generator.shard(0)
    assert set(b.session.tolist()) <= {SESSIONS.index("single"), SESSIONS.index("second")}


def test_session_weights_must_sum_to_one(gen):
    import dataclasses

    bad = dataclasses.replace(gen.experiment, sessions={"single": {"weight": 0.5, "a": [10, 25]}})
    with pytest.raises(ValueError):
        SessionMix.from_experiment(bad)
