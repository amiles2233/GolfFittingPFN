from dataclasses import fields
from pathlib import Path

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import CONTEXT_FEATURES, QUERY_FEATURES, club_number, decode_context
from golfpfn.tasks.generator import Generator
from golfpfn.tasks.schema import TARGETS, TaskBatch

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def batch(task_generator):
    return task_generator.shard(0)


def test_shapes_and_masks(batch, task_generator):
    exp = task_generator.experiment
    n, k = batch.n, exp.context_shots[1]
    assert batch.context.shape == (n, k, len(CONTEXT_FEATURES))
    assert batch.query.shape == (n, exp.candidates, len(QUERY_FEATURES))
    assert batch.targets.shape == (n, exp.candidates, exp.query_shots, len(TARGETS))
    shots = batch.context_mask.sum(1)
    assert shots.min() >= exp.context_shots[0] and shots.max() <= k
    d = decode_context(batch.context)
    assert not d["mask"][~batch.context_mask].any()
    assert (d["values"][~d["mask"]] == 0).all()
    assert torch.isfinite(batch.context).all() and torch.isfinite(batch.targets).all()


def identical(a: TaskBatch, b: TaskBatch) -> bool:
    """Bitwise equal, NaN where NaN (hole length for irons, pin for drivers)."""
    return all(
        torch.equal(x.nan_to_num(-1e300), y.nan_to_num(-1e300))
        if x.is_floating_point()
        else torch.equal(x, y)
        for x, y in ((getattr(a, f.name), getattr(b, f.name)) for f in fields(TaskBatch))
    )


def test_same_shard_same_tasks_other_shard_other_tasks(task_generator, batch):
    assert identical(batch, task_generator.shard(0))
    assert not torch.equal(task_generator.shard(1).targets, batch.targets)


def test_first_query_is_club_a(batch):
    d = decode_context(batch.context)
    first_row_spec = d["spec"][:, 0]  # the first context shot is always with club A
    assert torch.equal(first_row_spec, batch.query[:, 0])
    one_club = ~batch.two_clubs
    rows = d["spec"][one_club]
    assert (rows == batch.query[one_club, 0][:, None]).all()


def test_two_club_tasks_use_a_second_club_for_the_last_third(batch, task_generator):
    d = decode_context(batch.context)
    p = task_generator.experiment.p_two_clubs
    assert batch.two_clubs.double().mean().item() == pytest.approx(p, abs=0.1)
    i = batch.two_clubs.nonzero()[0, 0]
    k = int(batch.context_mask[i].sum())
    second = (d["spec"][i, :k] != batch.query[i, 0]).any(-1)
    assert second[: k - k // 3].sum() == 0
    # The second club may match club A by chance in every field; it nearly never does.


def test_monitor_channels_follow_the_monitor(batch):
    d = decode_context(batch.context)
    camera = batch.monitor == 0
    toe = CHANNELS.index("strike_toe")
    assert d["mask"][camera][..., toe][batch.context_mask[camera]].all()
    assert not d["mask"][~camera][..., toe].any()


def test_better_golfers_gain_more_strokes(batch):
    r = torch.corrcoef(torch.stack([batch.handicap, batch.expected_sg[:, 0]]))[0, 1]
    assert r < -0.3


def test_candidates_differ_from_club_a_at_the_configured_rate(task_generator):
    perturb = task_generator.perturb
    club = task_generator.sim.catalogue["7i"]
    variants = perturb(club, 4000, perturb.p_candidate, make_generator(3))
    changed = (variants.loft != club.loft).double().mean().item()
    assert changed == pytest.approx(perturb.p_candidate, abs=0.03)
    assert variants.shaft_flex.min() >= 0 and variants.shaft_flex.max() <= 2


def test_tier_s_has_no_mishits_and_uses_the_emulator():
    generator = Generator.load(FIXTURES / "experiment_s.yaml")
    assert generator.sim.emulator_only and not generator.tier.mishits
    batch = generator.shard(0)
    assert torch.isfinite(batch.targets).all()
    assert (batch.monitor == 0).all()


def test_tier_s_golfers_are_the_gaussian_population():
    """Tier S tasks draw golfers from the Gaussian population and record them (A-094)."""
    generator = Generator.load(FIXTURES / "experiment_s.yaml")
    batch = generator.shard(1)
    g = generator.gaussian
    assert torch.isnan(batch.handicap).all()
    for i, kind in enumerate(generator.experiment.slots):
        sel = batch.slot == i
        v = batch.latent[sel, : len(g.mean["driver"])]
        kind = "driver" if kind == "driver" else "iron"
        z = (v.mean(0) - g.mean[kind]) / (g.cov[kind].diag().sqrt() / sel.sum() ** 0.5)
        assert z.abs().max() < 4.5


def test_context_rows_carry_the_club_number(batch, task_generator):
    slots = list(task_generator.experiment.slots)
    number = decode_context(batch.context)["spec"][..., 0]
    want = torch.tensor([club_number(slots[int(s)]) for s in batch.slot], dtype=torch.float64)
    assert (number[batch.context_mask] == want[:, None].expand_as(number)[batch.context_mask]).all()
    assert (batch.query[..., 0] == want[:, None]).all()


def test_save_and_load_round_trip(batch, tmp_path):
    batch.save(tmp_path / "b.pt")
    again = TaskBatch.load(tmp_path / "b.pt")
    assert identical(batch, again)
