"""Session-size study: sessions of a design for a known golfer, and the decision rule."""

import dataclasses
from pathlib import Path

import pytest
import torch

from golfpfn.config import load_yaml
from golfpfn.eval.session_size import (
    Design,
    Study,
    decide,
    plain_average,
    plain_pick,
    probe_club,
    session,
    swings,
)
from golfpfn.models.bayes.tier_s import SHOT_SPEC, TaskInputs, golfers_from_latent, query_clubs
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import SPEC_FIELDS, decode_context
from golfpfn.tasks.generator import MAX_FLEX, PERTURBED, Generator
from golfpfn.utility.holes import Holes

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
STUDY = ROOT / "configs" / "experiments" / "session_size.yaml"


@pytest.fixture(scope="module")
def gen():
    return Generator.load(FIXTURES / "experiment_s.yaml")


@pytest.fixture(scope="module")
def batch(gen):
    b = gen.shard(0)
    driver = int((b.query[:, 0, 0] == 1).nonzero()[0])
    iron = int((b.query[:, 0, 0] != 1).nonzero()[0])
    return b[torch.tensor([driver, iron])]


def test_study_config():
    study = Study.load(STUDY)
    names = [d.name for d in study.designs]
    assert len(names) == len(set(names))
    assert all(d.a > 0 for d in study.designs)
    probe = load_yaml(STUDY)["probe"]
    assert {"unit", "source_id", "confidence"} <= set(probe)


def test_design_shots():
    assert Design("x", a=10, probe=5, candidates=3).shots(4) == 10 + 5 + 3 * 3


@pytest.mark.parametrize("row", [0, 1])
def test_probe_club_moves_every_field(gen, batch, row):
    slot, clubs = query_clubs(batch.query[row], gen.sim.catalogue)
    probe = probe_club(gen, clubs[0], slot, 2.0)
    kind = "driver" if slot == "driver" else "iron"
    for f in PERTURBED:
        moved = float(getattr(probe, f) - getattr(clubs[0], f))
        assert moved == pytest.approx(2.0 * gen.perturb.sd[f][kind])
    step = float(probe.shaft_flex - clubs[0].shaft_flex)
    assert abs(step) == 1.0 and 0.0 <= float(probe.shaft_flex) <= MAX_FLEX


@pytest.mark.parametrize("row", [0, 1])
def test_session_layout(gen, batch, row):
    design = Design("x", a=4, probe=3, candidates=2)
    context, mask = session(gen, batch.latent[row], batch.query[row], design, 2.0,
                            make_generator(5, row))  # fmt: skip
    k = design.shots(batch.query.shape[1])
    assert context.shape[0] == k and mask.all()
    d = decode_context(context)
    assert d["club"].tolist() == [0] * 4 + [1] * 3 + [2] * 2 + [3] * 2 + [4] * 2
    assert d["mask"][:, CHANNELS.index("strike_toe")].all()  # a camera
    slot, clubs = query_clubs(batch.query[row], gen.sim.catalogue)
    expected = [clubs[0]] * 4 + [probe_club(gen, clubs[0], slot, 2.0)] * 3
    expected += [c for c in clubs[1:] for _ in range(2)]
    for j, club in enumerate(expected):
        for f in SHOT_SPEC:
            assert float(d["spec"][j, SPEC_FIELDS.index(f)]) == pytest.approx(
                float(getattr(club, f))
            )
    task = TaskInputs.from_context(context, mask)  # the reference model can read it
    assert task.k == k and task.slot == slot
    again, _ = session(gen, batch.latent[row], batch.query[row], design, 2.0,
                       make_generator(5, row))  # fmt: skip
    assert torch.equal(context, again)


def test_decide_ties_identical_candidates(gen, batch):
    """Common random numbers: a candidate identical to club A gets exactly its value."""
    query = batch.query[1].clone()
    query[1] = query[0]
    draws = batch.latent[1].expand(8, -1).clone()
    esg = decide(gen, draws, query, 64, make_generator(3))
    assert esg.shape == (query.shape[0],)
    assert esg[1] == esg[0]


@pytest.mark.parametrize("credit", [False, True])
@pytest.mark.parametrize("row", [0, 1])
def test_plain_average_matches_score(gen, batch, row, credit):
    """With equal shots per club, the plain average is Generator.score on the layout that
    Generator.truth builds, averaged over shots (and over hole multiples for a driver)."""
    gen = dataclasses.replace(gen, holes=Holes.load(iron_credit=credit))
    golfers = golfers_from_latent(gen, batch.latent[row][None])
    slot, clubs = query_clubs(batch.query[row], gen.sim.catalogue)
    g = make_generator(11, row)
    flights = [gen.sim.swing(golfers, slot, 32, g, club).flight for club in clubs]
    total = torch.stack([f.total for f in flights], 1)  # (1, c, 32)
    lateral = torch.stack([f.total_lateral for f in flights], 1)
    mean = torch.zeros(1, len(clubs), 4, dtype=torch.float64)
    mean[..., 1], mean[..., 3] = total.mean(-1), lateral.mean(-1)
    if slot == "driver":
        pin = torch.full_like(mean[..., 1], torch.nan)
        expected = torch.stack([
            gen.score(slot, total, lateral, mean, m * mean[:, 0, 1], pin).mean(-1)[0]
            for m in gen.holes.driver_multiple
        ]).mean(0)  # fmt: skip
    else:
        hole = torch.full((1,), torch.nan, dtype=torch.float64)
        expected = gen.score(slot, total, lateral, mean, hole, mean[..., 1]).mean(-1)[0]
    got = plain_average(gen, slot, list(total[0]), list(lateral[0]))
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("row", [0, 1])
def test_plain_pick(gen, batch, row):
    latent, query = batch.latent[row], batch.query[row]
    assert plain_pick(gen, latent, query, Design("x", a=10, probe=5), 2.0, make_generator(1)) == 0
    design = Design("x", a=6, probe=2, candidates=4)
    pick = plain_pick(gen, latent, query, design, 2.0, make_generator(7, row))
    slot, clubs, groups, shots = swings(gen, latent, query, design, 2.0, make_generator(7, row))
    f = shots.flight
    rows = [slice(0, 6)] + [slice(8 + 4 * j, 12 + 4 * j) for j in range(len(clubs) - 1)]
    sg = plain_average(gen, slot, [f.total[0, r] for r in rows],
                       [f.total_lateral[0, r] for r in rows])  # fmt: skip
    assert pick == int(sg.argmax())
    assert [n for _, n in groups] == [6, 2] + [4] * (len(clubs) - 1)
