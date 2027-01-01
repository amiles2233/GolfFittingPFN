import dataclasses
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import (
    CONTEXT_FEATURES,
    QUERY_FEATURES,
    SPEC_FIELDS,
    club_number,
    decode_clubs,
    decode_context,
    unchanged,
)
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
        if x is not None or y is not None
    )


@pytest.mark.parametrize("truth_shots", [0, 256])
def test_iron_credit_moves_only_irons_strokes(task_generator, truth_shots):
    """The same tasks with the credit on: a changed iron's strokes gained move by the credit for its
    average total against club A's, and nothing else moves."""
    exp = dataclasses.replace(task_generator.experiment, truth_shots=truth_shots)
    off, on = (
        Generator.build(dataclasses.replace(exp, iron_credit=c), task_generator.tier).shard(0)
        for c in (None, True)
    )
    rate = Generator.build(dataclasses.replace(exp, iron_credit=True), task_generator.tier).holes
    credit = rate.iron_distance_credit * (off.pin - off.pin[:, :1]).nan_to_num(0.0)
    assert (credit[:, 1:] != 0).any() and (credit[:, 0] == 0).all()
    sg = TARGETS.index("sg")
    torch.testing.assert_close(on.targets[..., sg] - off.targets[..., sg],
                               credit[..., None].expand_as(off.targets[..., sg]))  # fmt: skip
    torch.testing.assert_close(on.expected_sg - off.expected_sg, credit)
    moved = {"targets", "expected_sg", "true_sg", "true_sg_diff_se"}
    assert identical(on, dataclasses.replace(off, **{f: getattr(on, f) for f in moved}))
    assert torch.equal(on.targets[..., :sg], off.targets[..., :sg])
    if truth_shots:
        driver = off.pin[:, 0].isnan()
        assert torch.equal(on.true_sg[driver], off.true_sg[driver])
        assert torch.equal(on.true_sg[:, 0], off.true_sg[:, 0])
        gain = (on.true_sg - off.true_sg)[~driver][:, 1:].flatten()
        assert torch.corrcoef(torch.stack([gain, credit[~driver][:, 1:].flatten()]))[0, 1] > 0.8


def test_same_shard_same_tasks_other_shard_other_tasks(task_generator, batch):
    assert identical(batch, task_generator.shard(0))
    assert not torch.equal(task_generator.shard(1).targets, batch.targets)


@pytest.fixture(scope="module")
def classes(classes_generator):
    return classes_generator.shard(0)


def test_first_query_is_club_a(classes):
    batch = classes
    d = decode_context(batch.context)
    first_row_spec = d["spec"][:, 0]  # the first context shot is always with club A
    assert torch.equal(first_row_spec, batch.query[:, 0, : len(SPEC_FIELDS)])
    one_club = ~batch.two_clubs
    want = batch.query[one_club, 0][:, None, : len(SPEC_FIELDS)]
    assert (d["spec"][one_club] == want).all(-1)[batch.context_mask[one_club]].all()


def test_two_club_tasks_use_a_second_club_for_the_last_third(batch, task_generator):
    d = decode_context(batch.context)
    p = task_generator.experiment.p_two_clubs
    assert batch.two_clubs.double().mean().item() == pytest.approx(p, abs=0.1)
    i = batch.two_clubs.nonzero()[0, 0]
    k = int(batch.context_mask[i].sum())
    assert (d["club"][i, : k - k // 3] == 0).all() and (d["club"][i, k - k // 3 : k] > 0).all()


def test_monitor_channels_follow_the_monitor(classes):
    batch = classes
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


def test_truth_shots_leave_the_task_unchanged_and_tie_identical_clubs(classes_generator, classes):
    """Evaluation truth comes from its own generator, so the rest of the task is the same; and
    the truth shots are paired across candidates, so a candidate identical to club A ties it."""
    task_generator, batch = classes_generator, classes
    exp = dataclasses.replace(task_generator.experiment, truth_shots=512)
    with_truth = dataclasses.replace(task_generator, experiment=exp).shard(0)
    stripped = dataclasses.replace(with_truth, true_sg=None, true_sg_diff_se=None, true_carry=None)
    assert identical(stripped, batch)
    assert with_truth.true_sg.shape == batch.expected_sg.shape
    se = with_truth.true_sg_diff_se
    assert se.shape == (batch.n, exp.candidates, exp.candidates)
    assert torch.equal(se, se.transpose(1, 2)) and (se.diagonal(dim1=1, dim2=2) == 0).all()
    same = unchanged(batch.query)[:, 1:]
    assert same.any()
    gap = with_truth.true_sg[:, 1:] - with_truth.true_sg[:, :1]
    # Exact up to rounding: Tier F's ODE fallback integrates the whole batch together.
    assert gap[same].abs().max() < 1e-8 and se[:, 0, 1:][same].max() < 1e-8
    # Paired shots make a difference precise: at 512 unpaired shots per club its SE would be
    # about 0.03 strokes, as large as the spread of the true gains themselves.
    assert se[:, 0, 1:][~same].median() < 0.15 * gap[~same].std()


def test_every_shift_applies_and_changes_the_simulator():
    from golfpfn.eval.shift import load_shift, shift_names, shifted_configs

    names = shift_names()
    assert {"adaptation_offset", "adaptation_wide", "noisy_monitors"} <= set(names)
    for name in names:
        assert load_shift(name)["description"]
        with shifted_configs(name) as configs:
            assert (configs / "physics" / "aero.yaml").exists()


def test_unknown_specs_and_other_heads(task_generator):
    b = task_generator.shard(0)
    q = decode_clubs(b.query)
    known, same = q["known"], q["same_head"]
    assert 0.3 < known.double().mean() < 0.9 and 0.3 < same[:, 1:].double().mean() < 0.7
    assert (q["spec"][..., 2:][~known] == 0).all()  # nothing leaks through a hidden column
    assert (q["change"][~q["change_known"]] == 0).all()
    assert q["change_known"][same].all()  # the same head adjusted: every change is known
    known_a = known[:, :1]
    other = ~same[..., None]
    assert torch.equal(q["change_known"] & other, known & known_a & other)
    d = decode_context(b.context)
    # A club's columns are the same on every shot, and club 0 is club A.
    for i in range(20):
        k = int(b.context_mask[i].sum())
        a = b.context[i, :k][d["club"][i, :k] == 0][:, : len(QUERY_FEATURES)]
        assert (a == b.query[i, 0]).all()


def test_devices_vary_and_leave_gaps(task_generator, batch):
    d = decode_context(batch.context)
    names = task_generator.sim.readings.weight
    assert len(set(batch.monitor.tolist())) > 5
    from golfpfn.sim.readings import device_names

    used = {device_names()[int(m)] for m in batch.monitor}
    assert all(names[k] > 0 for k in used)  # held-out devices are not drawn
    for state in (1, 2, 3):
        assert (d["state"] == state).any()
    club = CHANNELS.index("club_speed")
    some = d["mask"][..., club].any(1)
    gaps = some & (~d["mask"][..., club] & batch.context_mask).any(1)
    assert gaps.any() and not some.all()
