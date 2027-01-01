"""Bad shots deleted from sessions (A-142): the rule, the sessions, and what is told."""

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

from golfpfn.config import Fixed
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.dropped import CARRY, LATERAL, SPEED, Dropping, renumbered, what_is_said
from golfpfn.tasks.encoding import (
    CONTEXT_FEATURES,
    DROPPED,
    SOME,
    UNSAID,
    decode_context,
    dropped_code,
)
from golfpfn.tasks.generator import Experiment, Generator, Tier
from golfpfn.tasks.schema import TaskBatch
from golfpfn.units import DEG

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
FIXTURE = Path(__file__).parents[1] / "fixtures" / "experiment_sessions.yaml"
TIERS = ("tier_f", "tier_f_dropped", "tier_f_dropped_told", "tier_f_dropped_unsaid",
         "tier_f_dropped_not", "tier_f_dropped_counted", "tier_f_uneven_counted",
         "tier_f_uneven_unsaid")  # fmt: skip


def rule(**values: float) -> Dropping:
    """The rule with these limits fixed."""
    d = Dropping.load()
    fixed = {k: d.params[k].model_copy(update={"spec": Fixed(dist="fixed", value=v)})
             for k, v in values.items()}  # fmt: skip
    return Dropping(d.params | fixed)


def bad(d: Dropping, carry, *, lateral=None, speed=None, club=None) -> list[bool]:
    k = len(carry or speed)
    values = torch.zeros(1, k, len(CHANNELS), dtype=torch.float64)
    shown = torch.zeros(1, k, len(CHANNELS), dtype=torch.bool)
    for j, x in ((CARRY, carry), (LATERAL, lateral), (SPEED, speed)):
        if x is not None:
            values[0, :, j], shown[0, :, j] = torch.tensor(x, dtype=torch.float64), True
    club = torch.tensor([club or [0] * k])
    on = torch.ones(1, k, dtype=torch.bool)
    return d.bad(values, shown, club, on, make_generator(0))[0].tolist()


def test_short_shots_go_and_the_limit_is_the_clubs_own():
    d = rule(least_carry=0.7, p_offline=0.0)
    assert bad(d, [200.0, 210.0, 90.0, 205.0]) == [False, False, True, False]
    # A short iron is not a bad driver.
    assert not any(bad(d, [200.0, 210.0, 120.0, 118.0], club=[0, 0, 1, 1]))
    # A ball that goes backward is the worst of all, and two shots are judged by the better.
    assert bad(d, [200.0, -5.0]) == [False, True]
    assert bad(d, [200.0]) == [False]


def test_never_more_than_half_and_the_worst_first():
    d = rule(least_carry=0.9, p_offline=0.0, most=0.5)
    assert bad(d, [200.0, 100.0, 60.0, 80.0, 198.0]).count(True) <= 2
    d = rule(least_carry=0.9, p_offline=0.0, most=0.25)
    assert bad(d, [200.0, 150.0, 60.0, 198.0]) == [False, False, True, False]


def test_far_offline_goes_only_where_the_fitter_minds():
    lateral = [0.0, 5.0, 150.0, -5.0]
    carry = [200.0] * 4
    assert not any(bad(rule(p_offline=0.0), carry, lateral=lateral))
    strict = rule(p_offline=1.0, offline=20.0)
    assert strict.params["offline"].si == pytest.approx(20 * DEG)
    assert bad(strict, carry, lateral=lateral) == [False, False, True, False]


def test_ball_speed_decides_where_no_carry_is_shown():
    d = rule(least_speed=0.8, p_offline=0.0)
    assert bad(d, None, speed=[60.0, 61.0, 30.0, 59.0]) == [False, False, True, False]


def test_places_close_up():
    place = torch.tensor([[4, 5, 6, 1, 2, 3], [0, 0, 0, 0, 0, 0]])
    kept = torch.tensor([[True, False, True, True, False, True], [True] * 6])
    assert renumbered(place, kept).tolist() == [[3, 0, 4, 1, 0, 2], [0] * 6]


@pytest.fixture(scope="module")
def shards() -> dict[str, TaskBatch]:
    exp = dataclasses.replace(Experiment.load(FIXTURE), tasks_per_shard=512)
    return {t: Generator.build(dataclasses.replace(exp, tier=t), Tier.load(t)).shard(0)
            for t in TIERS}  # fmt: skip


def test_deleting_shots_changes_nothing_else(shards):
    """The same golfers, clubs, shots and outcomes, bad ones included."""
    whole = shards["tier_f"]
    for t in TIERS[1:]:
        b = shards[t]
        assert torch.equal(b.targets, whole.targets) and torch.equal(b.query, whole.query)
        assert (b.context_mask.long().diff(dim=1) <= 0).all()  # a session's rows come first
        assert (b.context[~b.context_mask] == 0).all()
    told, unsaid = shards["tier_f_dropped_told"], shards["tier_f_dropped_unsaid"]
    assert torch.equal(told.context_mask, unsaid.context_mask)
    k = len(CONTEXT_FEATURES) - len(DROPPED)
    assert torch.equal(told.context[..., :k], unsaid.context[..., :k])
    assert torch.equal(shards["tier_f_dropped_not"].context[..., :k], whole.context[..., :k])


def test_what_is_left_are_shots_of_the_session(shards):
    whole, b = shards["tier_f"], shards["tier_f_dropped_unsaid"]
    before, after = decode_context(whole.context), decode_context(b.context)
    lost = whole.context_mask.sum(1) - b.context_mask.sum(1)
    assert 0.3 < (lost > 0).double().mean() < 0.8
    for i in lost.nonzero()[:40, 0]:
        was, now = whole.context_mask[i], b.context_mask[i]
        rows = {tuple(r) for r in before["values"][i, was].tolist()}
        assert all(tuple(r) in rows for r in after["values"][i, now].tolist())
        for c in before["club"][i, was].unique():
            n = int((before["club"][i, was] == c).sum())
            assert int((after["club"][i, now] == c).sum()) >= n / 2
        if after["order_known"][i, now].all():
            places = after["order"][i, now].sort().values
            assert torch.equal(places, torch.arange(1.0, len(places) + 1).to(places))


def test_what_is_said_is_true(shards):
    """Yes only where a shot was deleted, about the whole session, and only as often as set."""
    whole = shards["tier_f"].context_mask.sum(1)
    for t in TIERS[1:]:
        b, d = shards[t], decode_context(shards[t].context)
        lost = whole > b.context_mask.sum(1)
        if t == "tier_f_dropped":  # said club by club in some sessions: see the next test
            continue
        known = (d["dropped_known"] & b.context_mask).any(1)
        yes = (d["dropped"] & b.context_mask).any(1)
        assert torch.equal(yes, lost & known)
        assert (d["dropped_count_known"] <= d["dropped_known"]).all()
        assert (d["dropped"] == (d["dropped_count"] > 0))[d["dropped_count_known"]].all()
        assert torch.equal(d["dropped_known"], known[:, None] & b.context_mask)
        assert abs(float(known.double().mean()) - Tier.load(t).dropped["told"]) < 0.08
    assert not decode_context(shards["tier_f"].context)["dropped_known"].any()


def test_what_is_said_of_each_club():
    club = torch.tensor([[0, 0, 0, 1, 1, 2]] * 4)
    bad = torch.tensor([[False, True, True, False, True, False]] * 4)
    yes, no = torch.tensor([True] * 4), torch.tensor([False] * 4)
    kinds = torch.arange(4)
    said = what_is_said(bad, club, kinds > 0, kinds == 1, kinds == 2)
    assert said[0].tolist() == [UNSAID] * 6
    assert said[1].tolist() == [2, 2, 2, 1, 1, 0]
    assert said[2].tolist() == [SOME] * 5 + [0]
    assert said[3].tolist() == [SOME] * 6
    nothing = what_is_said(bad & False, club, yes, no, no)  # "no" is a number: none
    assert (nothing == 0).all()


def test_counts_are_the_shots_missing_and_some_fitters_spare_club_a(shards):
    before = decode_context(shards["tier_f"].context)
    was = shards["tier_f"].context_mask
    for t in ("tier_f_dropped_counted", "tier_f_uneven_counted"):
        b, now = shards[t], decode_context(shards[t].context)
        on = b.context_mask
        assert now["dropped_count_known"][on].all()
        for c in range(4):
            lost = (was & (before["club"] == c)).sum(1) - (on & (now["club"] == c)).sum(1)
            rows = on & (now["club"] == c)
            assert (now["dropped_count"] == lost[:, None])[rows].all()
            spared = t == "tier_f_uneven_counted" and c == 0
            assert bool((lost > 0).any()) is not spared or c == 3
    a, b = shards["tier_f_uneven_counted"], shards["tier_f_uneven_unsaid"]
    assert torch.equal(a.context_mask, b.context_mask)


def test_the_training_tier_says_it_in_every_way(shards):
    b, d = shards["tier_f_dropped"], decode_context(shards["tier_f_dropped"].context)
    on = b.context_mask
    known, counted = ((d[k] & on).any(1) for k in ("dropped_known", "dropped_count_known"))
    yes = d["dropped"] & on
    assert abs(float(known.double().mean()) - 0.6) < 0.08
    assert (yes.any(1) & counted).any() and (yes.any(1) & known & ~counted).any()
    assert (yes.any(1) & (on & ~yes).any(1)).any()  # with some clubs and not with others
    assert (dropped_code(d)[on & ~d["dropped_known"]] == UNSAID).all()


def test_one_answer_for_the_session_means_every_club():
    """If only the new clubs lost shots, nobody says a bare yes: that would be false of club A."""
    exp = dataclasses.replace(Experiment.load(FIXTURE), tasks_per_shard=512)
    shares = {"share": 1.0, "uneven": 1.0, "told": 1.0, "counted": 0.0, "each": 0.0}
    tier = dataclasses.replace(Tier.load("tier_f_dropped"), dropped=shares)
    b = Generator.build(exp, tier).shard(0)
    d = decode_context(b.context)
    assert (d["dropped"] & b.context_mask).any()
    assert not (d["dropped"] & b.context_mask & (d["club"] == 0)).any()


def test_sets_saved_before_still_load(shards, tmp_path):
    b = shards["tier_f"]
    b.save(tmp_path / "set.pt")
    raw = torch.load(tmp_path / "set.pt", weights_only=True)
    raw["context"] = raw["context"][..., : -len(DROPPED)]
    torch.save(raw, tmp_path / "old.pt")
    assert torch.equal(TaskBatch.load(tmp_path / "old.pt").context, b.context)


def test_a_tier_must_say_every_share(tmp_path):
    raw = (Path("configs/tasks/tier_f_dropped.yaml")).read_text()
    (tmp_path / "x.yaml").write_text(raw.replace(", told: 0.6", ""))
    with pytest.raises(ValueError, match="told"):
        Tier.load("x", tmp_path)


def test_the_gate_judges_the_sessions_that_lost_shots(shards):
    """A network that ignores what is said cannot pass the mark for being helped by it."""
    from v2_gate import deleted_shots

    from golfpfn.config import load_yaml
    from golfpfn.eval.report import expected_sg
    from golfpfn.models.pfn.bars import Bars
    from golfpfn.models.pfn.train import Trained
    from golfpfn.models.pfn.transformer import PFN, PFNConfig

    whole, said, unsaid = (
        shards[f"tier_f_dropped_{k}"] for k in ("not", "told", "unsaid")
    )  # fmt: skip
    others = (shards[f"tier_f_{k}"] for k in ("dropped_counted", "uneven_counted", "uneven_unsaid"))
    net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16, layout=3))
    m = Trained(net.eval(), [Bars.from_samples(whole.targets[..., t], 16) for t in range(5)])
    mean = whole.targets.mean(2)
    truth = {"true_carry": mean[..., 0], "true_sg": mean[..., 4]}
    sets = tuple(dataclasses.replace(b, **truth) for b in (whole, said, unsaid, *others))
    marks = load_yaml("configs/experiments/v5_marks.yaml")["network"]["deleted_shots"]
    rows = deleted_shots(m, m, "old", sets, whole.slot == 0,
                         lambda m, b: expected_sg(m, m.logits(b)), marks)  # fmt: skip
    verdict = {name.split(",")[0] + str(i): ok for i, (name, *_, ok) in enumerate(rows)}
    assert len(rows) == 8 and all(ok is not None for ok in verdict.values())
    told = next(r for r in rows if "being told" in r[0])
    assert told[3] is False and told[1].startswith("+0.000")
    number = next(r for r in rows if "the number" in r[0])
    assert number[3] is False and any("new clubs only" in r[0] for r in rows)
    with pytest.raises(ValueError, match="same golfers"):
        deleted_shots(m, m, "old", (sets[0][torch.arange(512).flip(0)], *sets[1:]),
                      whole.slot == 0, lambda m, b: expected_sg(m, m.logits(b)), marks)  # fmt: skip


def test_must_pass_marks_decide_and_an_unjudged_one_counts_as_missed():
    from v2_gate import must_pass

    rows = [
        ("new prior: 80% interval, carry", "", "", True),
        ("new prior: 80% interval, sg", "", "", True),
        ("new prior: share of best gain", "", "", None),
        ("as Phase 8: 80% interval, carry", "", "", False),
        ("advice, all", "", "", True),
    ]
    groups = {"ranges": ["new prior: 80% interval"], "odds": ["advice, "]}
    deciding, text = must_pass(rows, groups)
    assert len(deciding) == 3 and "all passed" in text[0]  # a miss elsewhere does not decide
    rows[0] = (*rows[0][:3], False)
    assert "1 MISSED" in must_pass(rows, groups)[1][0]
    absent = {"odds": ["advice, ", "new prior: share of best gain"]}  # reported, never judged
    _, text = must_pass(rows, absent)
    assert "1 MISSED" in text[0] and "NOT JUDGED: new prior: share of best gain" in text[2]
