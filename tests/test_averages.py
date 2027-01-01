"""Averages in place of shots: made-up swings keep what was stated, and the advice says so."""

import dataclasses

import pytest
import torch
from recommend import text

from golfpfn.averages import (
    KINDS,
    Patterns,
    Reporting,
    Settings,
    averaged,
    club_stats,
    made_up,
    rebuild,
)
from golfpfn.ingest.schema import ClubAverage, ClubRecord, Session, Shot
from golfpfn.ingest.typed import read_typed
from golfpfn.recommend import advise
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import CLUB_FEATURES, CONTEXT_FEATURES, decode_context
from golfpfn.units import DEG, MPH, RPM, YARD
from test_recommend import CALIBRATION, catalogue, model  # noqa: F401

FOR_AVERAGES = dataclasses.replace(CALIBRATION, averages=True)
REQUEST = {
    "current": "ten",
    "clubs": {
        "ten": {
            "type": "driver",
            "loft": 10.5,
            "average": {"ball_speed": 139, "launch": 14.2, "spin": 3400, "carry": 232},
            "shots": 8,
            "spread": {"carry": 13},
        },
        "nine": {"type": "driver", "like": "ten", "changes": {"loft": -1.5}},
    },
}


def column(sessions: list[Session], club: str, field: str) -> torch.Tensor:
    return torch.tensor(
        [[getattr(s, field) for s in v.shots if s.club == club] for v in sessions]
    ).double()


def test_typed_numbers_become_si_and_swings_keep_them():
    session, current, others = read_typed(REQUEST)
    assert (current, others) == ("ten", ["nine"])
    assert session.clubs["nine"].changes == pytest.approx({"loft": -1.5 * DEG})
    settings = Settings.load()
    versions = rebuild(session, Patterns.load(), settings, make_generator(0))
    assert len(versions) == settings.sets
    carry = column(versions, "ten", "carry")
    assert carry.shape[1] == 8
    assert carry.mean(1).tolist() == pytest.approx([232 * YARD] * settings.sets)
    assert carry.std(1).tolist() == pytest.approx([13 * YARD] * settings.sets)
    speed = column(versions, "ten", "ball_speed")
    assert speed.mean(1).tolist() == pytest.approx([139 * MPH] * settings.sets)
    typical = Patterns.load().sd["driver"][CHANNELS.index("ball_speed")]
    assert speed.std(1).tolist() == pytest.approx([typical] * settings.sets)
    assert versions[0].shots[0].lateral is None  # nobody gave it
    assert len({s.carry for v in versions for s in v.shots}) == carry.numel()


def test_shot_counts_are_assumed_and_capped():
    settings = Settings(assumed_shots=10, most_shots=25, sets=2)
    for given, made in ((None, 10), (7, 7), (300, 25), (1, 1)):
        clubs = {"a": ClubRecord(slot="7i")}
        average = ClubAverage(mean={"ball_speed": 50.0, "carry": 140.0}, shots=given)
        s = Session(golfer_id="g", session_id="s", clubs=clubs, shots=[], averages={"a": average})
        versions = rebuild(s, Patterns.load(), settings, make_generator(0))
        assert [len(v.shots) for v in versions] == [made, made]
    assert versions[0].shots[0].carry == pytest.approx(140.0)  # one shot is its own average


def test_made_up_readings_move_together_and_stay_physical():
    g = make_generator(1)
    m, c = 2000, len(CHANNELS)
    driver = torch.zeros(m, dtype=torch.bool)
    sd, factor = Patterns.load().of(driver)
    mean = torch.full((m, c), 100.0, dtype=torch.float64)
    values, on = made_up(mean, sd, torch.full((m,), 12), factor, 12, g)
    z = (values - mean[:, None]) / sd.clamp(min=1e-9)[:, None]
    i, j = CHANNELS.index("ball_speed"), CHANNELS.index("carry")
    wanted = Patterns.load().correlation["iron"][i][j]
    assert float((z[..., i] * z[..., j]).sum(1).mean() / 11) == pytest.approx(wanted, abs=0.03)

    slow = torch.full((m, c), 0.5, dtype=torch.float64)  # far less than any spread
    values, on = made_up(slow, sd, torch.full((m,), 12), factor, 12, g)
    assert on.all() and (values[..., [i, j]] > 0).all()
    assert torch.allclose(values.mean(1), slow)


def test_a_left_hander_is_mirrored_before_swings_are_made():
    average = ClubAverage(mean={"ball_speed": 50.0, "lateral": 5.0})
    s = Session(golfer_id="g", session_id="s", clubs={"a": ClubRecord(slot="7i")}, shots=[],
                averages={"a": average}, handedness="L")  # fmt: skip
    versions = rebuild(s, Patterns.load(), Settings.load(), make_generator(0))
    assert versions[0].handedness == "R"
    assert column(versions, "a", "lateral").mean() == pytest.approx(-5.0)


def test_what_cannot_be_read_is_refused():
    with pytest.raises(ValueError, match="ball speed"):
        ClubAverage(mean={"carry": 200.0})
    with pytest.raises(ValueError, match="unknown names"):
        clubs = {"a": {"type": "driver", "average": {"ball_speed": 139, "total": 250}}}
        read_typed({"current": "a", "clubs": clubs})
    with pytest.raises(ValueError, match="not both"):
        shots = [{"ball_speed": 140}]
        clubs = {"a": {"type": "driver", "average": {"ball_speed": 139}, "shots": shots}}
        read_typed({"current": "a", "clubs": clubs})
    with pytest.raises(ValueError, match="missing average"):
        read_typed({"current": "a", "clubs": {"a": {"type": "driver", "shots": 8}}})
    clubs = {"a": ClubRecord(slot="7i")}
    average = {"a": ClubAverage(mean={"ball_speed": 50.0})}
    with pytest.raises(ValueError, match="both shots and an average"):
        shots = [Shot(club="a", ball_speed=50.0)]
        Session(golfer_id="g", session_id="s", clubs=clubs, shots=shots, averages=average)


def test_a_session_with_averages_is_never_encoded_as_if_empty(catalogue):  # noqa: F811
    session, _, _ = read_typed(REQUEST)
    with pytest.raises(ValueError, match="rebuild"):
        session.encode(catalogue, 10)


def test_advice_from_averages(model, catalogue):  # noqa: F811
    session, current, others = read_typed(REQUEST)
    candidates = {k: session.clubs[k] for k in others}
    a = advise(session, current, candidates, model, FOR_AVERAGES, catalogue)
    assert a == advise(session, current, candidates, model, FOR_AVERAGES, catalogue)
    assert (a.shots, a.averaged, a.options[0].shots) == (8, ("ten",), 0)
    assert any("may leave out bad shots" in w for w in a.warnings)
    assert not any("count not given" in w for w in a.warnings)
    assert "Based on averages" in text(a) and "not hit" in text(a)
    with pytest.raises(ValueError, match="calibration"):
        advise(session, current, candidates, model, CALIBRATION, catalogue)


def test_the_tool_asks_whether_bad_shots_were_deleted(model, catalogue):  # noqa: F811
    shots = [{"ball_speed": 138 + i, "launch": 13, "spin": 3000, "carry": 230 + i}
             for i in range(6)]  # fmt: skip
    clubs = {"ten": {"type": "driver", "loft": 10.5, "shots": shots},
             "nine": REQUEST["clubs"]["nine"] | {"shots": shots}}  # fmt: skip

    def ask(net=model, nine=None, **top):
        mine = clubs if nine is None else clubs | {"nine": clubs["nine"] | {"dropped": nine}}
        session, current, _ = read_typed({"current": "ten", "clubs": mine} | top)
        others = {"nine": session.clubs["nine"]}
        a = advise(session, current, others, net, CALIBRATION, catalogue)
        return a, [w for w in a.warnings if "delete" in w]

    silent, asked = ask()
    assert len(asked) == 1 and "how many bad shots were deleted with ten, nine?" in asked[0]
    yes, asked = ask(dropped=True)
    assert not asked
    no, asked = ask(dropped=False)
    assert not asked
    assert len({a.options[0].expected for a in (silent, yes, no)}) == 3  # the network is told
    mixed, asked = ask(dropped=False, nine=True)  # a club may answer for itself
    assert not asked
    two, asked = ask(dropped=False, nine=2)  # or say how many
    assert not asked
    assert len({a.options[0].expected for a in (no, mixed, two)}) == 3

    # An older network cannot be told: it says so if shots were deleted, and answers the same.
    net = type(model.model)(dataclasses.replace(model.model.cfg, layout=3)).eval()
    old = dataclasses.replace(model, model=net)
    (a, said), (b, quiet) = ask(old, dropped=True), ask(old)
    assert a.options == b.options and len(said) == 1 and "cannot allow" in said[0] and not quiet


def test_an_average_passes_on_that_shots_were_left_out():
    for answer in (True, False, None, 3):
        clubs = {"ten": REQUEST["clubs"]["ten"] | {"dropped": answer}}
        session, _, _ = read_typed({"current": "ten", "clubs": clubs})
        version = rebuild(session, Patterns.load(), Settings.load(), make_generator(0))[0]
        assert version.dropped.get("ten") is answer


def test_an_average_can_be_compared_with_shots(model, catalogue):  # noqa: F811
    shots = [{"ball_speed": 138 + i, "launch": 13, "spin": 3000, "carry": 230 + i}
             for i in range(6)]  # fmt: skip
    clubs = REQUEST["clubs"] | {"nine": REQUEST["clubs"]["nine"] | {"shots": shots}}
    session, current, _ = read_typed(REQUEST | {"clubs": clubs})
    a = advise(session, current, {"nine": session.clubs["nine"]}, model, FOR_AVERAGES, catalogue)
    assert (a.shots, a.options[0].shots) == (8, 6)


def test_shots_without_ball_speed_are_left_out(model, catalogue):  # noqa: F811
    def ask(shots):
        clubs = {"a": {"type": "driver", "loft": 10, "shots": shots},
                 "b": {"type": "driver", "loft": 9}}  # fmt: skip
        session, current, _ = read_typed({"current": "a", "clubs": clubs})
        b = {"b": session.clubs["b"]}
        return advise(session, current, b, model, CALIBRATION, catalogue)

    full = [{"ball_speed": 139.0 + i, "launch": 14, "carry": 230.0 + i} for i in range(7)]
    a = ask([*full, {"carry": 226.8}])
    assert a.shots == 7 and any("1 shots without ball speed" in w for w in a.warnings)
    assert a.options == ask(full).options
    with pytest.raises(ValueError, match="with ball speed"):
        ask([{"carry": 230.0}] * 8)


def test_simulated_sessions_reported_as_averages(classes_generator):
    batch = classes_generator.shard(0)
    settings = Settings(assumed_shots=10, most_shots=25, sets=2)
    patterns = Patterns.load()

    def told(**chances):
        how = dict(p_mixed=0.0, p_spread=1.0, p_count=1.0, p_dropped=0.0, dropped=(0.5, 0.5))
        return averaged(batch, Reporting(**how | chances), patterns, settings, make_generator(3))

    before = decode_context(batch.context)

    def stats(context, mask):
        d = decode_context(context)
        return club_stats(d["values"].double(), d["mask"], mask & (d["club"] == 0))

    mean, sd, n = stats(batch.context, batch.context_mask)
    versions, _ = told()
    assert len(versions) == 2 and not torch.equal(versions[0][0], versions[1][0])
    for context, mask in versions:
        got_mean, got_sd, got_n = stats(context, mask)
        assert torch.equal(got_n, n)
        assert torch.allclose(got_mean, mean, rtol=1e-4, atol=1e-4)
        speed = CHANNELS.index("ball_speed")
        # A spread that would take a made-up shot below zero is shrunk: only for the most erratic
        # golfers (a spread above a quarter of the mean), and never widened.
        steady = sd[:, speed] < 0.25 * mean[:, speed]
        assert steady.any() and (got_sd[:, speed] <= sd[:, speed] * 1.001).all()
        assert torch.allclose(got_sd[steady, speed], sd[steady, speed], rtol=1e-3)
        # The clubs are the ones that were hit.
        k = len(CLUB_FEATURES)
        for i in range(8):
            hit = batch.context[i, batch.context_mask[i], :k].unique(dim=0)
            assert torch.equal(context[i, mask[i], :k].unique(dim=0), hit)

    carry = CHANNELS.index("carry")
    (context, mask), *_ = told(p_dropped=1.0)[0]
    kept_mean, _, kept_n = stats(context, mask)
    assert (kept_mean[:, carry] > mean[:, carry]).all() and (kept_n[:, carry] < n[:, carry]).all()

    # Mixed: the current club's own shots, untouched.
    (context, mask), *_ = told(p_mixed=1.0)[0]
    for i in range(8):
        a_now = context[i, mask[i] & (decode_context(context)["club"][i] == 0)]
        a_then = batch.context[i, batch.context_mask[i] & (before["club"][i] == 0)]
        assert torch.equal(a_now, a_then)

    # Where someone said nothing was deleted, and then shots are left out, the answer becomes yes.
    said = batch.context.clone()
    for k in ("dropped_known", "dropped_count_known"):
        said[..., CONTEXT_FEATURES.index(k)] = batch.context_mask.to(said)
    b = dataclasses.replace(batch, context=said)
    how = Reporting(0.0, 1.0, 1.0, 1.0, (0.5, 0.5))
    (context, mask), *_ = averaged(b, how, patterns, settings, make_generator(3))[0]
    d = decode_context(context)
    assert d["dropped_known"][mask].all() and d["dropped"][mask].double().mean() > 0.9
    # and the number is that of the shots left out of each club.
    assert d["dropped_count_known"][mask].all()
    for c in range(3):
        then, now = (m & (x["club"] == c) for m, x in ((batch.context_mask, before), (mask, d)))
        left_out = then.sum(1) - now.sum(1)
        assert (d["dropped_count"] == left_out[:, None])[now].all()


def test_patterns_are_valid(task_generator):
    saved, fresh = Patterns.load(), Patterns.fit(task_generator.shard(0), "x", "y", least=3)
    for p in (saved, fresh):
        for kind in KINDS:
            r = torch.tensor(p.correlation[kind], dtype=torch.float64)
            assert torch.allclose(r, r.T) and torch.allclose(
                r.diagonal(), torch.ones(len(r)).double()
            )
            assert torch.linalg.eigvalsh(r).min() > 0
            assert all(s >= 0 for s in p.sd[kind])
    assert 200 * RPM < saved.sd["iron"][CHANNELS.index("spin_rate")] < 1500 * RPM
