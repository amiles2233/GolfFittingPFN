"""Device readings: errors of the configured size, estimates that carry no news, and gaps."""

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.sim.pipeline import Simulator
from golfpfn.sim.readings import ESTIMABLE, ESTIMATED, MEASURED, UNKNOWN, at, device_names

M = 3000


@pytest.fixture(scope="module")
def fast():
    return Simulator.load(fast=True)


@pytest.fixture(scope="module", params=["driver", "7i"])
def shots(fast, request):
    slot = request.param
    s = fast.swing(fast.population.sample(M, make_generator(1)), slot, 8, make_generator(2))
    loft = fast.catalogue[slot].loft.expand(M, 8)
    return s, loft, "driver" if slot == "driver" else "iron"


def devices(sim, name, seed=3):
    return sim.readings.draw(M, make_generator(seed), {name: 1.0})


def test_every_profile_can_be_drawn_and_read(fast, shots):
    s, loft, kind = shots
    for name, codes in fast.readings.codes.items():
        d = devices(fast, name)
        r = fast.read(s, d, loft, kind, make_generator(4))
        assert r.values.shape == (M, 8, len(CHANNELS))
        assert torch.equal(r.mask, r.values.isfinite())
        assert not (r.state > 0)[(d.label == 0)[:, None].expand_as(r.state)].any()
        if name != "random":
            assert not d.label[:, torch.tensor(codes) == 0].any()
        assert device_names()[int(d.name[0])] == name


def test_only_what_can_be_estimated_is(fast):
    d = fast.readings.draw(20_000, make_generator(5))
    cannot = torch.tensor([c not in ESTIMABLE for c in CHANNELS])
    assert not (d.label[:, cannot] == ESTIMATED).any() and not d.estimated[:, cannot].any()
    assert d.estimated[d.label == ESTIMATED].all() and not d.estimated[d.label == MEASURED].any()
    unknown = d.label[:, at("carry")] == UNKNOWN
    share = d.estimated[:, at("carry")][unknown].double().mean().item()
    assert 0.75 < share < 0.95  # mostly computed, with devices known to compute it unlabelled


def test_held_out_devices_are_never_drawn(fast):
    p = fast.readings
    held = [k for k, w in p.weight.items() if w == 0]
    assert held
    d = p.draw(50_000, make_generator(6))
    drawn = {device_names()[i] for i in d.name.unique().tolist()}
    assert drawn == {k for k, w in p.weight.items() if w > 0}
    seen = d.label > 0
    assert seen[:, at("ball_speed")].all()  # every other reading is sometimes absent
    assert (~seen[:, 1:]).any(0).all()
    assert not p.held_out(d.label).any()  # nor their set of readings, after readings are dropped


def test_measured_readings_have_the_drawn_error(fast, shots):
    s, loft, kind = shots
    d = devices(fast, "gcquad_four_markers")
    r = fast.read(s, d, loft, kind, make_generator(7))
    i = CHANNELS.index("ball_speed")
    error = r["ball_speed"] - s.launch.ball_speed
    z = (error - d.offset[:, [i]]) / d.shot_sd[:, [i]]
    assert float(z.std()) == pytest.approx(1.0, abs=0.03)
    low, high = fast.readings.error["shot"][i]
    assert d.shot_sd[:, i].min() >= low and d.shot_sd[:, i].max() <= high


def test_estimates_depend_only_on_the_devices_own_readings(fast, shots):
    """Same ball readings, different swing: the estimates do not move."""
    import dataclasses

    s, loft, kind = shots
    d = devices(fast, "ball_only_camera")
    a = fast.read(s, d, loft, kind, make_generator(8))
    swing = dataclasses.replace(s.delivery, club_speed=s.delivery.club_speed + 5.0)
    b = fast.read(dataclasses.replace(s, delivery=swing), d, loft, kind, make_generator(8))
    est = d.label[:, at("club_speed")][:, 0] == ESTIMATED
    assert est.any()
    assert torch.equal(a["club_speed"][est].nan_to_num(-1), b["club_speed"][est].nan_to_num(-1))


def test_computed_carry_is_off_by_a_session_factor(fast, shots):
    s, loft, kind = shots
    d = devices(fast, "trackman_indoor")
    r = fast.read(s, d, loft, kind, make_generator(9))
    # Topped shots go nowhere; a session where any did is left out.
    keep = (d.label[:, at("carry")][:, 0] > 0) & (s.flight.carry > 30).all(1)
    ratio = (r["carry"] / s.flight.carry)[keep]
    session = ratio.median(1).values.log()
    sd = fast.readings.behavior["carry_factor"].si
    assert float(session.quantile(0.84) - session.quantile(0.16)) / 2 == pytest.approx(sd, rel=0.5)


def test_club_readings_fail_together_shot_by_shot(fast, shots):
    s, loft, kind = shots
    d = devices(fast, "gcquad_one_marker")
    r = fast.read(s, d, loft, kind, make_generator(10))
    has = (d.label[:, at("club_speed", "path")] > 0).all(1)
    speed, path = (r.mask[has][..., CHANNELS.index(c)] for c in ("club_speed", "path"))
    assert torch.equal(speed, path)
    assert 0.02 < float((~speed).double().mean()) < 0.25
    ball = r.mask[..., CHANNELS.index("ball_speed")]
    assert ball.all()


def test_a_measured_state_on_classes(fast, shots):
    s, _, kind = shots
    club = fast.catalogue["driver" if kind == "driver" else "7i"]
    r = fast.measure(s, "ball_only", make_generator(11), club)
    state = {c: STATES[int(v)] for c, v in zip(CHANNELS, r.state[0, 0], strict=True)}
    assert state["ball_speed"] == "measured" and state["carry"] == "estimated"
    assert state["club_speed"] == "estimated" and state["apex"] == "missing"
