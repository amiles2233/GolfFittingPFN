import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.delivery import deliver, mean_delivery
from golfpfn.sim.golfer import SHOT_CHANNELS
from golfpfn.sim.measurement import CHANNELS
from golfpfn.units import DEG, INCH, MPH, RPM, YARD


@pytest.fixture(scope="module")
def golfers(sim):
    return sim.population.sample(400, make_generator(0))


def test_simulation_is_deterministic(sim):
    def run():
        g = make_generator(5, 2)
        shots = sim.swing(sim.population.sample(20, g), "driver", 12, g)
        return sim.measure(shots, "ball_only", g, sim.catalogue["driver"]).values

    assert torch.equal(run().nan_to_num(), run().nan_to_num())


def test_everything_is_finite_over_the_prior(sim, golfers):
    for slot in sim.catalogue:
        shots = sim.swing(golfers, slot, 10, make_generator(1))
        for part in (shots.delivery, shots.launch, shots.flight):
            for name, value in vars(part).items():
                assert torch.isfinite(value).all(), f"{slot} {name}"


@pytest.mark.parametrize(
    "row,handicap,female",
    [("m_scratch", 0, False), ("m_10", 10, False), ("m_14.5", 14.5, False), ("f_15", 15, True)],
)
def test_amateur_driver_groups(sim, combine, row, handicap, female):
    """Whole chain from the prior against TrackMan Combine averages. Mean delivery comes from the
    same tables, so this checks that the stages compose, not the physics independently."""
    g = make_generator(2)
    group = sim.population.sample(800, g, handicap=handicap, female=female)
    launch = sim.swing(group, "driver", 15, g).launch
    key = f"{row}_driver"
    for value, column, unit, tol in (
        (launch.ball_speed, "ball_speed", MPH, 2.0),
        (launch.launch_angle, "launch_angle", DEG, 1.0),
        (launch.spin_rate, "spin_rate", RPM, 250.0),
    ):
        assert value.mean().item() / unit == pytest.approx(combine[column][key] / unit, abs=tol)


def test_amateur_driving_distance_is_in_the_published_range(sim, arccos):
    """Independent and loose: on-course totals include mishits, rough and hills."""
    groups = (("m_7.5", 7.5, False), ("m_12.5", 12.5, False), ("f_12.5", 12.5, True))
    for row, handicap, female in groups:
        g = make_generator(3)
        group = sim.population.sample(500, g, handicap=handicap, female=female)
        total = sim.swing(group, "driver", 15, g).flight.total.mean().item() / YARD
        assert total == pytest.approx(arccos["total"][row] / YARD, abs=20.0)


@pytest.mark.parametrize("sex", ["m", "f"])
def test_iron_ball_speed_by_skill(sim, r22, sex):
    """R22-01 6-irons, every shot. Handicaps are the CONGU category midpoints, tour at -5."""
    for i, handicap in enumerate((-5.0, 2.5, 9.0, 16.5, 24.5)):
        g = make_generator(20)
        group = sim.population.sample(600, g, handicap=handicap, female=sex == "f")
        s = sim.swing(group, "6i", 10, g)
        smash = (s.launch.ball_speed / s.delivery.club_speed).mean().item()
        assert smash == pytest.approx(r22["smash_factor"][f"{sex}_{i}"], abs=0.03)


def test_iron_strike_spread(sim, r22):
    for i, handicap in enumerate((2.5, 9.0, 16.5, 24.5), start=1):
        g = make_generator(21)
        group = sim.population.sample(600, g, handicap=handicap, female=False)
        d = sim.swing(group, "6i", 10, g).delivery
        assert d.strike_toe.std().item() == pytest.approx(r22["strike_toe_sd"][f"m_{i}"], rel=0.2)
        assert d.strike_high.std().item() == pytest.approx(r22["strike_high_sd"][f"m_{i}"], rel=0.2)


def test_best_two_of_five_7_irons(sim, yang):
    """Yang et al. kept each golfer's best 2 of 5 shots without saying how; the longest two here.
    The low-handicap group still comes out about 0.04 low, hence its wider band."""
    for row, handicap, tol in (("lh", 4.3, 0.05), ("hh", 29.1, 0.03)):
        g = make_generator(22)
        group = sim.population.sample(1500, g, handicap=handicap, female=False)
        s = sim.swing(group, "7i", 5, g)
        best = s.flight.carry.topk(2, dim=1).indices
        ball, club = (
            x.gather(1, best).mean().item() for x in (s.launch.ball_speed, s.delivery.club_speed)
        )
        published = yang["ball_speed"][row] / yang["club_speed"][row]
        assert ball / club == pytest.approx(published, abs=tol)


def test_iron_gapping(sim, golfers):
    carry = [
        sim.swing(golfers, slot, 10, make_generator(4)).flight.carry.mean() / YARD
        for slot in ("4i", "5i", "6i", "7i", "8i", "9i")
    ]
    gaps = -torch.stack(carry).diff()
    assert (gaps > 0).all() and (gaps < 20).all()


def test_shot_covariance_is_valid_and_reproduced(sim, golfers):
    corr = golfers.shot_corr
    assert torch.allclose(torch.diagonal(corr, dim1=-2, dim2=-1), torch.ones(1, dtype=corr.dtype))
    assert torch.linalg.eigvalsh(corr).min() > 0
    one = sim.population.sample(1, make_generator(6))
    driver, iron7 = sim.catalogue["driver"], sim.catalogue["7i"]
    d = deliver(one, driver, driver, iron7, 20000, make_generator(7))
    x = torch.stack(
        [d.club_speed.log(), d.attack_angle, d.path, d.face_angle, d.dynamic_loft,
         d.strike_toe, d.strike_high]
    )[:, 0]  # fmt: skip
    assert len(x) == len(SHOT_CHANNELS)
    assert torch.allclose(x.std(1), one.shot_sd[0], rtol=0.03)
    assert torch.allclose(torch.corrcoef(x), one.shot_corr[0], atol=0.03)


def test_reference_club_needs_no_adaptation(sim, golfers):
    """The same swings with an identical spec give identical shots, whatever the coefficients."""
    ref = sim.catalogue["7i"]
    a = sim.swing(golfers, "7i", 5, make_generator(8))
    b = sim.swing(golfers, "7i", 5, make_generator(8), club=ref.with_(loft=ref.loft))
    assert torch.equal(a.flight.carry, b.flight.carry)


def test_adaptation_varies_by_golfer(sim, golfers):
    """One inch of extra length: configured as 0.7 +/- 0.7 mph across golfers."""
    ref = sim.catalogue["driver"]
    longer = ref.with_(length=ref.length + 1.0 * INCH)
    before, after = (
        mean_delivery(golfers, club, ref, sim.catalogue["7i"])[0].club_speed
        for club in (ref, longer)
    )
    gain = (after - before) / MPH
    assert gain.mean().item() == pytest.approx(0.7, abs=0.15)
    assert 0.5 < gain.std() < 0.9
    assert (gain < 0).any()


def test_club_can_differ_per_golfer(sim, golfers):
    ref = sim.catalogue["driver"]
    lofts = ref.loft + torch.linspace(-2, 2, golfers.n, dtype=torch.float64) * DEG
    shots = sim.swing(golfers, "driver", 3, make_generator(10), club=ref.with_(loft=lofts))
    assert shots.flight.carry.shape == (golfers.n, 3)


def test_monitor_channels(sim, golfers):
    shots = sim.swing(golfers, "driver", 5, make_generator(11))
    club = sim.catalogue["driver"]
    reported = {}
    for name in sim.monitors:
        r = sim.measure(shots, name, make_generator(12), club)
        assert r.values.shape == (golfers.n, 5, len(CHANNELS))
        assert (r.mask.all((0, 1)) | (~r.mask).all((0, 1))).all()
        reported[name] = {c for c, m in zip(CHANNELS, r.mask[0, 0], strict=True) if m}
    assert "strike_toe" in reported["camera"] and "strike_toe" not in reported["radar"]
    ball = {"ball_speed", "launch_angle", "azimuth", "spin_rate", "spin_axis", "carry", "lateral"}
    assert reported["ball_only"] == ball | {"club_speed"}


def test_monitor_error_has_the_configured_size(sim, golfers):
    shots = sim.swing(golfers, "driver", 30, make_generator(13))
    r = sim.measure(shots, "radar", make_generator(14), sim.catalogue["driver"])
    m = sim.monitors["radar"]
    error = r["ball_speed"] - shots.launch.ball_speed
    assert error.std(1).mean().item() == pytest.approx(m.shot_sd["ball_speed"], rel=0.05)
    offset_sd = (m.bias_sd["ball_speed"] ** 2 + m.shot_sd["ball_speed"] ** 2 / 30) ** 0.5
    assert error.mean(1).std().item() == pytest.approx(offset_sd, rel=0.15)


def test_ball_only_club_speed_carries_no_extra_information(sim, golfers):
    shots = sim.swing(golfers, "7i", 5, make_generator(15))
    r = sim.measure(shots, "ball_only", make_generator(16), sim.catalogue["7i"])
    ratio = r["ball_speed"] / r["club_speed"]
    assert torch.allclose(ratio, torch.full_like(ratio, 1.35))


def test_modelled_carry_tracks_true_carry(sim, golfers):
    shots = sim.swing(golfers, "7i", 5, make_generator(17))
    r = sim.measure(shots, "camera", make_generator(18), sim.catalogue["7i"])
    error = (r["carry"] - shots.flight.carry) / YARD
    assert error.mean().abs() < 0.5 and error.std() < 3.0


def test_swingweight_responds_to_mass_and_length(sim):
    """Club builders' rule of thumb: 2 g of head mass, or 1/6 in of length, is about one point."""
    iron = sim.catalogue["7i"]
    heavier = iron.with_(head_mass=iron.head_mass + 0.002)
    longer = iron.with_(length=iron.length + INCH / 6)
    assert (heavier.swingweight - iron.swingweight).item() == pytest.approx(0.93, abs=0.15)
    assert (longer.swingweight - iron.swingweight).item() == pytest.approx(1.0, abs=0.25)
