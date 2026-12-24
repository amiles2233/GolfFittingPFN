import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.delivery import deliver, mean_delivery
from golfpfn.sim.golfer import SHOT_CHANNELS
from golfpfn.sim.measurement import CHANNELS
from golfpfn.units import DEG, INCH, MPH, YARD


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


# R22-01 groups: CONGU handicap categories 1-4, placed at our recollection of their midpoints.
CATEGORIES = ((1, 2.5), (2, 9.0), (3, 16.5), (4, 24.5))


@pytest.mark.parametrize("sex", ["m", "f"])
def test_driver_averages_by_skill(sim, r22_driver, sex):
    """Club speed is calibrated to these rows; smash factor and carry are not. Carry is loosest for
    category 4 men, who swing faster than category 3 in the report but not on our smooth curve."""
    for i, handicap in CATEGORIES:
        g = make_generator(2)
        group = sim.population.sample(800, g, handicap=handicap, female=sex == "f")
        s, row = sim.swing(group, "driver", 10, g), f"{sex}_{i}"
        speed = s.delivery.club_speed.mean().item()
        assert speed == pytest.approx(r22_driver["club_speed"][row], rel=0.06)
        smash = (s.launch.ball_speed / s.delivery.club_speed).mean().item()
        assert smash == pytest.approx(r22_driver["smash_factor"][row], abs=0.03)
        carry = s.flight.carry.mean().item()
        assert carry == pytest.approx(r22_driver["carry"][row], abs=18 * YARD)


@pytest.mark.parametrize("slot", ["driver", "6i"])
@pytest.mark.parametrize("sex,tol", [("m", 0.25), ("f", 0.40)])
def test_lateral_spread_is_predicted(sim, r22, r22_driver, slot, sex, tol):
    """Holdout: yards offline were not fitted for anyone, and nothing about direction was fitted to
    women, hence their wider band. Pools golfers and shots, as the report does."""
    table = r22 if slot == "6i" else r22_driver
    for i, handicap in CATEGORIES:
        if (slot, sex, i) == ("6i", "m", 4):
            continue  # see test_weakest_golfers_spray_irons
        g = make_generator(23)
        group = sim.population.sample(1000, g, handicap=handicap, female=sex == "f")
        lateral = sim.swing(group, slot, 8, g).flight.lateral.std().item()
        assert lateral == pytest.approx(table["lateral_sd"][f"{sex}_{i}"], rel=tol)


def test_amateur_driving_distance_is_in_the_published_range(sim, arccos):
    """Independent and loose: on-course totals include mishits, rough and hills. Men only: for women
    near a 17 handicap Arccos has 178 yd and R22-01, which sets our club speeds, has 137."""
    for handicap in (2.5, 7.5, 12.5, 17.5, 22.5):
        row, g = f"m_{handicap}", make_generator(3)
        group = sim.population.sample(500, g, handicap=handicap, female=False)
        total = sim.swing(group, "driver", 15, g).flight.total.mean().item() / YARD
        assert total == pytest.approx(arccos["total"][row] / YARD, abs=20.0)


@pytest.mark.parametrize("sex", ["m", "f"])
def test_iron_ball_speed_by_skill(sim, r22, sex):
    """R22-01 6-irons, every shot. Handicaps are the CONGU category midpoints, tour at -5. Good
    players come out about 0.03 high."""
    for i, handicap in enumerate((-5.0, 2.5, 9.0, 16.5, 24.5)):
        g = make_generator(20)
        group = sim.population.sample(600, g, handicap=handicap, female=sex == "f")
        s = sim.swing(group, "6i", 10, g)
        smash = (s.launch.ball_speed / s.delivery.club_speed).mean().item()
        assert smash == pytest.approx(r22["smash_factor"][f"{sex}_{i}"], abs=0.04)


def test_weakest_golfers_mishit_irons(sim, r22):
    """Known to fall about a quarter short. Without mishits it fell short by half."""
    g = make_generator(24)
    group = sim.population.sample(1000, g, handicap=24.5, female=False)
    flight = sim.swing(group, "6i", 8, g).flight
    assert flight.carry.std().item() == pytest.approx(r22["carry_sd"]["m_4"], rel=0.30)


@pytest.mark.xfail(strict=True, reason="Known gap: 12 yd against 18 in R22-01")
def test_weakest_golfers_spray_irons(sim, r22):
    g = make_generator(23)
    group = sim.population.sample(1000, g, handicap=24.5, female=False)
    lateral = sim.swing(group, "6i", 8, g).flight.lateral.std().item()
    assert lateral == pytest.approx(r22["lateral_sd"]["m_4"], rel=0.25)


def test_short_irons_belong_to_weaker_golfers(sim):
    share = []
    for handicap in (2.5, 24.5):
        g = make_generator(25)
        group = sim.population.sample(1000, g, handicap=handicap, female=False)
        share.append((sim.swing(group, "6i", 10, g).flight.carry < 40 * YARD).double().mean())
    assert share[0] < 0.03
    assert 1.5 * share[0] < share[1] < 0.15


def test_fat_shots_cost_speed_with_irons_only(sim):
    g = make_generator(26)
    group = sim.population.sample(1000, g, handicap=20, female=False)
    for slot in ("6i", "driver"):
        s = sim.swing(group, slot, 20, g)
        smash = s.launch.ball_speed / s.delivery.club_speed  # monitors read speed before the turf
        fat = s.delivery.strike_high > group.fat_height + 3e-3
        ratio = (smash[fat].mean() / smash[~fat].mean()).item()
        assert ratio < 0.7 if slot == "6i" else ratio > 0.9


@pytest.mark.parametrize("slot", ["driver", "6i"])
@pytest.mark.parametrize("sex", ["m", "f"])
def test_run_out(sim, r22, r22_driver, slot, sex):
    """Mean run in yards. The turf was fitted to men; women are a holdout."""
    table = r22 if slot == "6i" else r22_driver
    for i, handicap in CATEGORIES:
        g = make_generator(27)
        group = sim.population.sample(1000, g, handicap=handicap, female=sex == "f")
        f = sim.swing(group, slot, 8, g).flight
        row = f"{sex}_{i}"
        published = (table["total"][row] - table["carry"][row]) / YARD
        assert (f.total - f.carry).mean().item() / YARD == pytest.approx(published, abs=11.0)


def test_iron_delivery_spread(sim, r22):
    for i, handicap in CATEGORIES:
        g = make_generator(21)
        group = sim.population.sample(1000, g, handicap=handicap, female=False)
        d = sim.swing(group, "6i", 10, g).delivery
        for field, column in (
            ("strike_toe", "strike_toe_sd"),
            ("strike_high", "strike_high_sd"),
            ("dynamic_loft", "dynamic_loft_sd"),
        ):
            assert getattr(d, field).std().item() == pytest.approx(r22[column][f"m_{i}"], rel=0.25)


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
    """Every iron goes further than the next for a 12-handicap man. Across all golfers the 4-iron
    may go no further than the 5-iron: slower swings launch long irons too low to use their
    loft (design.md, Known gaps). Own judgment; no verified amateur data cover several irons."""
    slots = ("4i", "5i", "6i", "7i", "8i", "9i")
    men = sim.population.sample(1500, make_generator(3), handicap=12.0, female=False)
    for group, long_iron_slack in ((men, 0.0), (golfers, 3.0)):
        carry = [
            sim.swing(group, slot, 10, make_generator(4)).flight.carry.mean() / YARD
            for slot in slots
        ]
        gaps = -torch.stack(carry).diff()
        assert gaps[0] > -long_iron_slack and (gaps[1:] > 0).all() and (gaps < 20).all()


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


def test_address_face_and_cg_reach_the_delivered_face(sim, golfers):
    """A face set 2 deg open at address reaches impact by each golfer's passthrough share; a CG
    moved toward the toe opens the face by face_per_cg_toe. No other channel moves (A-098)."""
    ref = sim.catalogue["driver"]
    a = golfers.adaptation
    base = mean_delivery(golfers, ref, ref, sim.catalogue["7i"])[0]
    for club, expected in (
        (ref.with_(face_address=ref.face_address + 2 * DEG), a["face_passthrough"] * 2 * DEG),
        (ref.with_(cg_toe=ref.cg_toe + 0.004), a["face_per_cg_toe"] * 0.004),
    ):
        moved = mean_delivery(golfers, club, ref, sim.catalogue["7i"])[0]
        torch.testing.assert_close(moved.face_angle - base.face_angle, expected)
        for name in ("club_speed", "attack_angle", "path", "dynamic_loft", "lie_error"):
            assert torch.equal(getattr(moved, name), getattr(base, name)), name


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


@pytest.mark.parametrize("sex,tol", [("m", 0.15), ("f", 0.25)])
def test_iron_ball_speed_and_launch_vary_as_published(sim, r22, sex, tol):
    """Fat shots were fitted to men's ball speed spread; women are a holdout, hence their wider
    band. Launch angle limits how many shots can be topped. 4000 golfers per group: with 1000, the
    weakest women's launch-angle ratio moved between 1.38 and 1.55 with the seed alone."""
    ratios = {"ball_speed": [], "launch_angle": []}
    for i, handicap in CATEGORIES:
        g = make_generator(28)
        group = sim.population.sample(4000, g, handicap=handicap, female=sex == "f")
        launch = sim.swing(group, "6i", 8, g).launch
        for name, r in ratios.items():
            r.append(getattr(launch, name).std().item() / r22[f"{name}_sd"][f"{sex}_{i}"])
    for name, r in ratios.items():
        assert sum(r) / 4 == pytest.approx(1.0, abs=tol), name
        assert all(0.6 < x < 1.5 for x in r), name
