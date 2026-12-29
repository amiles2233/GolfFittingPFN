"""Simulator v2: the response to a club change, heads by year, and what changes within a session.

Each test of a size names the published number it is held to and its band.
"""

import math
from dataclasses import replace

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.delivery import mean_delivery
from golfpfn.sim.golfer import SHOT_CHANNELS
from golfpfn.sim.heads import HeadPrior, rehead
from golfpfn.sim.impact import impact
from golfpfn.sim.session import SessionPrior
from golfpfn.tasks.clubs import Years
from golfpfn.units import GRAM, INCH, MPH, YARD
from helpers import delivery

N = 4000


@pytest.fixture(scope="module")
def golfers(sim):
    return sim.population.sample(N, make_generator(11))


@pytest.fixture(scope="module")
def heads():
    return HeadPrior.load()


def speed(sim, golfers, club, slot="driver"):
    d, _ = mean_delivery(golfers, club, sim.catalogue[slot], sim.catalogue["7i"])
    return d.club_speed


def test_a_heavier_head_slows_the_swing_as_measured(sim, golfers):
    """`mackenzie-2015-head-mass` (Table 1, p. 140): a driver head of 174, 190 and 200 g gave
    48.2, 47.4 and 47.0 m/s over 18 golfers, 2.5% from lightest to heaviest. Its club was 1.16 m
    with an 82 g shaft and a 50 g grip. Band: 1.8 to 3.2%, which is what the exponents found by
    four studies (0.21 to 0.29) span."""
    club = sim.catalogue["driver"].with_(length=1.16, shaft_mass=82 * GRAM, grip_mass=50 * GRAM)
    light, heavy = (speed(sim, golfers, club.with_(head_mass=m * GRAM)) for m in (174, 200))
    assert 0.018 <= (light / heavy).mean().item() - 1 <= 0.032


def test_inertia_at_equal_mass_slows_the_swing_as_measured(sim, golfers):
    """`turner-2020-moi-delivery` (Tables 1 and 2): 13.5% more inertia about the butt at equal
    mass and length took 7 golfers from 47.0 to 45.5 m/s, 3.2%. Our rule sees inertia only, so
    the same rise in inertia is made with head mass. Band: 2.2 to 4.2%."""
    club = sim.catalogue["driver"]
    arm = club.length - golfers.inertia_butt_offset
    inertia = club.head_mass * arm**2 + club.shaft_mass * arm**2 / 3
    inertia = inertia + club.grip_mass * golfers.inertia_grip_radius**2
    more = club.with_(head_mass=club.head_mass + 0.135 * inertia / arm**2)
    lost = 1 - (speed(sim, golfers, more) / speed(sim, golfers, club)).mean().item()
    assert 0.022 <= lost <= 0.042


def test_mass_at_the_grip_hardly_matters(sim, golfers):
    """`turner-2021-thesis` (Table 5.1): 95 g more at the butt, inertia unchanged: 47.0 against
    46.9 m/s (p = 0.76). `mackenzie-2020-grip-mass`: 100 g more in the grip cost 0.45 mph of
    about 100. Band: under 0.5% for 95 g."""
    club = sim.catalogue["driver"]
    heavy = club.with_(grip_mass=club.grip_mass + 95 * GRAM)
    lost = 1 - (speed(sim, golfers, heavy) / speed(sim, golfers, club)).mean().item()
    assert 0.0 <= lost <= 0.005


def test_a_longer_club_of_the_same_parts_is_a_little_faster(sim, golfers):
    """`kenny-2009-response` (Table 1): from 46 to 48 in seven elite golfers gained 1.1 +/- 0.5%
    of carry an inch, all seven. Length tests seen in search summaries give 0.65 to 1.1% of club
    speed an inch. Band on the mean: 0.4 to 1.2% of club speed an inch, over 1 in. And from
    48 to 50 in the same golfers' gains vanished on average and scattered five times as widely:
    past the knee the mean gain per inch is smaller and golfers differ more."""
    club = sim.catalogue["driver"]

    def gain(inches):
        return speed(sim, golfers, club.with_(length=club.length + inches * INCH)) / speed(
            sim, golfers, club
        )

    one = gain(1.0)
    assert 0.004 <= one.mean().item() - 1 <= 0.012
    near = gain(2.0) / one  # the second inch
    far = gain(4.0) / gain(3.0)  # the fourth
    assert far.mean() < near.mean() and far.std() > 1.5 * near.std()


def test_a_modern_driver_is_swung_faster_than_a_1990s_one(sim, golfers):
    """Not fitted to anything: what the rule gives for a 43.5 in driver with a 120 g steel shaft
    against the catalogue's. A research agent's arithmetic from the same studies gave +2.8 to
    +4.9% for exponents of 0.6 to 1.0 on length. Band: 1.5 to 5.5% on the mean."""
    new = sim.catalogue["driver"]
    old = new.with_(length=43.5 * INCH, shaft_mass=120 * GRAM)
    gain = (speed(sim, golfers, new) / speed(sim, golfers, old)).mean().item() - 1
    assert 0.015 <= gain <= 0.055


def test_heads_follow_their_year(sim, heads):
    """`randa-r19-driver-distance` (p. 5, Table 3) and `randa-r48-driver-heads`: restitution
    about 0.78 to 0.79 before titanium and at the 0.83 limit now; inertia 2235 in 1991 and 3258
    in 1997; `golfworks-moi`: 4300 to 4700 for 460 cc heads. Bands: +/-0.01 and +/-400 g cm^2 on
    the mean of 4000 draws."""
    ref, g = sim.catalogue["driver"], make_generator(3)

    def mean(year, field):
        head = heads.draw(ref, torch.full((N,), float(year), dtype=torch.float64), "driver", g)
        return getattr(head, field).mean().item()

    assert mean(1991, "cor") == pytest.approx(0.785, abs=0.01)
    assert mean(2023, "cor") == pytest.approx(0.83, abs=0.01)
    assert mean(1991, "moi_vertical") * 1e7 == pytest.approx(2235, abs=400)
    assert mean(1997, "moi_vertical") * 1e7 == pytest.approx(3258, abs=400)
    assert mean(2012, "moi_vertical") * 1e7 == pytest.approx(4500, abs=400)
    assert mean(1991, "length") < mean(2023, "length") - 1.0 * INCH
    # A typical current head is the catalogue's.
    assert mean(2023, "moi_vertical") == pytest.approx(ref.moi_vertical.item(), rel=0.02)
    assert mean(2023, "length") == pytest.approx(ref.length.item(), abs=0.1 * INCH)


def test_bulge_follows_inertia_so_toe_strikes_come_back(sim, heads):
    """A designer matches bulge to the head: R19's test head had 11 in of bulge at inertias of
    1680 to 2780 (p. 7). A typical head of any year, struck 12.7 mm toward the toe at 100 mph,
    finishes within 4 yd of the line; with the catalogue's 12 in on a 1991 head it hooks at least
    6 yd left. Both bands are ours: no source gives the finish."""
    ref = sim.catalogue["driver"]
    for year in (1991, 2005, 2023):
        years = torch.full((2000,), float(year), dtype=torch.float64)
        head = heads.draw(ref, years, "driver", make_generator(4))
        typical = ref.with_(**{
            f: getattr(head, f).median()
            for f in ("moi_vertical", "moi_heel_toe", "cg_depth", "face_curvature_h")
        })  # fmt: skip
        out = sim.fly(impact(delivery(strike_toe=12.7), typical, sim.impact_params))
        assert abs(out.lateral.item()) < 4 * YARD, year
    small = ref.with_(moi_vertical=2235e-7, cg_depth=0.025)
    hooked = sim.fly(impact(delivery(strike_toe=12.7), small, sim.impact_params))
    assert hooked.lateral.item() < -6 * YARD


def test_iron_lofts_follow_their_year(sim, heads):
    """`golfworks-mpf`: mean 6-iron loft 30.4 deg in 2000-05 and 27.6 in 2021-26, so 2.8 deg
    weaker; sd between models about 2. Bands: +/-0.5 deg on the mean difference, 1 to 3 on the
    sd."""
    ref, g = sim.catalogue["6i"], make_generator(5)
    old, new = (
        heads.draw(ref, torch.full((N,), y, dtype=torch.float64), "iron", g).loft
        for y in (2003.0, 2023.0)
    )
    deg = math.pi / 180
    assert ((old.mean() - new.mean()) / deg).item() == pytest.approx(2.8, abs=0.5)
    assert 1.0 <= (new.std() / deg).item() <= 3.0
    assert new.mean().item() == pytest.approx(ref.loft.item(), abs=0.2 * deg)


def test_an_iron_face_goes_with_its_year_and_with_its_loft_for_its_year(sim, heads):
    """A-131, guesses: the year's mean face at the year's mean loft (0.78 until 2003, 0.80 now),
    hotter for a head stronger than its year's."""
    ref, g = sim.catalogue["6i"], make_generator(6)
    for year, typical in ((1995.0, 0.78), (2023.0, 0.80)):
        head = heads.draw(ref, torch.full((N,), year, dtype=torch.float64), "iron", g)
        assert head.cor.mean().item() == pytest.approx(typical, abs=0.004), year
        strong = head.loft < head.loft.median()
        assert head.cor[strong].mean() > head.cor[~strong].mean() + 0.008


def test_another_head_brings_its_own_stock_specs(sim, heads):
    ref, g = sim.catalogue["driver"], make_generator(6)
    year = torch.full((8,), 2023.0, dtype=torch.float64)
    mine, theirs = heads.draw(ref, year, "driver", g), heads.draw(ref, year - 30, "driver", g)
    adjusted = replace(mine, length=mine.length + 0.5 * INCH)
    on = torch.tensor([True, False] * 4)
    out = rehead(adjusted, mine, theirs, on)
    assert torch.equal(out.cor[on], theirs.cor[on]) and torch.equal(out.cor[~on], mine.cor[~on])
    assert torch.equal(out.year[on], theirs.year[on])
    # The half inch added to the golfer's own club stays on the other head.
    assert torch.allclose(out.length[on], theirs.length[on] + 0.5 * INCH)
    assert torch.equal(out.length[~on], adjusted.length[~on])


def test_years(sim):
    years, g = Years.load(), make_generator(7)
    own, other = years.own(N, g), years.other(N, g)
    assert own.max() <= years.now and own.min() >= years.oldest
    assert 4 <= (years.now - own).mean() <= 10
    assert (other >= years.now - years.recent).double().mean() > 0.65
    apart = years.apart(own, 10.0, g)
    assert ((apart - own).abs() >= 10).all() and apart.min() >= years.oldest
    assert apart.max() <= years.now


def test_a_session_has_blocks_a_warm_up_and_an_order(sim, golfers):
    """`coughlan-2018-warmup` (Tables 2 and 3): ten drives with no warm-up were 0.5 to 1.1%
    slower than ten after one. Band on the mean deficit of cold golfers' first ten shots against
    warm golfers': 0.3 to 1.5%. `turner-2020-moi-reliability` (Table 3): a block's level is off by
    0.8 to 1.8% of club speed; band on the sd of block offsets, 0.7 to 1.8%."""
    prior, g = SessionPrior.load(), make_generator(8)
    n_shots = torch.tensor([10, 0, 6, 5]).expand(N, 4)
    s = prior.draw(golfers, n_shots, g)
    speed = SHOT_CHANNELS.index("speed")
    assert 0.007 <= s.block[..., speed].std().item() <= 0.018
    assert abs(s.block[..., speed].mean().item()) < 0.001

    # Places run from 1 to 21 without gaps, whatever the order of the blocks.
    club_of = torch.tensor([0] * 10 + [2] * 6 + [3] * 5).expand(N, -1)
    shot_of = torch.tensor([*range(10), *range(6), *range(5)]).expand(N, -1)
    place = s.place(club_of, shot_of)
    assert torch.equal(place.sort(1).values, torch.arange(1, 22).expand(N, -1))
    first = (s.start[:, 0] == 0).double().mean().item()
    assert 0.7 <= first <= 0.85  # club A first by design 70% of the time, and by chance besides

    cold = replace(s, start=torch.zeros_like(s.start), block=torch.zeros_like(s.block))
    early = cold.shift(0, 10)[..., speed].mean(1)
    is_cold = s.deficit > 0.008  # nearly all cold starters and few warm ones
    gap = early[~is_cold].mean() - early[is_cold].mean()
    assert 0.003 <= gap.item() <= 0.015
    # Only club speed warms up and drifts.
    rest = [i for i in range(len(SHOT_CHANNELS)) if i != speed]
    assert (cold.shift(0, 10)[..., rest] == 0).all()


def test_a_cold_session_starts_slow_and_what_is_predicted_does_not(sim):
    """Shots hit in a session carry its offsets; the fresh shots a prediction is scored on are
    hit at the golfer's settled level, whatever the session did."""
    golfers = sim.population.sample(500, make_generator(9))
    prior = SessionPrior.load().cold()
    n_shots = torch.tensor([12, 0, 0, 12]).expand(500, 4)
    s = prior.draw(golfers, n_shots, make_generator(10))
    assert (s.start[:, 0] == 0).all() and (s.deficit > 0).all()
    settled = sim.swing(golfers, "driver", 12, make_generator(1))
    in_session = sim.swing(golfers, "driver", 12, make_generator(1), shift=s.shift(0, 12))
    ratio = in_session.delivery.club_speed / settled.delivery.club_speed
    block = torch.exp(s.block[:, 0, :1])
    assert ((ratio / block)[:, 0] < 1).all()  # the first shot is slow, beyond the block's level
    assert (ratio / block)[:, 0].mean() < (ratio / block)[:, -1].mean()
    assert in_session.delivery.club_speed.mean().item() / MPH > 60
