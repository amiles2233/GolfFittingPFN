"""The skill model: handicap as a result of skills, and trade-offs at a given handicap."""

import pytest
import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.rng import make_generator
from golfpfn.sim.golfer import SHOT_CHANNELS
from golfpfn.sim.skill import TRAITS

N = 100_000


@pytest.fixture(scope="module")
def skills(sim):
    return sim.population.skills


def population_draw(skills, female: bool):
    g = make_generator(0)
    level = torch.randn(N, generator=g, dtype=torch.float64)
    sex = torch.full((N,), female)
    traits = skills.draw_traits(skills.handicap(level, sex), sex, g)
    return level, torch.stack([traits[t] for t in TRAITS], dim=-1)


@pytest.mark.parametrize("female", [False, True])
def test_level_and_handicap_are_inverses(skills, female):
    level = torch.linspace(-3, 3, 7, dtype=torch.float64)
    sex = torch.full((7,), female)
    handicap = skills.handicap(level, sex)
    assert (handicap.diff() > 0).all()
    assert torch.allclose(skills.level(handicap, sex), level)


@pytest.mark.parametrize("sex", ["male", "female"])
def test_handicap_is_the_weighted_sum_of_skills(skills, sex):
    """Regressing level on the drawn traits recovers the solved weights and the unexplained rest."""
    level, traits = population_draw(skills, sex == "female")
    x = (traits - traits.mean(0)) / traits.std(0)
    w = torch.linalg.lstsq(x, level[:, None]).solution[:, 0]
    expected = skills.weights(sex)
    assert w.tolist() == pytest.approx([expected[t] for t in TRAITS], abs=0.02)
    rest = (level - x @ w).std().item()
    assert rest == pytest.approx(expected["rest"], abs=0.02)


@pytest.mark.parametrize("sex", ["male", "female"])
def test_every_skill_lowers_handicap(skills, sex):
    w = skills.weights(sex)
    assert w["speed"] < 0 < min(w["contact"], w["control"])
    assert 0.0 < w["rest"] < 1.0


def test_poor_contact_and_poor_control_go_together_but_not_always(skills):
    _, traits = population_draw(skills, False)
    r = torch.corrcoef(traits.T)[1, 2].item()
    assert 0.4 < r < 0.9


def test_fast_golfers_are_wilder_at_the_same_handicap(sim):
    golfers = sim.population.sample(20_000, make_generator(1), handicap=20, female=False)
    face = golfers.shot_sd[:, SHOT_CHANNELS.index("face")]
    toe = golfers.shot_sd[:, SHOT_CHANNELS.index("strike_toe")]
    slow, _, fast = golfers.speed[:, 0].argsort().chunk(3)
    assert face[fast].mean() > 1.05 * face[slow].mean()
    # A sprayer need not mis-hit: many golfers are above average on one and below on the other.
    split = (face > face.median()) != (toe > toe.median())
    assert split.double().mean() > 0.3


def test_worse_golfers_differ_more_from_each_other(sim):
    good, weak = (
        sim.population.sample(20_000, make_generator(2), handicap=h, female=False)
        for h in (2.0, 28.0)
    )
    for name in ("attack", "path", "face", "loft", "strike_toe"):
        assert (getattr(weak, name).std(0) > getattr(good, name).std(0)).all(), name


@pytest.mark.parametrize("sex", ["male", "female"])
def test_club_speed_covers_the_sources(skills, sex):
    """A-108: the average of three sources, spread widened by how far apart they are."""
    sources = ("r22", "trackman", "shanghai")
    lines = [skills.of_source(s).tables for s in sources]
    for name, tol in (("driver_speed", 2e-3), ("speed_log_per_handicap", 0.02)):
        logs = [t[name][sex] for t in lines]
        logs = torch.tensor(logs).abs().log() if name == "driver_speed" else torch.tensor(logs)
        average = logs.mean().exp() if name == "driver_speed" else logs.mean()
        assert skills.tables[name][sex] == pytest.approx(average.item(), rel=tol)
    sd = skills.same_handicap_covariance(sex)[0, 0].sqrt().item()
    within = skills.tables["trait_sd"]["speed"]
    assert sd == pytest.approx((within**2 + skills.tables["speed_source_sd"][sex] ** 2) ** 0.5)
    assert skills.of_source("r22").same_handicap_covariance(sex)[0, 0].sqrt() == pytest.approx(
        within
    )


def test_sources_disagree_more_about_women(sim):
    speed = [
        sim.population.sample(20_000, make_generator(3), handicap=10, female=f).speed[:, 0].log()
        for f in (True, False)
    ]
    assert speed[0].std() > 1.1 * speed[1].std()


@pytest.mark.parametrize("sex", ["male", "female"])
def test_driver_attack_covers_the_sources(sim, sex):
    """A-109: amateurs' mean is the average of three sources, spread widened by how far apart they
    are; tour level keeps its measured mean."""
    tables, female = sim.population.skills.tables, sex == "female"
    shifts = [tables[f"{s}_attack_shift"][sex] for s in ("r22", "trackman", "shanghai")]
    assert tables["attack_shift"][sex] == pytest.approx(sum(shifts) / 3, abs=2e-4)

    def attack(population, handicap):
        g = make_generator(4)
        golfers = population.sample(20_000, g, handicap=handicap, female=female)
        return golfers.attack[:, 0]

    trackman = sim.population.of_source("trackman")
    shift = attack(sim.population, 10.0).mean() - attack(trackman, 10.0).mean()
    assert shift.item() == pytest.approx(tables["attack_shift"][sex], abs=1e-3)
    assert attack(sim.population, 10.0).std() > attack(trackman, 10.0).std()
    tour = sim.population.anchors["driver_attack"]["f_tour" if female else "m_tour"]
    assert attack(sim.population, -5.0).mean().item() == pytest.approx(tour, abs=1e-3)


@pytest.mark.parametrize("sex", ["m", "f"])
def test_driver_launch_and_spin_vary_as_published(sim, sex):
    """Pooled over golfers and shots, R22-01 Table 6, typical ratio over handicap categories 1-4
    within 30%. Not fitted: only the spreads of delivery are. Women's spin is a quarter short."""
    table = load_tables(CONFIG_DIR / "benchmarks" / "r22_01_driver.yaml")
    ratios = {"launch_angle": [], "spin_rate": []}
    for i, handicap in enumerate((2.5, 9.0, 16.5, 24.5), 1):
        g = make_generator(5, i)
        population = sim.population.of_source("r22")
        golfers = population.sample(1000, g, handicap=handicap, female=sex == "f")
        launch = sim.swing(golfers, "driver", 8, g).launch
        for name, values in ratios.items():
            published = table[f"{name}_sd"].si[f"{sex}_{i}"]
            values.append(getattr(launch, name).std().item() / published)
    for name, values in ratios.items():
        typical = torch.tensor(values).log().mean().exp().item()
        assert typical == pytest.approx(1.0, abs=0.30), name
