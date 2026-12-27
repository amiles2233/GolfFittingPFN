import math
from dataclasses import replace

import pytest
import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.sim.flight import bounce_and_roll, drag_lift, fly
from golfpfn.units import DEG, RPM, YARD
from helpers import straight_launch, t


def tour_rows(tour, prefix):
    names = [n for n in tour["carry"] if n.startswith(prefix)]
    launch = straight_launch([0.0] * len(names), [0.0] * len(names), [0.0] * len(names))
    col = {c: t(*(tour[c][n] for n in names)) for c in tour}
    zero = torch.zeros(len(names), dtype=torch.float64)
    launch = replace(
        launch,
        ball_speed=col["ball_speed"],
        launch_angle=col["launch_angle"],
        spin=torch.stack([zero, -col["spin_rate"], zero], dim=-1),
    )
    return names, launch, col


def test_vacuum_trajectory_matches_the_closed_form(sim):
    params = replace(sim.flight_params, env=sim.flight_params.env | {"air_density": 0.0})
    launch = straight_launch([100, 150], [30, 12], [3000, 3000])
    f = fly(launch, params, max_time=30.0)
    v, a, g = launch.ball_speed, launch.launch_angle, params.env["gravity"]
    assert torch.allclose(f.carry, v**2 * torch.sin(2 * a) / g, rtol=1e-4)
    assert torch.allclose(f.apex, (v * torch.sin(a)) ** 2 / (2 * g), rtol=1e-3)
    assert torch.allclose(f.landing_angle, a, atol=1e-3)


def test_step_size_is_converged(sim):
    launch = straight_launch([170, 120, 85], [10, 17, 25], [2500, 7000, 9000])
    coarse, fine = (fly(launch, sim.flight_params, dt=dt) for dt in (0.02, 0.002))
    assert torch.allclose(coarse.carry, fine.carry, atol=0.02)
    assert torch.allclose(coarse.apex, fine.apex, atol=0.02)


# Reported sampling error is not available for these averages. The bands below are ours: a carry
# error of 5 yd rms is about the size of the effects a fitting compares.
@pytest.mark.parametrize("prefix", ["pga_", "lpga_"])  # pga_ is fitted, lpga_ is the holdout
def test_tour_trajectories(sim, tour, prefix):
    names, launch, col = tour_rows(tour, prefix)
    f = fly(launch, sim.flight_params)
    carry = (f.carry - col["carry"]) / YARD
    assert carry.square().mean().sqrt() < 5.5
    assert carry.abs().max() < 12.0
    assert ((f.apex - col["apex"]) / YARD).abs().max() < 7.0
    assert ((f.landing_angle - col["landing_angle"]) / DEG).square().mean().sqrt() < 4.0


@pytest.mark.parametrize("row", ["pga_driver", "pga_7i", "lpga_driver", "lpga_7i"])
def test_driver_and_7_iron_carry(sim, tour, row):
    names, launch, col = tour_rows(tour, row.split("_")[0] + "_")
    i = names.index(row)
    f = fly(launch, sim.flight_params)
    assert f.carry[i] / YARD == pytest.approx(tour["carry"][row] / YARD, abs=6.0)


def test_drag_and_lift_reproduce_the_patent_data(sim):
    """Three of the 42 rows printed in US 6,186,002: Re (1e5), spin ratio, CD, CL.

    The modern-ball terms are switched off, since the data are for the original ball.
    """
    aero = sim.flight_params.aero | {"cd_re_ext": 0.0, "cd_0_ext": 0.0, "cl_0_ext": 0.0}
    rows = t(
        0.80654, 0.21900, 0.30604, 0.2819,
        1.22792, 0.15414, 0.25540, 0.2147,
        1.98645, 0.09373, 0.23930, 0.1498,
    ).reshape(3, 4)  # fmt: skip
    cd, cl = drag_lift(rows[:, 1], rows[:, 0], aero)
    assert torch.allclose(cd, rows[:, 2], atol=0.01)
    assert torch.allclose(cl, rows[:, 3], atol=0.01)


def test_drag_and_lift_are_plausible_against_an_independent_study(sim):
    """Crabill et al. (arXiv:1806.00378), Table 2: Re 1.5e5, spin ratio 0.15, CD 0.256, CL 0.164.

    They put Bearman and Harvey's measurements at about 0.28 and 0.18 for the same conditions.
    """
    cd, cl = drag_lift(t(0.15), t(1.5), sim.flight_params.aero)
    assert 0.22 < cd.item() < 0.30
    assert 0.14 < cl.item() < 0.24


def test_coefficients_stay_bounded_beyond_the_measured_spin_ratio(sim):
    cd, cl = drag_lift(torch.linspace(0.0, 1.0, 50), torch.full((50,), 0.8), sim.flight_params.aero)
    assert cd.max() < 0.6 and cl.max() < 0.7
    assert (cl.diff() >= -1e-9).all()


def test_sidespin_curves_the_ball_and_is_mirror_symmetric(sim):
    base = straight_launch([150, 150], [12, 12], [2800, 2800])
    spin = base.spin.clone()
    spin[:, 2] = t(-500, 500) * RPM  # negative z is a right curve
    f = fly(replace(base, spin=spin), sim.flight_params)
    assert f.lateral[0] > 5.0
    assert f.lateral[0].item() == pytest.approx(-f.lateral[1].item(), rel=1e-9)
    assert f.carry[0].item() == pytest.approx(f.carry[1].item(), rel=1e-9)


def test_topped_shot_only_rolls(sim):
    f = fly(straight_launch([80], [-5], [500]), sim.flight_params)
    assert f.carry.item() == 0.0
    assert 10.0 < f.total.item() / YARD < 80.0


def test_topspin_runs_further_than_backspin(sim):
    speed, angle = t(25, 25), t(30, 30) * DEG
    top, back = bounce_and_roll(speed, angle, t(-3000, 3000) * RPM, sim.flight_params)
    assert top > back


@pytest.mark.parametrize("launch", [0.01, 0.1, 0.5])
def test_skimmed_shots_are_finite(sim, launch):
    """These come down within the first integration step."""
    f = fly(straight_launch([80], [launch], [-500]), sim.flight_params)
    assert f.landing_angle.item() >= 0.0
    assert math.isfinite(f.total.item()) and f.total.item() > 0.0


def test_run_is_longer_for_shallow_landings_and_less_spin(sim):
    speed, deg = t(28, 28, 28), t(30, 40, 50) * DEG
    run = bounce_and_roll(speed, deg, t(2500, 2500, 2500) * RPM, sim.flight_params)
    assert (run.diff() < 0).all()
    less, more = bounce_and_roll(t(25, 25), t(48, 48) * DEG, t(3000, 9000) * RPM, sim.flight_params)
    assert less > more


def test_run_does_not_depend_on_the_rest_of_the_batch(sim):
    """A ball that has stopped bouncing must not be moved by others that have not."""
    speed, angle, spin = t(6, 27, 24), t(10, 35, 50) * DEG, t(500, 2500, 6000) * RPM
    together = bounce_and_roll(speed, angle, spin, sim.flight_params)
    alone = [bounce_and_roll(s, a, w, sim.flight_params) for s, a, w in zip(
        speed.split(1), angle.split(1), spin.split(1), strict=True)]  # fmt: skip
    assert torch.allclose(together, torch.cat(alone), rtol=1e-12)


def test_bounce_follows_penners_equations(sim):
    """Penner 2002, eqs. 3 and 5-8, worked by hand for Haake's bounce (p. 934): 18.6 m/s at 44.4 deg
    from the vertical, 484 rad/s of backspin, turf tilt 15.4 deg. One bounce travels 2 vx vz / g.

    The rebound he prints (4.34 m/s at 34.1 deg) does not follow from his equations, which give
    4.16 m/s at 41.7 deg; his restitution of 0.14 does.
    """
    ground = sim.flight_params.ground | {
        "crater_angle": 15.4 * DEG, "crater_exponent": 1.0, "rolling_resistance": 1e9}  # fmt: skip
    params = replace(sim.flight_params, ground=ground)
    run = bounce_and_roll(t(18.6), t(90 - 44.4) * DEG, t(484.0), params, max_bounces=1)
    tilt, inside = 15.4 * DEG, (44.4 - 15.4) * DEG
    depth = 18.6 * math.cos(inside)
    restitution = 0.510 - 0.0375 * depth + 0.000903 * depth**2
    assert restitution == pytest.approx(0.14, abs=0.005)
    along = (5 * 18.6 * math.sin(inside) - 2 * params.ball_radius * 484) / 7
    vx = along * math.cos(tilt) - restitution * depth * math.sin(tilt)
    vz = along * math.sin(tilt) + restitution * depth * math.cos(tilt)
    assert run.item() == pytest.approx(2 * vx * vz / params.env["gravity"], rel=1e-6)


def test_run_against_landing_angle_matches_the_usga(sim, tour):
    """Holdout: straight lines from the USGA and R&A (`usga-randa-2021-bounce`). Bands are ours.

    At 39 deg, where drives land, their courses run from 15 to 37 yd; the tour average line should
    hold within 7 yd rms over 32-45 deg. Below 24 deg we run short of their 2019 test, a known gap.
    """
    lines = {k: v.si for k, v in load_tables(CONFIG_DIR / "benchmarks" / "usga_run.yaml").items()}

    def published(name, angle):
        return (lines["intercept"][name] + lines["slope"][name] * angle) / YARD

    _, launch, _ = tour_rows(tour, "pga_")
    drive = fly(launch, sim.flight_params)
    angle = t(32, 36, 39, 42, 45) * DEG
    speed, spin = drive.landing_speed[0].expand(5), drive.landing_spin[0].expand(5)
    run = bounce_and_roll(speed, angle, spin, sim.flight_params) / YARD
    assert (run - published("tour", angle)).square().mean().sqrt() < 7.0

    angle = t(24, 28, 32, 36) * DEG
    speed, spin = t(82.5 * 0.3048).expand(4), t(1800 * RPM).expand(4)
    run = bounce_and_roll(speed, angle, spin, sim.flight_params) / YARD
    assert (run.diff() < 0).all()
    assert (run - published("usga_2019", angle)).square().mean().sqrt() < 9.0


def test_tour_drive_run_out(sim, tour):
    """299.9 yd average drive (Golf Monthly, 2023) against 282 yd average carry (TrackMan)."""
    _, launch, _ = tour_rows(tour, "pga_")
    f = fly(launch, sim.flight_params)
    assert 12.0 < (f.total - f.carry)[0].item() / YARD < 24.0
    assert math.isfinite(f.total.sum().item())
