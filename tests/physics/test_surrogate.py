"""The flight emulator against the ODE it stands in for.

Bounds: 99% of carries, totals and peak heights within 1.5 yd and laterals within 0.5 yd over the
domain, and
no error over 6 yd anywhere. Launch monitors' own carry error is a few yards, so the emulator is
well inside measurement noise. Own judgment; the held-out numbers are in scripts/fit_surrogate.py.
"""

import pytest
import torch

from golfpfn.rng import make_generator
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.sim.surrogate import FlightSurrogate, fly_fast, sample_domain
from golfpfn.units import DEG, RPM, YARD

NAMES = ("carry", "lateral", "total", "total_lateral", "apex")


@pytest.fixture(scope="module")
def surrogate():
    return FlightSurrogate.load()  # raises if fitted to other physics


@pytest.fixture(scope="module")
def params():
    return FlightParams.load()


def errors(surrogate, params, launch):
    f, p = fly(launch, params), surrogate.predict(launch)
    return {k: (p[k] - getattr(f, k)).abs() / YARD for k in NAMES}


def test_error_bound_over_the_domain(surrogate, params):
    e = errors(surrogate, params, sample_domain(4000, make_generator(99, 1)))
    for k in NAMES:
        bound = 0.5 if "lateral" in k else 1.5
        assert torch.quantile(e[k], 0.99) < bound, k
        assert e[k].max() < 6.0, k


def test_azimuth_rotates_the_flight(surrogate, params):
    launch = sample_domain(500, make_generator(99, 2))
    az = torch.full_like(launch.azimuth, 6 * DEG)
    spin = spin_vector(launch.spin_rate, launch.spin_axis, launch.launch_angle, az)
    turned = Launch(launch.ball_speed, launch.launch_angle, az, spin, az, az)
    e = errors(surrogate, params, turned)
    assert all(torch.quantile(e[k], 0.99) < 1.5 for k in NAMES)


def test_mirrored_spin_mirrors_the_flight(surrogate):
    launch = sample_domain(200, make_generator(99, 3))
    spin = spin_vector(launch.spin_rate, -launch.spin_axis, launch.launch_angle, launch.azimuth)
    mirror = Launch(
        launch.ball_speed, launch.launch_angle, launch.azimuth, spin, *(spin[..., 0],) * 2
    )
    a, b = surrogate.predict(launch), surrogate.predict(mirror)
    assert torch.allclose(a["carry"], b["carry"]) and torch.allclose(a["lateral"], -b["lateral"])


def test_outside_the_domain_falls_back_to_the_ode(surrogate, params):
    zero = torch.zeros(2, dtype=torch.float64)
    speed, angle = (
        torch.tensor([40.0, 70.0], dtype=torch.float64),
        torch.tensor([-3 * DEG, 12 * DEG]),
    )
    spin = spin_vector(torch.tensor([3000 * RPM, 2500 * RPM]), zero, angle, zero)
    launch = Launch(speed, angle.double(), zero, spin, zero, zero)
    out = fly_fast(launch, params, surrogate)
    ode = fly(launch, params)
    assert out["carry"][0] == ode.carry[0]  # topped: outside, so flown
    assert out["carry"][1] != ode.carry[1]  # inside: emulated
    assert (out["carry"][1] - ode.carry[1]).abs() < 3 * YARD
