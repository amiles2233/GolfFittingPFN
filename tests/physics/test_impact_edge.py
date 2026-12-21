"""Strikes past the edge of the face."""

import pytest
import torch

from golfpfn.sim.impact import Delivery, impact
from golfpfn.units import DEG, MPH


def strike(sim, high_mm, slot="7i"):
    high = torch.tensor(high_mm, dtype=torch.float64) * 1e-3
    zero = torch.zeros_like(high)
    d = Delivery(
        club_speed=zero + 80 * MPH,
        attack_angle=zero - 4 * DEG,
        path=zero,
        dynamic_loft=zero + 24 * DEG,
        face_angle=zero,
        strike_toe=zero,
        strike_high=high,
        lie_error=zero,
    )
    return impact(d, sim.catalogue[slot], sim.impact_params)


def test_topped_ball_goes_down_with_topspin(sim):
    launch = strike(sim, [0.0, -38.0])
    assert launch.launch_angle[1] < 0 < launch.launch_angle[0]
    assert launch.spin[1, 1] > 0 > launch.spin[0, 1]  # negative y is backspin


def test_launch_is_continuous_at_the_edge(sim):
    edge = sim.catalogue["7i"].edge_low.item() * 1e3
    launch = strike(sim, [edge + 0.01, edge - 0.01])
    assert launch.ball_speed[0].item() == pytest.approx(launch.ball_speed[1].item(), rel=1e-3)
    assert abs(launch.launch_angle.diff().item()) < 0.1 * DEG


def test_lower_strikes_launch_lower_below_the_edge(sim):
    launch = strike(sim, [-24.0, -28.0, -32.0, -36.0]).launch_angle
    assert (launch.diff() < 0).all()
