"""The flight cross-check's own plumbing: the seeded sweep, sign conventions and unit edges.

The other simulators are not needed here; their outputs are stood in for by hand-made records in
their documented formats.
"""

import math

import pytest
import torch

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.eval.crosscheck import (
    external_inputs,
    from_libgolf,
    from_opengolfcoach,
    load_config,
    published,
    sweep,
)
from golfpfn.sim.impact import spin_axis, spin_rate
from golfpfn.units import DEG, FOOT

CONFIG = CONFIG_DIR / "experiments" / "flight_crosscheck.yaml"
BENCHMARKS = CONFIG_DIR / "benchmarks"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def tour():
    return load_tables(BENCHMARKS / "trackman_tour_2023.yaml")


def test_sweep_is_200_balanced_conditions(config, tour):
    c = sweep(config, tour, config["seed"])
    assert len(c) == 200
    for club in config["clubs"]:
        for band in config["bands"]:
            n = sum(1 for k, b in zip(c.club, c.band, strict=True) if (k, b) == (club, band))
            assert n == config["per_cell"]
    assert not c.in_scope[[k == "pw" for k in c.club]].any()
    assert c.in_scope[[k != "pw" for k in c.club]].all()


def test_sweep_is_seeded(config, tour):
    a, b = sweep(config, tour, 7), sweep(config, tour, 7)
    other = sweep(config, tour, 8)
    assert torch.equal(a.ball_speed, b.ball_speed) and torch.equal(a.spin_axis, b.spin_axis)
    assert not torch.equal(a.ball_speed, other.ball_speed)


def test_sweep_spans_the_bands(config, tour):
    c = sweep(config, tour, config["seed"])
    driver = [k == "driver" for k in c.club]
    tour_speed = c.ball_speed[[d and b == "tour" for d, b in zip(driver, c.band, strict=True)]]
    slow_speed = c.ball_speed[[d and b == "slow" for d, b in zip(driver, c.band, strict=True)]]
    assert slow_speed.max() < tour_speed.min()
    assert (c.spin_axis.abs() <= 15 * DEG).all() and (c.azimuth.abs() <= 4 * DEG).all()


def test_launch_keeps_spin_rate_and_tilt(config, tour):
    c = sweep(config, tour, config["seed"])
    launch = c.launch()
    assert torch.allclose(spin_rate(launch.spin), c.spin_rate)
    assert torch.allclose(spin_axis(launch.spin, launch.launch_angle, launch.azimuth), c.spin_axis)


def test_external_inputs_signs(config, tour):
    c = sweep(config, tour, config["seed"])
    rows = external_inputs(c)
    for row, tilt in zip(rows, c.spin_axis.tolist(), strict=True):
        # libgolf: positive sidespin hooks, so a tilt to the right is negative sidespin.
        assert math.copysign(1.0, row["sidespin_rpm"]) == -math.copysign(1.0, tilt)
        assert math.hypot(row["backspin_rpm"], row["sidespin_rpm"]) == pytest.approx(
            row["spin_rpm"]
        )
        assert row["spin_axis_deg"] == pytest.approx(tilt / DEG)


def test_opengolfcoach_run_out_is_recovered():
    # Lands 100 m out, 10 m right, heading straight downrange; stops 115.0 m from the tee.
    total = math.hypot(100.0 + 14.5, 10.0)
    record = {
        "landing_position": {"x": 100.0, "y": 10.0, "z": 0.0},
        "landing_velocity": {"x": 20.0, "y": 0.0, "z": -20.0},
        "total_distance_meters": total,
        "peak_height_meters": 30.0,
    }
    out = from_opengolfcoach([record])
    assert out["carry"].item() == pytest.approx(100.0)
    assert out["lateral"].item() == pytest.approx(10.0)
    assert out["roll"].item() == pytest.approx(14.5)
    assert out["total"].item() == pytest.approx(114.5)
    assert out["descent"].item() == pytest.approx(45 * DEG)


def test_libgolf_frame_is_converted():
    row = {
        "land_x_ft": "30",
        "land_y_ft": "600",
        "apex_ft": "90",
        "land_vx_fps": "0",
        "land_vy_fps": "50",
        "land_vz_fps": "-50",
        "rest_x_ft": "30",
        "rest_y_ft": "570",
    }
    out = from_libgolf([row])
    assert out["carry"].item() == pytest.approx(600 * FOOT)
    assert out["lateral"].item() == pytest.approx(30 * FOOT)
    assert out["roll"].item() == pytest.approx(-30 * FOOT)  # spun back toward the golfer
    assert out["total"].item() == pytest.approx(570 * FOOT)


def test_published_rows_have_measurements(config):
    c, measured = published(BENCHMARKS, config["out_of_scope"])
    assert len(c) == len(set(c.name))
    assert "trackman-pga_7i" in measured["descent"]
    assert "r22-driver-m_1" in measured["roll"] and "r22-6i-f_4" in measured["roll"]
    assert not c.in_scope[c.name.index("trackman-pga_pw")]
    assert (c.spin_axis == 0).all() and (c.azimuth == 0).all()
