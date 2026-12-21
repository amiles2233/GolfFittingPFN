import torch

from golfpfn.sim.impact import Delivery, Launch
from golfpfn.units import DEG, MPH, RPM


def t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def straight_launch(ball_mph, launch_deg, spin_rpm) -> Launch:
    speed = t(*ball_mph) * MPH
    zero = torch.zeros_like(speed)
    return Launch(
        ball_speed=speed,
        launch_angle=t(*launch_deg) * DEG,
        azimuth=zero,
        spin=torch.stack([zero, -t(*spin_rpm) * RPM, zero], dim=-1),
        contact_loft=zero,
        contact_face=zero,
    )


def delivery(**overrides) -> Delivery:
    """A level, square, centred 100 mph swing with 13 degrees of loft, unless overridden.

    Speed in mph, angles in degrees, strike in mm.
    """
    values = dict(
        club_speed=100.0,
        attack_angle=0.0,
        path=0.0,
        dynamic_loft=13.0,
        face_angle=0.0,
        strike_toe=0.0,
        strike_high=0.0,
        lie_error=0.0,
    )
    assert overrides.keys() <= values.keys()
    values |= overrides
    unit = {"club_speed": MPH, "strike_toe": 1e-3, "strike_high": 1e-3}
    return Delivery(
        **{
            k: torch.atleast_1d(torch.as_tensor(v, dtype=torch.float64)) * unit.get(k, DEG)
            for k, v in values.items()
        }
    )
