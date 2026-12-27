"""Flight: ball launch -> trajectory summary, then bounce and roll.

Three-dimensional point-mass trajectory with drag, Magnus lift and spin decay, integrated with
fixed-step RK4. Coordinates as in `impact`: x toward the target, y left, z up.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.sim.impact import Launch

RE_UNIT = 1e5
RE_PIVOT = 1.4  # Reynolds number (1e5) at which the modern-ball drag correction is zero


@dataclass(frozen=True)
class Flight:
    carry: torch.Tensor  # downrange distance at landing height, along the target line
    lateral: torch.Tensor  # at landing, positive right
    apex: torch.Tensor
    landing_angle: torch.Tensor  # below horizontal
    landing_speed: torch.Tensor
    landing_spin: torch.Tensor  # rad/s, backspin only; negative is topspin
    flight_time: torch.Tensor
    total: torch.Tensor  # downrange distance after bounce and roll
    total_lateral: torch.Tensor

    @classmethod
    def positions(cls, carry, lateral, total, total_lateral, apex) -> "Flight":
        """Where the ball lands and stops and how high it goes; other trajectory fields are NaN.
        The emulator gives these."""
        nan = torch.full_like(carry, torch.nan)
        return cls(carry, lateral, apex, nan, nan, nan, nan, total, total_lateral)


@dataclass(frozen=True)
class FlightParams:
    ball_mass: float
    ball_radius: float
    env: dict[str, float]
    aero: dict[str, float]
    ground: dict[str, float]

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "physics") -> "FlightParams":
        ball = load_fixed(directory / "ball.yaml")
        return cls(
            ball_mass=ball["mass"],
            ball_radius=ball["diameter"] / 2.0,
            env=load_fixed(directory / "environment.yaml"),
            aero=load_fixed(directory / "aero.yaml"),
            ground=load_fixed(directory / "ground.yaml"),
        )


def drag_lift(
    spin_ratio: torch.Tensor, reynolds: torch.Tensor, a: dict[str, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """CD and CL. `reynolds` is in units of 1e5. See configs/physics/aero.yaml for the form."""
    s = spin_ratio.clamp(max=a["spin_ratio_max"])
    beyond = spin_ratio - s
    cd = a["cd_0"] + a["cd_s"] * s + a["cd_ss"] * s**2 + a["cd_re"] * reynolds
    cd = cd + a["cd_ext"] * beyond + a["cd_re_ext"] * (reynolds - RE_PIVOT) + a["cd_0_ext"]
    cl = a["cl_0"] + a["cl_s"] * s + a["cl_ss"] * s**2 + a["cl_re"] / reynolds**2
    cl = cl + a["cl_ext"] * beyond + a["cl_0_ext"]
    return cd, cl.clamp(min=0.0)


def _derivative(state: torch.Tensor, axis: torch.Tensor, p: FlightParams) -> torch.Tensor:
    """state = (x, y, z, vx, vy, vz, omega); the spin axis keeps its direction."""
    v, omega = state[..., 3:6], state[..., 6]
    speed = v.norm(dim=-1)
    r = p.ball_radius
    cd, cl = drag_lift(
        omega * r / speed, 2.0 * r * speed / p.env["kinematic_viscosity"] / RE_UNIT, p.aero
    )
    k = 0.5 * p.env["air_density"] * math.pi * r**2 / p.ball_mass
    drag = -(k * cd * speed)[..., None] * v
    lift = (k * cl * speed)[..., None] * torch.linalg.cross(axis, v)
    out = torch.empty_like(state)
    out[..., 0:3] = v
    out[..., 3:6] = drag + lift
    out[..., 5] -= p.env["gravity"]
    out[..., 6] = -p.aero["spin_decay"] * omega * speed / r
    return out


def fly(launch: Launch, params: FlightParams, dt: float = 0.02, max_time: float = 15.0) -> Flight:
    shape = launch.ball_speed.shape
    speed = launch.ball_speed.reshape(-1)
    elevation, azimuth = launch.launch_angle.reshape(-1), launch.azimuth.reshape(-1)
    spin = launch.spin.reshape(-1, 3)
    omega = spin.norm(dim=-1)
    axis = spin / omega.clamp(min=1e-9)[:, None]

    state = torch.zeros(speed.shape[0], 7, dtype=torch.float64)
    state[:, 3] = speed * torch.cos(elevation) * torch.cos(azimuth)
    state[:, 4] = -speed * torch.cos(elevation) * torch.sin(azimuth)
    state[:, 5] = speed * torch.sin(elevation)
    state[:, 6] = omega

    landed = state.clone()  # a shot launched downward has carry 0 and only runs
    apex = torch.zeros_like(speed)
    time = torch.zeros_like(speed)
    airborne = state[:, 5] > 0
    for step in range(math.ceil(max_time / dt)):
        active = airborne.nonzero().squeeze(-1)
        if active.numel() == 0:
            break
        s, a = state[active], axis[active]
        k1 = _derivative(s, a, params)
        k2 = _derivative(s + 0.5 * dt * k1, a, params)
        k3 = _derivative(s + 0.5 * dt * k2, a, params)
        k4 = _derivative(s + dt * k3, a, params)
        new = s + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        apex[active] = torch.maximum(apex[active], new[:, 2])
        down = new[:, 2] <= 0.0
        if down.any():
            fraction = s[down, 2] / (s[down, 2] - new[down, 2])
            index = active[down]
            landed[index] = s[down] + fraction[:, None] * (new[down] - s[down])
            time[index] = (step + fraction) * dt
            airborne[index] = False
        state[active] = new
    if airborne.any():
        raise RuntimeError(f"{int(airborne.sum())} shots still airborne after {max_time} s")

    horizontal = landed[:, 3:5].norm(dim=-1)
    landing_speed = landed[:, 3:6].norm(dim=-1)
    # A ball that skims off the clubface can come down within the first step, still "rising".
    landing_angle = torch.atan2(-landed[:, 5], horizontal).clamp(min=0.0)
    heading = landed[:, 3:5] / horizontal.clamp(min=1e-9)[:, None]
    # Backspin about the axis across the direction of travel; negative is topspin.
    across = axis[:, 0] * heading[:, 1] - axis[:, 1] * heading[:, 0]
    landing_spin = landed[:, 6] * across
    run = bounce_and_roll(landing_speed, landing_angle, landing_spin, params)
    end = landed[:, 0:2] + run[:, None] * heading

    return Flight(
        carry=landed[:, 0].reshape(shape),
        lateral=-landed[:, 1].reshape(shape),
        apex=apex.reshape(shape),
        landing_angle=landing_angle.reshape(shape),
        landing_speed=landing_speed.reshape(shape),
        landing_spin=landing_spin.reshape(shape),
        flight_time=time.reshape(shape),
        total=end[:, 0].reshape(shape),
        total_lateral=-end[:, 1].reshape(shape),
    )


def bounce_and_roll(
    speed: torch.Tensor,
    angle: torch.Tensor,
    spin: torch.Tensor,
    params: FlightParams,
    max_bounces: int = 12,
) -> torch.Tensor:
    """Distance run after landing, along the landing direction. Negative if the ball spins back.

    Penner (2002): each bounce is an impact with turf that gives way, represented by tilting the
    surface back toward the ball. The tilt grows with speed and with the impact angle from the
    vertical, so a steep landing meets less of it. The ball leaves the bounce rolling, and once a
    bounce is too low to count it only rolls. Air drag between bounces is ignored.
    """
    g, r, ground = params.env["gravity"], params.ball_radius, params.ground
    vx, vz = speed * torch.cos(angle), -speed * torch.sin(angle)
    back = spin.clone()  # positive = backspin
    distance = torch.zeros_like(speed)
    bouncing = torch.ones_like(speed, dtype=torch.bool)
    for _ in range(max_bounces):
        v = torch.sqrt(vx**2 + vz**2)
        from_vertical = torch.atan2(vx.abs().clamp(min=1e-9), -vz)
        shallowness = (from_vertical / math.radians(44.4)) ** ground["crater_exponent"]
        tilt = ground["crater_angle"] * (v / 18.6) * shallowness
        tilt = tilt * torch.sign(vx)
        c, s = torch.cos(tilt), torch.sin(tilt)
        # Components along and perpendicular to the tilted surface (normal leans back by `tilt`).
        along, normal = vx * c + vz * s, -vx * s + vz * c
        depth = normal.abs()
        e = ground["bounce_0"] - ground["bounce_1"] * depth + ground["bounce_2"] * depth**2
        e = torch.where(depth > 20.0, torch.full_like(e, ground["bounce_floor"]), e)
        along_out = (5.0 * along - 2.0 * r * back) / 7.0
        normal_out = e * depth
        up = along_out * s + normal_out * c
        vx = torch.where(bouncing, along_out * c - normal_out * s, vx)
        back = torch.where(bouncing, -along_out / r, back)
        bouncing = bouncing & (up > 0.3)  # a hop of about 5 mm, Penner's transition to rolling
        distance = distance + torch.where(bouncing, 2.0 * vx * up / g, torch.zeros_like(vx))
        vz = torch.where(bouncing, -up, torch.zeros_like(up))
        if not bouncing.any():
            break
    # Rolling without slipping: 7/10 v^2 of kinetic energy per unit mass against the resistance.
    return distance + 0.7 * vx * vx.abs() / (ground["rolling_resistance"] * g)
