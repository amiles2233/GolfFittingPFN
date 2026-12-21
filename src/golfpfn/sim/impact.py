"""Impact: delivered club state -> ball launch.

Rigid-body oblique impact with sticking contact. The impulse on the ball is the one vector that
makes the relative velocity of the two contact points rebound with a normal restitution `e` and a
tangential restitution `e_t` (for irons, `e_t` grows with the obliquity of the impact). That is a
3x3 linear solve per shot. The D-plane, spin loft, loss of
ball speed on off-centre strikes, and horizontal and vertical gear effect all follow from it; none
is modelled separately.

World frame, right-handed: x toward the target, y left, z up. The golfer is right-handed, stands on
the +y side and faces -y, so the toe points toward -y. Angles in the public interface follow launch
monitor convention: positive path, face and azimuth are right of target.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.sim.club import ClubSpec

# Beyond this fraction of a ball radius past the edge, the shot counts as a full top or pop-up.
MAX_EDGE_MISS = 0.95


@dataclass(frozen=True)
class Delivery:
    """Club state at impact. Loft and face angle are at the face centre, before bulge and roll."""

    club_speed: torch.Tensor
    attack_angle: torch.Tensor
    path: torch.Tensor
    dynamic_loft: torch.Tensor
    face_angle: torch.Tensor
    strike_toe: torch.Tensor  # from the face centre
    strike_high: torch.Tensor
    lie_error: torch.Tensor  # positive = toe up at impact
    # Log speed the head loses in the turf just before the ball, after monitors read club speed.
    turf_loss: torch.Tensor = field(default_factory=lambda: torch.zeros((), dtype=torch.float64))

    def map(self, fn) -> "Delivery":
        return Delivery(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})


@dataclass(frozen=True)
class Launch:
    ball_speed: torch.Tensor
    launch_angle: torch.Tensor
    azimuth: torch.Tensor
    spin: torch.Tensor  # angular velocity vector, world frame, last dim 3
    contact_loft: torch.Tensor  # face normal at the contact point, as a launch monitor reports it
    contact_face: torch.Tensor

    @property
    def spin_rate(self) -> torch.Tensor:
        return self.spin.norm(dim=-1)

    @property
    def spin_axis(self) -> torch.Tensor:
        """Tilt of the spin axis about the direction of travel; positive curves the ball right."""
        back_axis, up_axis = spin_frame(self.launch_angle, self.azimuth)
        back = (self.spin * back_axis).sum(-1)
        side = -(self.spin * up_axis).sum(-1)
        return torch.atan2(side, back)


def spin_frame(launch_angle: torch.Tensor, azimuth: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Two unit vectors perpendicular to the direction of travel: the horizontal axis that pure
    backspin turns about, and the one above it. Spin tilted toward minus the second curves right."""
    zero = torch.zeros_like(azimuth)
    # Horizontal direction of travel, crossed with vertical.
    back_axis = torch.stack([-torch.sin(azimuth), -torch.cos(azimuth), zero], dim=-1)
    c, s = torch.cos(launch_angle), torch.sin(launch_angle)
    up_axis = torch.stack([-s * torch.cos(azimuth), s * torch.sin(azimuth), c], dim=-1)
    return back_axis, up_axis


def spin_vector(
    rate: torch.Tensor, tilt: torch.Tensor, launch_angle: torch.Tensor, azimuth: torch.Tensor
) -> torch.Tensor:
    """Spin with no component along the direction of travel, from rate and tilt."""
    back_axis, up_axis = spin_frame(launch_angle, azimuth)
    return rate[..., None] * (
        torch.cos(tilt)[..., None] * back_axis - torch.sin(tilt)[..., None] * up_axis
    )


@dataclass(frozen=True)
class ImpactParams:
    ball_mass: float
    ball_radius: float
    ball_inertia_factor: float
    cor_driver: float
    cor_iron: float
    tangential_driver: float
    tangential_iron: float  # at the reference obliquity
    tangential_iron_per_obliquity: float  # per rad of obliquity away from the reference
    tangential_reference_obliquity: float
    iron_moi_factor: float

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "physics") -> "ImpactParams":
        ball = load_fixed(directory / "ball.yaml")
        return cls(
            ball_mass=ball["mass"],
            ball_radius=ball["diameter"] / 2.0,
            ball_inertia_factor=ball["inertia_factor"],
            **load_fixed(directory / "impact.yaml"),
        )


def _direction(elevation: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Unit vector at an elevation above horizontal and an angle right of target."""
    return torch.stack(
        [
            torch.cos(elevation) * torch.cos(right),
            -torch.cos(elevation) * torch.sin(right),
            torch.sin(elevation),
        ],
        dim=-1,
    )


def _skew(v: torch.Tensor) -> torch.Tensor:
    """Matrix form of the cross product: _skew(a) @ b = a x b."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    rows = [zero, -z, y, z, zero, -x, -y, x, zero]
    return torch.stack(rows, dim=-1).reshape(*v.shape[:-1], 3, 3)


def _rotate_x(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    x, y, z = v.unbind(-1)
    return torch.stack([x, c * y - s * z, s * y + c * z], dim=-1)


def impact(delivery: Delivery, club: ClubSpec, params: ImpactParams) -> Launch:
    d = delivery.map(lambda t: torch.as_tensor(t, dtype=torch.float64))
    shape = torch.broadcast_shapes(
        *(getattr(d, f.name).shape for f in fields(d)),
        *(getattr(club, f.name).shape for f in fields(club)),
    )
    d = d.map(lambda t: t.expand(shape))

    # Face frame at the contact point: normal, toward the toe, up the face.
    loft = d.dynamic_loft + d.strike_high * club.face_curvature_v
    face = d.face_angle + d.strike_toe * club.face_curvature_h
    normal = _direction(loft, face)
    toe = torch.stack([-torch.sin(face), -torch.cos(face), torch.zeros_like(face)], dim=-1)
    normal, toe = (_rotate_x(v, -d.lie_error) for v in (normal, toe))
    up = torch.linalg.cross(toe, normal)

    # A strike off the bottom or top of the face meets the edge instead. The ball then touches the
    # edge at an angle: with its centre a distance `miss` past the edge, measured along the face,
    # the line from the edge to the ball's centre leans asin(miss / radius) away from the normal.
    r = params.ball_radius
    height = torch.minimum(torch.maximum(d.strike_high, club.edge_low), club.edge_high)
    lean = ((d.strike_high - height) / r).clamp(-MAX_EDGE_MISS, MAX_EDGE_MISS)
    contact = torch.sqrt(1.0 - lean**2)[..., None] * normal + lean[..., None] * up

    # Contact point relative to the head's centre of gravity.
    arm = (
        (club.cg_depth.expand(shape))[..., None] * normal
        + (d.strike_toe - club.cg_toe)[..., None] * toe
        + (height - club.cg_high)[..., None] * up
    )
    axes = torch.stack([normal, toe, up], dim=-1)
    is_driver = club.is_driver.expand(shape)
    moi_factor = is_driver + params.iron_moi_factor * (1.0 - is_driver)
    inverse_moi = (
        torch.stack(
            [
                (1.0 / club.moi_normal).expand(shape),
                (1.0 / club.moi_heel_toe).expand(shape),
                (1.0 / club.moi_vertical).expand(shape),
            ],
            dim=-1,
        )
        / moi_factor[..., None]
    )
    head_inverse_inertia = (axes * inverse_moi[..., None, :]) @ axes.mT

    # Compliance: change in relative contact velocity per unit impulse on the ball.
    m = params.ball_mass
    ball_inertia = params.ball_inertia_factor * m * r**2
    eye = torch.eye(3, dtype=torch.float64)
    projector = contact[..., :, None] * contact[..., None, :]
    arm_x = _skew(arm)
    compliance = (
        (1.0 / m + 1.0 / club.head_mass).expand(shape)[..., None, None] * eye
        + r**2 / ball_inertia * (eye - projector)
        - arm_x @ head_inverse_inertia @ arm_x
    )

    # Relative velocity of the ball's contact point with respect to the club's, before impact.
    speed = d.club_speed * torch.exp(-d.turf_loss)
    before = -speed[..., None] * _direction(d.attack_angle, d.path)
    before_n = (before * contact).sum(-1, keepdim=True) * contact
    before_t = before - before_n
    cor = params.cor_iron + (params.cor_driver - params.cor_iron) * is_driver
    # Obliquity: angle between the incoming relative velocity and the contact normal. The iron's
    # tangential restitution varies with it (A-093); the driver's is constant.
    obliquity = torch.atan2(before_t.norm(dim=-1), before_n.norm(dim=-1))
    iron_tangential = params.tangential_iron + params.tangential_iron_per_obliquity * (
        obliquity - params.tangential_reference_obliquity
    )
    tangential = iron_tangential + (params.tangential_driver - iron_tangential) * is_driver
    change = -(1.0 + cor)[..., None] * before_n - (1.0 + tangential)[..., None] * before_t
    impulse = torch.linalg.solve(compliance, change[..., None])[..., 0]

    velocity = impulse / m
    speed = velocity.norm(dim=-1)
    return Launch(
        ball_speed=speed,
        launch_angle=torch.asin(velocity[..., 2] / speed),
        azimuth=torch.atan2(-velocity[..., 1], velocity[..., 0]),
        spin=torch.linalg.cross(-r * contact, impulse) / ball_inertia,
        contact_loft=torch.asin(normal[..., 2]),
        contact_face=torch.atan2(-normal[..., 1], normal[..., 0]),
    )
