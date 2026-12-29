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
from typing import Any

import torch

from golfpfn.backend import TORCH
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
    # The ball: 0 a tour-type ball, 1 a low-compression one, which loses more restitution as
    # impact speed rises.
    ball_softness: torch.Tensor = field(
        default_factory=lambda: torch.zeros((), dtype=torch.float64)
    )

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
        return spin_rate(self.spin)

    @property
    def spin_axis(self) -> torch.Tensor:
        return spin_axis(self.spin, self.launch_angle, self.azimuth)


def spin_rate(spin: Any, ops: Any = TORCH) -> Any:
    return ops.norm(spin)


def spin_axis(spin: Any, launch_angle: Any, azimuth: Any, ops: Any = TORCH) -> Any:
    """Tilt of the spin axis about the direction of travel; positive curves the ball right."""
    back_axis, up_axis = spin_frame(launch_angle, azimuth, ops)
    back = ops.sum(spin * back_axis, -1)
    side = -ops.sum(spin * up_axis, -1)
    return ops.atan2(side, back)


def spin_frame(launch_angle: Any, azimuth: Any, ops: Any = TORCH) -> tuple[Any, Any]:
    """Two unit vectors perpendicular to the direction of travel: the horizontal axis that pure
    backspin turns about, and the one above it. Spin tilted toward minus the second curves right."""
    zero = ops.zeros_like(azimuth)
    # Horizontal direction of travel, crossed with vertical.
    back_axis = ops.stack([-ops.sin(azimuth), -ops.cos(azimuth), zero], -1)
    c, s = ops.cos(launch_angle), ops.sin(launch_angle)
    up_axis = ops.stack([-s * ops.cos(azimuth), s * ops.sin(azimuth), c], -1)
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
    # Restitution against impact speed for three flexible plates and a tour ball: the plate's
    # nominal value, and the printed line's intercept and slope (per m/s of normal approach speed).
    cor_plate_stiff: float
    cor_plate_middle: float
    cor_plate_flexible: float
    cor_intercept_stiff: float
    cor_intercept_middle: float
    cor_intercept_flexible: float
    cor_slope_stiff: float
    cor_slope_middle: float
    cor_slope_flexible: float
    # The same three plates with a low-compression ball.
    cor_soft_intercept_stiff: float
    cor_soft_intercept_middle: float
    cor_soft_intercept_flexible: float
    cor_soft_slope_stiff: float
    cor_soft_slope_middle: float
    cor_soft_slope_flexible: float
    # Where `cor_driver` and `cor_iron` apply: the reference head's nominal value and a speed.
    cor_reference_plate_driver: float
    cor_reference_plate_iron: float
    cor_reference_speed_driver: float
    cor_reference_speed_iron: float
    # Share of the plates' fall of restitution with speed that a whole club shows.
    cor_speed_share: float

    def plate_cor(self, nominal: Any, speed: Any, softness: Any = 0.0, ops: Any = TORCH) -> Any:
        """Restitution of a head of that nominal value at that normal approach speed: linear in
        speed, the line interpolated between the three measured plates (held at the nearest one
        outside them) and between a tour ball (softness 0) and a low-compression one (1)."""
        low, mid, high = self.cor_plate_stiff, self.cor_plate_middle, self.cor_plate_flexible
        nominal = ops.asarray(nominal)
        w1 = ops.clip((nominal - low) / (mid - low), 0.0, 1.0)
        w2 = ops.clip((nominal - mid) / (high - mid), 0.0, 1.0)

        def line(kind: str) -> Any:
            stiff, middle, flexible = (
                getattr(self, f"cor_{kind}_{plate}") for plate in ("stiff", "middle", "flexible")
            )
            return stiff + (middle - stiff) * w1 + (flexible - middle) * w2

        # The lines pivot about the driver's reference speed when `cor_speed_share` is below 1.
        about = self.cor_reference_speed_driver
        speed = about + self.cor_speed_share * (speed - about)
        tour = line("intercept") + line("slope") * speed
        soft = line("soft_intercept") + line("soft_slope") * speed
        return tour + softness * (soft - tour)

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "physics") -> "ImpactParams":
        ball = load_fixed(directory / "ball.yaml")
        return cls(
            ball_mass=ball["mass"],
            ball_radius=ball["diameter"] / 2.0,
            ball_inertia_factor=ball["inertia_factor"],
            **load_fixed(directory / "impact.yaml"),
        )


def _direction(elevation: Any, right: Any, ops: Any) -> Any:
    """Unit vector at an elevation above horizontal and an angle right of target."""
    return ops.stack(
        [
            ops.cos(elevation) * ops.cos(right),
            -ops.cos(elevation) * ops.sin(right),
            ops.sin(elevation),
        ],
        -1,
    )


def _skew(v: Any, ops: Any) -> Any:
    """Matrix form of the cross product: _skew(a) @ b = a x b."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = ops.zeros_like(x)
    rows = [[zero, -z, y], [z, zero, -x], [-y, x, zero]]
    return ops.stack([ops.stack(row, -1) for row in rows], -2)


def _rotate_x(v: Any, angle: Any, ops: Any) -> Any:
    c, s = ops.cos(angle), ops.sin(angle)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return ops.stack([x, c * y - s * z, s * y + c * z], -1)


def impact(delivery: Delivery, club: ClubSpec, params: ImpactParams, ops: Any = TORCH) -> Launch:
    """Launch from delivery. Runs on torch tensors, or on PyTensor variables with
    `ops=PytensorOps()`; every field of `delivery` and `club` broadcasts together."""
    names_d = [f.name for f in fields(delivery)]
    names_c = [f.name for f in fields(club)]
    values = ops.broadcast(
        *(ops.asarray(getattr(delivery, n)) for n in names_d),
        *(ops.asarray(getattr(club, n)) for n in names_c),
    )
    d = Delivery(**dict(zip(names_d, values[: len(names_d)], strict=True)))
    c = ClubSpec(**dict(zip(names_c, values[len(names_d) :], strict=True)))

    # Two frames (normal, toward the toe, up the face): the head's own, at the face centre, and the
    # face's at the contact point, which bulge and roll turn away from it.
    def frame(loft: Any, face: Any) -> tuple[Any, Any, Any]:
        normal = _direction(loft, face, ops)
        toe = ops.stack([-ops.sin(face), -ops.cos(face), ops.zeros_like(face)], -1)
        normal, toe = (_rotate_x(v, -d.lie_error, ops) for v in (normal, toe))
        return normal, toe, ops.cross(toe, normal)

    head_normal, head_toe, head_up = frame(d.dynamic_loft, d.face_angle)
    normal, toe, up = frame(
        d.dynamic_loft + d.strike_high * c.face_curvature_v,
        d.face_angle + d.strike_toe * c.face_curvature_h,
    )

    # A strike off the bottom or top of the face meets the edge instead. The ball then touches the
    # edge at an angle: with its centre a distance `miss` past the edge, measured along the face,
    # the line from the edge to the ball's centre leans asin(miss / radius) away from the normal.
    r = params.ball_radius
    height = ops.minimum(ops.maximum(d.strike_high, c.edge_low), c.edge_high)
    lean = ops.clip((d.strike_high - height) / r, -MAX_EDGE_MISS, MAX_EDGE_MISS)
    contact = ops.sqrt(1.0 - lean**2)[..., None] * normal + lean[..., None] * up

    # Contact point relative to the head's centre of gravity, in the head's frame. A curved face
    # falls away from the plane through its centre, and its normal off centre points back toward
    # the centre of gravity, so a strike there twists the head less than on a flat face.
    sag = 0.5 * (d.strike_toe**2 * c.face_curvature_h + height**2 * c.face_curvature_v)
    arm = (
        (c.cg_depth - sag)[..., None] * head_normal
        + (d.strike_toe - c.cg_toe)[..., None] * head_toe
        + (height - c.cg_high)[..., None] * head_up
    )
    axes = ops.stack([head_normal, head_toe, head_up], -1)
    is_driver = c.is_driver
    moi_factor = is_driver + params.iron_moi_factor * (1.0 - is_driver)
    inverse_moi = (
        ops.stack([1.0 / c.moi_normal, 1.0 / c.moi_heel_toe, 1.0 / c.moi_vertical], -1)
        / moi_factor[..., None]
    )
    head_inverse_inertia = (axes * inverse_moi[..., None, :]) @ axes.mT

    # Compliance: change in relative contact velocity per unit impulse on the ball.
    m = params.ball_mass
    ball_inertia = params.ball_inertia_factor * m * r**2
    eye = ops.eye(3)
    projector = contact[..., :, None] * contact[..., None, :]
    arm_x = _skew(arm, ops)
    compliance = (
        (1.0 / m + 1.0 / c.head_mass)[..., None, None] * eye
        + r**2 / ball_inertia * (eye - projector)
        - arm_x @ head_inverse_inertia @ arm_x
    )

    # Relative velocity of the ball's contact point with respect to the club's, before impact.
    speed = d.club_speed * ops.exp(-d.turf_loss)
    before = -speed[..., None] * _direction(d.attack_angle, d.path, ops)
    before_n = ops.sum(before * contact, -1, keepdims=True) * contact
    before_t = before - before_n
    # Restitution: the fitted value for the reference head at the reference speed, moved by what
    # flexible plates measure for this head's nominal value and this shot's normal approach speed.
    iron = 1.0 - is_driver
    reference = params.plate_cor(
        params.cor_reference_plate_iron * iron + params.cor_reference_plate_driver * is_driver,
        params.cor_reference_speed_iron * iron + params.cor_reference_speed_driver * is_driver,
        0.0,
        ops,
    )
    cor = (
        params.cor_iron
        + (params.cor_driver - params.cor_iron) * is_driver
        + params.plate_cor(c.cor, ops.norm(before_n), d.ball_softness, ops)
        - reference
    )
    # Obliquity: angle between the incoming relative velocity and the contact normal. The iron's
    # tangential restitution varies with it (A-093); the driver's is constant.
    obliquity = ops.atan2(ops.norm(before_t), ops.norm(before_n))
    iron_tangential = params.tangential_iron + params.tangential_iron_per_obliquity * (
        obliquity - params.tangential_reference_obliquity
    )
    tangential = iron_tangential + (params.tangential_driver - iron_tangential) * is_driver
    change = -(1.0 + cor)[..., None] * before_n - (1.0 + tangential)[..., None] * before_t
    impulse = ops.solve(compliance, change)

    velocity = impulse / m
    speed = ops.norm(velocity)
    return Launch(
        ball_speed=speed,
        launch_angle=ops.asin(velocity[..., 2] / speed),
        azimuth=ops.atan2(-velocity[..., 1], velocity[..., 0]),
        spin=ops.cross(-r * contact, impulse) / ball_inertia,
        contact_loft=ops.asin(normal[..., 2]),
        contact_face=ops.atan2(-normal[..., 1], normal[..., 0]),
    )
