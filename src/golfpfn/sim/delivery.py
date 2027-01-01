"""Delivery: golfer + club -> club state at impact, shot by shot.

The golfer's mean delivery is defined with the reference club for the slot. A candidate club moves
it through that golfer's adaptation coefficients times (candidate spec - reference spec), plus what
no spec explains (`ClubSpec.effect_*`), then
shot-to-shot noise is added.
"""

from typing import Any

import torch

from golfpfn.backend import TORCH
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.golfer import Golfers
from golfpfn.sim.impact import Delivery


def speed_response(
    a: dict[str, Any],
    club: dict[str, Any],
    reference: dict[str, Any],
    knee: float,
    butt_offset: float,
    grip_radius: float,
    ops: Any = TORCH,
) -> Any:
    """Log of the factor on a golfer's club speed with `club` in place of `reference`.

    Speed goes as length to a power times the club's inertia about the grip end to a negative
    power, both the golfer's own. Within `knee` of the reference length the first power applies
    and beyond it, either way, a second one, which is wider. Inertia is the head and a uniform
    shaft about a point `butt_offset` from the butt, and the grip at `grip_radius` from it.
    `club` and `reference` map length, head_mass, shaft_mass and grip_mass to values.
    """

    def inertia(c: dict[str, Any]) -> Any:
        arm = c["length"] - butt_offset
        return c["head_mass"] * arm**2 + c["shaft_mass"] * arm**2 / 3.0 + c["grip_mass"] * (
            grip_radius**2
        )

    near = reference["length"] + ops.clip(club["length"] - reference["length"], -knee, knee)
    return (
        a["speed_length_power"] * ops.log(near / reference["length"])
        + a["speed_length_power_far"] * ops.log(club["length"] / near)
        - a["speed_inertia_power"] * ops.log(inertia(club) / inertia(reference))
    )


def mean_delivery(
    golfers: Golfers, club: ClubSpec, reference: ClubSpec, iron7: ClubSpec
) -> tuple[Delivery, torch.Tensor]:
    """Mean delivery of golfer i with club i, and the log multiplier on shot-to-shot spread.

    `club` and `reference` have shape (n,) or (); `iron7` is the catalogue 7-iron, the club the
    iron baseline refers to.
    """
    iron = (1.0 - club.is_driver).expand(golfers.n)
    slot = iron.long()  # 0 = driver, 1 = iron

    def base(trait: torch.Tensor) -> torch.Tensor:
        return trait.gather(-1, slot[:, None])[:, 0]

    # Between the 7-iron and the other irons, for the reference clubs.
    from_iron7 = iron * (reference.length - iron7.length)
    speed = base(golfers.speed) * torch.exp(golfers.iron_speed_log_per_length * from_iron7)
    attack = base(golfers.attack) + golfers.iron_attack_per_length * from_iron7
    loft = base(golfers.loft) + iron * golfers.iron_loft_per_static_loft * (
        reference.loft - iron7.loft
    )

    # Adaptation to this particular club.
    a = golfers.adaptation
    d_length = club.length - reference.length
    d_loft = club.loft - reference.loft
    d_lie = club.lie - reference.lie
    d_head = club.head_mass - reference.head_mass
    d_shaft = club.shaft_mass - reference.shaft_mass
    d_flex = club.shaft_flex - reference.shaft_flex
    d_face = club.face_address - reference.face_address
    d_cg_toe = club.cg_toe - reference.cg_toe

    parts = ("length", "head_mass", "shaft_mass", "grip_mass")
    response = speed_response(
        a,
        {f: getattr(club, f) for f in parts},
        {f: getattr(reference, f) for f in parts},
        golfers.speed_length_knee,
        golfers.inertia_butt_offset,
        golfers.inertia_grip_radius,
    )
    delivery = Delivery(
        club_speed=(speed * torch.exp(response) + a["speed_per_flex"] * d_flex)
        * torch.exp(club.effect_speed_log),
        attack_angle=attack
        + a["attack_per_length"] * d_length
        + a["attack_per_head_mass"] * d_head
        + a["attack_per_shaft_mass"] * d_shaft,
        path=base(golfers.path) + a["path_per_length"] * d_length,
        dynamic_loft=loft
        + a["loft_passthrough"] * d_loft
        + a["loft_per_head_mass"] * d_head
        + a["loft_per_shaft_mass"] * d_shaft
        + a["loft_per_flex"] * d_flex
        + club.effect_loft,
        face_angle=base(golfers.face)
        + a["face_per_length"] * d_length
        + a["face_per_head_mass"] * d_head
        + a["face_per_flex"] * d_flex
        + a["face_passthrough"] * d_face
        + a["face_per_cg_toe"] * d_cg_toe
        + club.effect_face,
        strike_toe=base(golfers.strike_toe)
        + a["strike_toe_per_length"] * d_length
        + club.effect_strike_toe,
        strike_high=base(golfers.strike_high)
        + a["strike_high_per_length"] * d_length
        + club.effect_strike_high,
        lie_error=golfers.lie_error + d_lie + a["lie_per_length"] * d_length,
    )
    log_spread = (
        a["dispersion_log_per_length"] * d_length
        + a["dispersion_log_per_head_mass"] * d_head
        + a["dispersion_log_per_flex"] * d_flex
    )
    return delivery, log_spread


FAT_DEPTH = 10e-3  # m, the depth at which `fat_log_loss_10mm` is quoted: a unit, not an assumption


def fat_loss(
    strike_high: torch.Tensor, fat_height: float, loss_10mm: float, power: float
) -> torch.Tensor:
    """Log speed an iron loses to the turf, growing with how deep it digs: the deeper the leading
    edge, the higher on the face it meets the ball."""
    depth = (strike_high - fat_height).clamp(min=0.0)
    return loss_10mm * (depth / FAT_DEPTH) ** power


def deliver(
    golfers: Golfers,
    club: ClubSpec,
    reference: ClubSpec,
    iron7: ClubSpec,
    n_shots: int,
    generator: torch.Generator,
    shift: torch.Tensor | None = None,
) -> Delivery:
    """n_shots swings per golfer; every field has shape (n, n_shots). `shift` (n, n_shots, 7) is
    added to each shot's delivery, by SHOT_CHANNELS: what the session does to it (sim/session.py).
    """
    mean, log_spread = mean_delivery(golfers, club, reference, iron7)
    chol = torch.linalg.cholesky(golfers.shot_corr)
    z = torch.randn(golfers.n, n_shots, chol.shape[-1], generator=generator, dtype=torch.float64)
    noise = (z @ chol.mT) * (golfers.shot_sd * torch.exp(log_spread)[:, None])[:, None, :]
    if shift is not None:
        noise = noise + shift
    speed, attack, path, face, loft, toe, high = noise.unbind(-1)
    strike = 1.0 - (1.0 - golfers.iron_strike_scale) * (1.0 - club.is_driver.expand(golfers.n))
    strike = strike[:, None]

    m = mean.map(lambda t: t.expand(golfers.n)[:, None])
    strike_high = m.strike_high + strike * high
    # An iron that arrives low meets the ball high on the face and the turf first: a fat shot.
    # Drives are teed up, so they are spared.
    on_turf = 1.0 - club.is_driver.expand(golfers.n)[:, None]
    turf_loss = (on_turf * club.sole.expand(golfers.n)[:, None]) * fat_loss(
        strike_high, golfers.fat_height, golfers.fat_log_loss_10mm, golfers.fat_power
    )
    return Delivery(
        club_speed=m.club_speed * torch.exp(speed),
        attack_angle=m.attack_angle + attack,
        path=m.path + path,
        dynamic_loft=m.dynamic_loft + loft,
        face_angle=m.face_angle + face,
        strike_toe=m.strike_toe + strike * toe,
        strike_high=strike_high,
        lie_error=m.lie_error.expand(golfers.n, n_shots),
        turf_loss=turf_loss,
        ball_softness=golfers.ball_softness[:, None].expand(golfers.n, n_shots),
    )
