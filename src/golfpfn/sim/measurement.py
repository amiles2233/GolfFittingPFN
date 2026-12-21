"""Measurement: what a launch monitor reports about a shot.

Three device classes share one interface. Each reports a subset of `CHANNELS`; the rest are NaN
with `mask` False. Error on a channel is a per-session offset plus independent per-shot noise.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, Param, load_yaml
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.flight import Flight, FlightParams, fly
from golfpfn.sim.impact import Delivery, Launch

CHANNELS = (
    "ball_speed",
    "launch_angle",
    "azimuth",
    "spin_rate",
    "spin_axis",
    "carry",
    "lateral",
    "club_speed",
    "attack_angle",
    "path",
    "face_angle",
    "dynamic_loft",
    "strike_toe",
    "strike_high",
)
MONITORS = ("camera", "radar", "ball_only")


@dataclass(frozen=True)
class Readings:
    values: torch.Tensor  # (..., len(CHANNELS)), SI units, NaN where not reported
    mask: torch.Tensor

    def __getitem__(self, channel: str) -> torch.Tensor:
        return self.values[..., CHANNELS.index(channel)]


@dataclass(frozen=True)
class Monitor:
    name: str
    shot_sd: dict[str, float]
    bias_sd: dict[str, float]
    carry_is_modelled: bool
    assumed_smash: tuple[float, float] | None  # (driver, iron) when club speed is back-calculated

    @classmethod
    def load(cls, name: str, directory: Path = CONFIG_DIR / "monitors") -> "Monitor":
        raw = load_yaml(directory / f"{name}.yaml")
        channels = {
            c: {k: Param.model_validate(v).si for k, v in spec.items()}
            for c, spec in raw["channels"].items()
        }
        unknown = channels.keys() - set(CHANNELS)
        if unknown:
            raise ValueError(f"{name}: unknown channels {sorted(unknown)}")
        if raw["carry_source"] not in ("modelled", "measured"):
            raise ValueError(f"{name}: carry_source must be modelled or measured")
        smash = None
        if "assumed_smash_driver" in raw:
            smash = tuple(
                Param.model_validate(raw[f"assumed_smash_{k}"]).si for k in ("driver", "iron")
            )
        return cls(
            name=name,
            shot_sd={c: s["shot"] for c, s in channels.items()},
            bias_sd={c: s["bias"] for c, s in channels.items()},
            carry_is_modelled=raw["carry_source"] == "modelled",
            assumed_smash=smash,
        )

    def measure(
        self,
        delivery: Delivery,
        launch: Launch,
        flight: Flight,
        club: ClubSpec,
        flight_params: FlightParams,
        generator: torch.Generator,
    ) -> Readings:
        """Readings for shots of shape (sessions, shots). Offsets are drawn once per session."""
        shape = launch.ball_speed.shape
        truth = {
            "ball_speed": launch.ball_speed,
            "launch_angle": launch.launch_angle,
            "azimuth": launch.azimuth,
            "spin_rate": launch.spin_rate,
            "spin_axis": launch.spin_axis,
            "carry": flight.carry,
            "lateral": flight.lateral,
            "club_speed": delivery.club_speed,
            "attack_angle": delivery.attack_angle,
            "path": delivery.path,
            "face_angle": launch.contact_face,
            "dynamic_loft": launch.contact_loft,
            "strike_toe": delivery.strike_toe,
            "strike_high": delivery.strike_high,
        }
        reported: dict[str, torch.Tensor] = {}
        for channel in CHANNELS:
            if channel not in self.shot_sd:
                continue
            bias = torch.randn(shape[0], 1, generator=generator, dtype=torch.float64)
            noise = torch.randn(shape, generator=generator, dtype=torch.float64)
            reported[channel] = (
                truth[channel] + self.bias_sd[channel] * bias + self.shot_sd[channel] * noise
            )
        reported["ball_speed"] = reported["ball_speed"].clamp(min=1.0)
        reported["spin_rate"] = reported["spin_rate"].clamp(min=0.0)

        if self.carry_is_modelled:
            modelled = fly(_launch_from_readings(reported, launch), flight_params)
            reported["carry"], reported["lateral"] = modelled.carry, modelled.lateral
        if self.assumed_smash is not None:
            driver, iron = self.assumed_smash
            smash = iron + (driver - iron) * club.is_driver
            smash = smash.expand(shape[0])[:, None]
            reported["club_speed"] = reported["ball_speed"] / smash

        missing = torch.full(shape, torch.nan, dtype=torch.float64)
        values = torch.stack([reported.get(c, missing) for c in CHANNELS], dim=-1)
        return Readings(values=values, mask=~torch.isnan(values))


def _launch_from_readings(r: dict[str, torch.Tensor], template: Launch) -> Launch:
    """Rebuild a launch from measured ball data, as a monitor's own flight model would."""
    back = r["spin_rate"] * torch.cos(r["spin_axis"])
    side = r["spin_rate"] * torch.sin(r["spin_axis"])
    spin = torch.stack(
        [-back * torch.sin(r["azimuth"]), -back * torch.cos(r["azimuth"]), -side], dim=-1
    )
    return replace(
        template,
        ball_speed=r["ball_speed"],
        launch_angle=r["launch_angle"],
        azimuth=r["azimuth"],
        spin=spin,
    )
