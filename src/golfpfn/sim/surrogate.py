"""A fast emulator of `flight.fly` for launches inside a fixed domain.

With no wind, a flight is fixed by ball speed, launch angle, spin rate and spin-axis tilt; azimuth
only rotates it. The emulator is a small MLP from those four inputs to the carry and final
positions in the launch direction's own frame, and the peak height. Distance along the launch
direction and height are even in the tilt and distance across it is odd, so the network sees |tilt|
and the sign is put back after.

Outside the domain (topped shots, extreme spin) `fly_fast` falls back to the ODE.
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from golfpfn.config import CONFIG_DIR
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.units import DEG, RPM

WEIGHTS = Path(__file__).resolve().parents[3] / "artifacts" / "flight_surrogate.pt"
PHYSICS_FILES = ("aero.yaml", "ball.yaml", "environment.yaml", "ground.yaml")
OUTPUTS = ("carry", "carry_side", "total", "total_side", "apex")  # metres, launch-direction frame


@dataclass(frozen=True)
class Domain:
    """Box in (ball speed m/s, launch rad, spin rad/s, |tilt| rad) where the emulator is trusted."""

    low: tuple[float, float, float, float] = (15.0, 1.0 * DEG, 500 * RPM, 0.0)
    high: tuple[float, float, float, float] = (85.0, 40.0 * DEG, 11000 * RPM, 45.0 * DEG)

    def contains(self, x: torch.Tensor) -> torch.Tensor:
        low = torch.tensor(self.low, dtype=x.dtype)
        high = torch.tensor(self.high, dtype=x.dtype)
        return ((x >= low) & (x <= high)).all(-1)


def sample_domain(n: int, generator: torch.Generator) -> Launch:
    """Launches uniform over the domain, along the x axis, tilt of either sign."""
    d = Domain()
    low = torch.tensor(d.low, dtype=torch.float64)
    high = torch.tensor(d.high, dtype=torch.float64)
    u = torch.rand(n, 4, generator=generator, dtype=torch.float64)
    speed, angle, spin, tilt = (low + (high - low) * u).unbind(-1)
    tilt = tilt * torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0)
    zero = torch.zeros(n, dtype=torch.float64)
    return Launch(speed, angle, zero, spin_vector(spin, tilt, angle, zero), zero, zero)


def physics_hash(directory: Path = CONFIG_DIR / "physics") -> str:
    """Identifies the flight physics the emulator was fitted to."""
    h = hashlib.sha256()
    for name in PHYSICS_FILES:
        h.update((directory / name).read_bytes())
    return h.hexdigest()[:16]


def launch_features(launch: Launch) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, 4) inputs with |tilt|, and the sign of the tilt."""
    tilt = launch.spin_axis
    x = torch.stack([launch.ball_speed, launch.launch_angle, launch.spin_rate, tilt.abs()], dim=-1)
    return x, torch.where(tilt < 0, -1.0, 1.0).to(x.dtype)


class FlightNet(nn.Module):
    def __init__(self, width: int = 128, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = 4
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.SiLU()]
            size = width
        layers.append(nn.Linear(size, len(OUTPUTS)))
        self.net = nn.Sequential(*layers)
        domain = Domain()
        self.register_buffer("low", torch.tensor(domain.low))
        self.register_buffer("high", torch.tensor(domain.high))
        self.register_buffer("scale", torch.ones(len(OUTPUTS)))  # metres per output unit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 2.0 * (x - self.low) / (self.high - self.low) - 1.0
        return self.net(z) * self.scale

    def init_(self, generator: torch.Generator) -> None:
        """Seeded initialization; nn.Linear's default draws from the global RNG."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                bound = 1.0 / math.sqrt(m.in_features)
                with torch.no_grad():
                    m.weight.copy_(
                        (torch.rand(m.weight.shape, generator=generator) * 2 - 1) * bound
                    )
                    m.bias.zero_()


@dataclass(frozen=True)
class FlightSurrogate:
    net: FlightNet
    domain: Domain
    physics: str

    @classmethod
    def load(cls, path: Path = WEIGHTS, check: bool = True) -> "FlightSurrogate":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        net = FlightNet(**blob["shape"])
        net.load_state_dict(blob["state"])
        net.eval()
        if check and blob["physics"] != physics_hash():
            raise RuntimeError(
                f"{path} was fitted to other flight physics; rerun scripts/fit_surrogate.py"
            )
        return cls(net=net, domain=Domain(), physics=blob["physics"])

    def predict(self, launch: Launch, clamp: bool = False) -> dict[str, torch.Tensor]:
        """Carry, lateral, total, total lateral (world frame, positive right) and apex.

        `clamp` moves inputs outside the domain to its edge instead of extrapolating.
        """
        shape = launch.ball_speed.shape
        x, sign = launch_features(launch)
        x, sign = x.reshape(-1, 4), sign.reshape(-1)
        if clamp:
            low, high = (
                torch.tensor(b, dtype=x.dtype) for b in (self.domain.low, self.domain.high)
            )
            x = torch.minimum(torch.maximum(x, low), high)
        with torch.no_grad():
            y = self.net(x.float()).double()
        az = launch.azimuth.reshape(-1)
        c, s = torch.cos(az), torch.sin(az)
        out = {}
        for name, i in (("carry", 0), ("total", 2)):
            forward, right = y[:, i], sign * y[:, i + 1]
            out[name] = (forward * c - right * s).reshape(shape)
            lateral = "lateral" if name == "carry" else "total_lateral"
            out[lateral] = (forward * s + right * c).reshape(shape)
        out["apex"] = y[:, 4].reshape(shape)
        return out

    def inside(self, launch: Launch) -> torch.Tensor:
        return self.domain.contains(launch_features(launch)[0])


def fly_fast(
    launch: Launch, params: FlightParams, surrogate: FlightSurrogate
) -> dict[str, torch.Tensor]:
    """`predict`'s outputs: the emulator inside its domain, the ODE outside."""
    out = surrogate.predict(launch)
    outside = ~surrogate.inside(launch)
    if outside.any():
        index = outside.nonzero(as_tuple=True)
        sub = Launch(**{k: getattr(launch, k)[index] for k in vars(launch)})
        f = fly(sub, params)
        for name in out:
            out[name][index] = getattr(f, name)
    return out
