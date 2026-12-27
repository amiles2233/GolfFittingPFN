"""Readings: any launch monitor as a partial, noisy view of the same shots.

Each session draws a device (configs/monitors/profiles.yaml), how wrong each of its readings is
(errors.yaml), and how readings are estimated, go missing and are labelled (behavior.yaml). A
reading reaches the network with a state: measured, estimated, or present but of unknown origin.
Estimates are computed from the device's own noisy readings (estimates.yaml), never from the true
swing, so they carry no news. Computed carry, side and peak height come from our flight model on
those readings, times a factor per session.

`measurement.Monitor` is the older model, three fixed device classes, kept for Tier S (whose exact
posterior assumes it) and for comparisons.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, Param, load_tables, load_yaml
from golfpfn.sim.flight import Flight
from golfpfn.sim.impact import Delivery, Launch, spin_vector
from golfpfn.sim.measurement import (
    CHANNELS,
    MONITORS,
    STATES,
    Monitor,
    Readings,
    true_readings,
)

MEASURED, ESTIMATED, UNKNOWN = (STATES.index(s) for s in ("measured", "estimated", "unknown"))
# Readings that come and go together.
GROUPS = {
    "launch": ("launch_angle",),
    "direction": ("azimuth",),
    "spin": ("spin_rate", "spin_axis"),
    "landing": ("carry", "lateral"),
    "height": ("apex",),
    "speed": ("club_speed",),
    "delivery": ("attack_angle", "path"),
    "face": ("face_angle", "dynamic_loft"),
    "strike": ("strike_toe", "strike_high"),
}
CLUB = ("club_speed", "attack_angle", "path", "face_angle", "dynamic_loft", *GROUPS["strike"])
COMPUTED = ("carry", "lateral", "apex")
ESTIMABLE = ("spin_rate", "spin_axis", "club_speed", "face_angle", "dynamic_loft", *COMPUTED)
CODES = {"M": MEASURED, "E": ESTIMATED, "R": UNKNOWN, "either": -1}


def at(*channels: str) -> list[int]:
    return [CHANNELS.index(c) for c in channels]


@cache
def device_names(directory: Path = CONFIG_DIR / "monitors") -> tuple[str, ...]:
    """What TaskBatch.monitor indexes: the three old classes, then the profiles."""
    return (*MONITORS, *load_yaml(directory / "profiles.yaml"))


def profile_codes(entry: dict) -> list[int]:
    unknown = set(entry["channels"]) - set(CHANNELS)
    if unknown:
        raise ValueError(f"unknown channels {sorted(unknown)}")
    return [CODES[entry["channels"][c]] if c in entry["channels"] else 0 for c in CHANNELS]


@cache
def _default_states(name: str) -> tuple[tuple[str, str], ...]:
    directory = CONFIG_DIR / "monitors"
    if name in MONITORS:
        return tuple(Monitor.load(name, directory).states.items())
    entry = load_yaml(directory / "profiles.yaml").get(name)
    codes = profile_codes(entry) if entry else []
    # A profile's "either" depends on the session, so it is unknown until someone says.
    return tuple((c, STATES[max(k, 0) or UNKNOWN]) for c, k in zip(CHANNELS, codes, strict=False))


def default_states(name: str) -> dict[str, str]:
    """How a known device makes its readings; empty for one nobody listed."""
    return dict(_default_states(name))


@dataclass(frozen=True)
class Devices:
    """One device per session, m sessions."""

    name: torch.Tensor  # (m,) index into device_names()
    label: torch.Tensor  # (m, C) index into STATES, as the network is told
    estimated: torch.Tensor  # (m, C) bool: computed from other readings, whatever the label
    shot_sd: torch.Tensor  # (m, C)
    offset: torch.Tensor  # (m, C) this session's constant errors
    log_factor: torch.Tensor  # (m, 5): carry, lateral, apex, spin, smash
    failure: torch.Tensor  # (m, 2): chance per shot that the club readings, and the spin, fail


@dataclass(frozen=True)
class ReadingPrior:
    codes: dict[str, list[int]]
    weight: dict[str, float]
    error: dict[str, torch.Tensor]  # shot, offset -> (C, 2) low and high
    shared: float
    behavior: dict[str, Param]
    estimates: dict[str, dict[str, float]]

    @classmethod
    def load(cls, directory: Path = CONFIG_DIR / "monitors") -> "ReadingPrior":
        profiles = load_yaml(directory / "profiles.yaml")
        errors = load_yaml(directory / "errors.yaml")

        def ranges(kind: str) -> torch.Tensor:
            p = {c: Param.model_validate(errors[kind][c]) for c in CHANNELS}
            return torch.tensor(
                [[p[c].spec.low * p[c].to_si, p[c].spec.high * p[c].to_si] for c in CHANNELS],
                dtype=torch.float64,
            )

        behavior = load_yaml(directory / "behavior.yaml")
        # Empty only while scripts/calibrate_estimates.py writes it for the first time.
        path = directory / "estimates.yaml"
        estimates = {k: t.si for k, t in load_tables(path).items()} if load_yaml(path) else {}
        return cls(
            codes={k: profile_codes(v) for k, v in profiles.items()},
            weight={k: float(v["weight"]) for k, v in profiles.items()},
            error={k: ranges(k) for k in ("shot", "offset")},
            shared=Param.model_validate(errors["shared"]).si,
            behavior={k: Param.model_validate(v) for k, v in behavior.items()},
            estimates=estimates,
        )

    def held_out(self, codes: torch.Tensor) -> torch.Tensor:
        """(m,) bool: the session's set of readings is one kept out of training."""
        sets = [torch.tensor(v) > 0 for k, v in self.codes.items() if self.weight[k] == 0]
        return torch.stack([((codes > 0) == s).all(-1) for s in sets]).any(0)

    def draw(self, m: int, g: torch.Generator, weight: dict[str, float] | None = None) -> Devices:
        """Devices for m sessions, by `weight` (default: the training mix)."""
        weight = self.weight if weight is None else weight
        b, names = self.behavior, list(weight)
        if unknown := set(names) - set(self.codes):
            raise ValueError(f"unknown devices {sorted(unknown)}")
        w = torch.tensor([weight[k] for k in names], dtype=torch.float64)
        pick = torch.multinomial(w, m, replacement=True, generator=g)
        codes = torch.tensor([self.codes[k] for k in names])[pick]

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, generator=g, dtype=torch.float64)

        # The random profile: ball speed, and any groups besides.
        on = u(m, len(GROUPS)) < b["p_group"].si
        how = torch.where(u(m, len(GROUPS) + 1) < 0.5, MEASURED, ESTIMATED)
        how = torch.where(u(m, len(GROUPS) + 1) < b["p_stated"].si, how, UNKNOWN)
        free = torch.zeros_like(codes)
        ball = torch.where(how[:, -1] == ESTIMATED, MEASURED, how[:, -1])
        free[:, at("ball_speed")] = ball[:, None]
        for i, channels in enumerate(GROUPS.values()):
            for c in at(*channels):
                can = CHANNELS[c] in ESTIMABLE
                code = (
                    how[:, i] if can else torch.where(how[:, i] == ESTIMATED, MEASURED, how[:, i])
                )
                free[:, c] = torch.where(on[:, i], code, 0)
        # A held-out device's set of readings is never drawn by chance, here or by a drop below.
        free[self.held_out(free)] = torch.tensor(self.codes["trackman_outdoor"])
        random = torch.tensor([k == "random" for k in names])[pick]
        codes = torch.where(random[:, None], free, codes)
        either = torch.where(u(m, 1) < 0.5, MEASURED, ESTIMATED)
        codes = torch.where(codes < 0, either, codes)

        drop = u(m, len(GROUPS)) < b["p_drop_group"].si
        dropped = codes.clone()
        for i, channels in enumerate(GROUPS.values()):
            for c in at(*channels):
                dropped[:, c] = torch.where(drop[:, i], 0, codes[:, c])
        codes = torch.where(self.held_out(dropped)[:, None], codes, dropped)
        index = torch.tensor([device_names().index(k) for k in names])[pick]
        return self.with_labels(codes, index, g)

    def with_labels(self, codes: torch.Tensor, index: torch.Tensor, g: torch.Generator) -> Devices:
        """Devices that report `codes` (m, C), indices into STATES, with errors drawn."""
        m, n = codes.shape
        b = self.behavior

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, generator=g, dtype=torch.float64)

        def z(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        p = torch.full((n,), b["p_unknown_is_estimate"].si, dtype=torch.float64)
        p[at(*COMPUTED)] = b["p_unknown_flight_is_computed"].si
        can = torch.tensor([c in ESTIMABLE for c in CHANNELS])
        # Carry, side and height are computed together or not at all.
        roll = u(m, n)
        roll[:, at(*COMPUTED)] = roll[:, at("carry")]
        estimated = can & ((codes == ESTIMATED) | ((codes == UNKNOWN) & (roll < p)))
        unlabelled = u(m, 1) < b["p_unlabelled"].si
        label = torch.where(unlabelled & (codes > 0), UNKNOWN, codes)

        quality = self.shared**0.5 * z(m, 1, 1) + (1 - self.shared) ** 0.5 * z(m, 2, n)
        share = 0.5 * (1 + torch.erf(quality / 2**0.5))
        low, high = (
            torch.stack([self.error[k][:, i] for k in ("shot", "offset")]).log() for i in (0, 1)
        )
        shot_sd, offset_sd = (low + (high - low) * share).exp().unbind(1)
        spread = [b[f"{k}_factor"].si for k in ("carry", "lateral", "apex", "spin", "smash")]
        failing = u(m, 1) < b["p_failing"].si
        rates = torch.stack(
            [b[f"{k}_failure_rate"].sample_si((m,), g) for k in ("club", "ball")], 1
        )
        return Devices(
            name=index,
            label=label,
            estimated=estimated,
            shot_sd=shot_sd,
            offset=offset_sd * z(m, n),
            log_factor=torch.tensor(spread, dtype=torch.float64) * z(m, 5),
            failure=torch.where(failing, rates, 0.0),
        )

    def estimate(
        self, read: dict[str, torch.Tensor], has_club: torch.Tensor, loft: torch.Tensor, kind: str
    ) -> dict[str, torch.Tensor]:
        """A device's estimates from its readings (m, k). `has_club` (m, 1): it reads attack angle
        and path. `loft` (m, k): the club's static loft, which the golfer tells the device."""
        e = {k: v for k, v in self.estimates.items() if k.startswith(kind)}
        launch, attack = read["launch_angle"], read["attack_angle"]
        side, path = read["azimuth"], read["path"]
        ball = read["ball_speed"].log()

        def fit(name: str, **x: torch.Tensor) -> torch.Tensor:
            c = e[f"{kind}_{name}"]
            return c["const"] + sum(c[k] * v for k, v in x.items())

        def either(name: str, simple: dict, full: dict) -> torch.Tensor:
            return torch.where(has_club, fit(f"{name}_club", **full), fit(name, **simple))

        ball_only = {"launch": launch, "loft": loft}
        out = {
            "dynamic_loft": either("dynamic_loft", ball_only, ball_only | {"attack": attack}),
            "face_angle": either("face_angle", {"side": side}, {"side": side, "path": path}),
            "spin_rate": either("spin_rate", ball_only | {"ball": ball},
                                ball_only | {"ball": ball, "attack": attack}).exp(),
            "spin_axis": either("spin_axis", {"side": side}, {"side": side, "path": path}),
        }  # fmt: skip
        out["club_speed"] = (ball - fit("smash", loft=loft)).exp()
        return out

    def measure(
        self,
        d: Devices,
        delivery: Delivery,
        launch: Launch,
        flight: Flight,
        loft: torch.Tensor,
        kind: str,
        fly: Callable[[Launch], Flight],
        g: torch.Generator,
    ) -> Readings:
        """Readings of shots (m, k); `loft` (m, k) is the static loft of each shot's club."""
        true = true_readings(delivery, launch, flight).values()
        truth = torch.stack([v.expand_as(launch.ball_speed) for v in true], -1)
        noise = torch.randn(truth.shape, generator=g, dtype=torch.float64)
        values = truth + d.offset[:, None] + d.shot_sd[:, None] * noise
        read = {c: values[..., i] for i, c in enumerate(CHANNELS)}
        read["ball_speed"] = read["ball_speed"].clamp(min=1.0)

        has = d.label > 0
        has_club = has[:, at("attack_angle")] & has[:, at("path")]
        # A device that gives no direction assumes a straight start.
        side = torch.where(has[:, at("azimuth")], read["azimuth"], 0.0)
        guess = self.estimate(read | {"azimuth": side}, has_club, loft, kind)
        carry_f, lateral_f, apex_f, spin_f, smash_f = d.log_factor.exp().T[..., None]
        guess["spin_rate"] = guess["spin_rate"] * spin_f
        guess["club_speed"] = guess["club_speed"] / smash_f
        made = {c: d.estimated[:, [i]] for i, c in enumerate(CHANNELS)}
        # Spin and axis the device does not report are still what its flight model must assume.
        own = {c: torch.where(made[c] | ~has[:, at(c)], guess[c], read[c])
               for c in ("spin_rate", "spin_axis")}  # fmt: skip
        for c in guess:
            read[c] = torch.where(made[c], guess[c], read[c])
        read["spin_rate"] = read["spin_rate"].clamp(min=0.0)

        spin = spin_vector(own["spin_rate"].clamp(min=0.0), own["spin_axis"],
                           read["launch_angle"], side)  # fmt: skip
        zero = torch.zeros_like(side)
        flown = fly(Launch(read["ball_speed"], read["launch_angle"], side, spin, zero, zero))
        for c, f in (("carry", carry_f), ("lateral", lateral_f), ("apex", apex_f)):
            read[c] = torch.where(made[c], getattr(flown, c) * f, read[c])

        values = torch.stack([read[c] for c in CHANNELS], -1)
        fails = torch.rand(*truth.shape[:2], 2, generator=g, dtype=torch.float64)
        fails = fails < d.failure[:, None]
        lost = torch.zeros(truth.shape, dtype=torch.bool)
        lost[..., at(*CLUB)] = fails[..., :1]
        lost[..., at("spin_rate", "spin_axis")] = fails[..., 1:]
        state = torch.where(lost, 0, d.label[:, None].expand(truth.shape))
        return Readings(values=torch.where(state > 0, values, torch.nan), state=state)
