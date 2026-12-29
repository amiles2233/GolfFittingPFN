"""The composed simulator: golfer -> delivery -> impact -> flight -> measurement."""

from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR
from golfpfn.sim.club import ClubSpec, load_catalogue
from golfpfn.sim.delivery import deliver
from golfpfn.sim.flight import Flight, FlightParams, fly
from golfpfn.sim.golfer import Golfers, Population
from golfpfn.sim.impact import Delivery, ImpactParams, Launch, impact
from golfpfn.sim.measurement import MONITORS, Monitor, Readings
from golfpfn.sim.readings import Devices, ReadingPrior
from golfpfn.sim.surrogate import FlightSurrogate, fly_fast


@dataclass(frozen=True)
class Shots:
    """True outcomes of a batch of swings. Every field has shape (golfers, shots)."""

    delivery: Delivery
    launch: Launch
    flight: Flight


@dataclass(frozen=True)
class Simulator:
    population: Population
    catalogue: dict[str, ClubSpec]
    impact_params: ImpactParams
    flight_params: FlightParams
    monitors: dict[str, Monitor]
    readings: ReadingPrior
    # With an emulator, flights carry only positions and height (Flight.positions); without, all.
    surrogate: FlightSurrogate | None = None
    emulator_only: bool = False  # clamp to the emulator's domain instead of using the ODE outside

    @classmethod
    def load(
        cls, config_dir: Path = CONFIG_DIR, fast: bool = False, emulator_only: bool = False
    ) -> "Simulator":
        """`fast` uses the flight emulator, falling back to the ODE outside its domain.
        `emulator_only` uses it everywhere, clamped to its domain (Tier S)."""
        return cls(
            population=Population.load(config_dir / "prior"),
            catalogue=load_catalogue(config_dir / "prior" / "clubs.yaml"),
            impact_params=ImpactParams.load(config_dir / "physics"),
            flight_params=FlightParams.load(config_dir / "physics"),
            monitors={m: Monitor.load(m, config_dir / "monitors") for m in MONITORS},
            readings=ReadingPrior.load(config_dir / "monitors"),
            surrogate=FlightSurrogate.load() if fast or emulator_only else None,
            emulator_only=emulator_only,
        )

    def fly(self, launch: Launch) -> Flight:
        if self.surrogate is None:
            return fly(launch, self.flight_params)
        if self.emulator_only:
            return Flight.positions(**self.surrogate.predict(launch, clamp=True))
        return Flight.positions(**fly_fast(launch, self.flight_params, self.surrogate))

    def swing(
        self,
        golfers: Golfers,
        slot: str,
        n_shots: int,
        generator: torch.Generator,
        club: ClubSpec | None = None,
        shift: torch.Tensor | None = None,
    ) -> Shots:
        """Each golfer hits n_shots with `club`, a variant of the reference club for `slot`.

        `club` has shape () or (golfers,) and defaults to the reference club itself. `shift`
        (golfers, n_shots, 7) is what the session adds to each shot's delivery, if anything.
        """
        reference = self.catalogue[slot]
        club = reference if club is None else club
        delivery = deliver(
            golfers, club, reference, self.catalogue["7i"], n_shots, generator, shift
        )
        launch = impact(delivery, _per_shot(club, golfers.n), self.impact_params)
        return Shots(delivery, launch, self.fly(launch))

    def measure(
        self,
        shots: Shots,
        monitor: str,
        generator: torch.Generator,
        club: ClubSpec,
    ) -> Readings:
        return self.monitors[monitor].measure(
            shots.delivery, shots.launch, shots.flight, club, self.fly, generator
        )

    def read(
        self,
        shots: Shots,
        devices: Devices,
        loft: torch.Tensor,
        kind: str,
        generator: torch.Generator,
    ) -> Readings:
        """What `devices`, one per golfer, report; `loft` is each shot's static loft."""
        return self.readings.measure(
            devices, shots.delivery, shots.launch, shots.flight, loft, kind, self.fly, generator
        )


def _per_shot(club: ClubSpec, n: int) -> ClubSpec:
    """Give every field shape (n, 1) so it broadcasts over shots."""
    fields = {k: v.expand(n)[:, None] for k, v in vars(club).items()}
    return ClubSpec(**fields)
