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

    @classmethod
    def load(cls, config_dir: Path = CONFIG_DIR) -> "Simulator":
        return cls(
            population=Population.load(config_dir / "prior"),
            catalogue=load_catalogue(config_dir / "prior" / "clubs.yaml"),
            impact_params=ImpactParams.load(config_dir / "physics"),
            flight_params=FlightParams.load(config_dir / "physics"),
            monitors={m: Monitor.load(m, config_dir / "monitors") for m in MONITORS},
        )

    def swing(
        self,
        golfers: Golfers,
        slot: str,
        n_shots: int,
        generator: torch.Generator,
        club: ClubSpec | None = None,
    ) -> Shots:
        """Each golfer hits n_shots with `club`, a variant of the reference club for `slot`.

        `club` has shape () or (golfers,) and defaults to the reference club itself.
        """
        reference = self.catalogue[slot]
        club = reference if club is None else club
        delivery = deliver(golfers, club, reference, self.catalogue["7i"], n_shots, generator)
        launch = impact(delivery, _per_shot(club, golfers.n), self.impact_params)
        return Shots(delivery, launch, fly(launch, self.flight_params))

    def measure(
        self,
        shots: Shots,
        monitor: str,
        generator: torch.Generator,
        club: ClubSpec,
    ) -> Readings:
        return self.monitors[monitor].measure(
            shots.delivery, shots.launch, shots.flight, club, self.flight_params, generator
        )


def _per_shot(club: ClubSpec, n: int) -> ClubSpec:
    """Give every field shape (n, 1) so it broadcasts over shots."""
    fields = {k: v.expand(n)[:, None] for k, v in vars(club).items()}
    return ClubSpec(**fields)
