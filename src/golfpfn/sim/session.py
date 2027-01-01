"""Within a session: blocks of shots with their own level, a warm-up and a slow drift.

A session is a run of blocks, one per club. Every block has an offset in each delivery channel that
no one can tell from a real difference between clubs; the first shots of the session are slower
until the golfer is warm; and club speed drifts. None of it is in what the network predicts, which
is the golfer's settled level for the day (configs/prior/session.yaml, A-132, A-133).
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.config import CONFIG_DIR, Fixed, Param, load_params
from golfpfn.sim.golfer import SHOT_CHANNELS, Golfers

SPEED = SHOT_CHANNELS.index("speed")
DRIFT_SHOTS = 30.0  # the span `drift_per_30` is quoted over: a unit, not an assumption


@dataclass(frozen=True)
class Session:
    """One session per golfer, m of them, with up to J blocks each."""

    start: torch.Tensor  # (m, J) shots hit before each club's block
    block: torch.Tensor  # (m, J, 7) each block's offset, by SHOT_CHANNELS (speed as a log)
    deficit: torch.Tensor  # (m,) log speed missing at the first shot
    tau: torch.Tensor  # (m,) shots over which that decays
    drift: torch.Tensor  # (m,) log speed gained per shot

    def shift(self, club: int, n_shots: int) -> torch.Tensor:
        """(m, n_shots, 7): what is added to the delivery of each shot of a club's block."""
        place = self.start[:, club, None] + torch.arange(n_shots)  # shots hit before this one
        speed = -self.deficit[:, None] * torch.exp(-place / self.tau[:, None])
        speed = speed + self.drift[:, None] * place
        out = self.block[:, club, None, :].expand(-1, n_shots, -1).clone()
        out[..., SPEED] += speed
        return out

    def place(self, club_of: torch.Tensor, shot_of: torch.Tensor) -> torch.Tensor:
        """(m, k): the place in the session, from 1, of shot shot_of of club club_of."""
        return self.start.gather(1, club_of) + shot_of + 1


@dataclass(frozen=True)
class SessionPrior:
    params: dict[str, Param]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "prior" / "session.yaml") -> "SessionPrior":
        return cls(load_params(path))

    def cold(self, on: bool = True) -> "SessionPrior":
        """Sessions where nobody warmed up, the golfer's own club comes first and the order is
        known: an evaluation set, not a belief."""
        if not on:
            return self
        fixed = {"p_warm": 0.0, "p_club_a_first": 1.0, "p_order_known": 1.0}
        changed = {
            k: self.params[k].model_copy(update={"spec": Fixed(dist="fixed", value=v)})
            for k, v in fixed.items()
        }
        return SessionPrior(self.params | changed)

    def draw(self, golfers: Golfers, n_shots: torch.Tensor, g: torch.Generator) -> Session:
        """Sessions for golfers who hit n_shots (m, J) with each club; club 0 is their own."""
        p = self.params
        m, clubs = n_shots.shape

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, generator=g, dtype=torch.float64)

        # The order of the blocks: the golfer's own club first, or any order.
        rank = u(m, clubs)
        rank[:, 0] = torch.where(u(m) < p["p_club_a_first"].si, -1.0, rank[:, 0])
        earlier = rank[:, None, :] < rank[:, :, None]  # [i, j, l]: club l comes before club j
        start = (earlier * n_shots[:, None, :]).sum(-1)

        z = torch.randn(m, clubs, len(SHOT_CHANNELS), generator=g, dtype=torch.float64)
        sd = p["block_fraction"].si * golfers.shot_sd
        sd = torch.cat([p["block_speed_sd"].sample_si((m, 1), g), sd[:, 1:]], 1)
        assert SPEED == 0
        warm = u(m) < p["p_warm"].si
        cold, warmed = (p[f"deficit_{k}"].sample_si((m,), g) for k in ("cold", "warm"))
        return Session(
            start=start,
            block=z * sd[:, None, :],
            deficit=torch.where(warm, warmed, cold),
            tau=p["time_constant"].sample_si((m,), g),
            drift=p["drift_per_30"].sample_si((m,), g) / DRIFT_SHOTS,
        )

    def order_known(self, m: int, g: torch.Generator) -> torch.Tensor:
        """(m,) bool: the network is told each shot's place in the session."""
        return torch.rand(m, generator=g, dtype=torch.float64) < self.params["p_order_known"].si
