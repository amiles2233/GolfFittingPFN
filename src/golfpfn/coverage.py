"""Is a session like the ones the network trained on?

The network answers anything it is given, and outside its training its answers are wrong without
warning. `Coverage` holds what a sample of training sessions looked like, by kind of club: the range
of each reading, of each known spec, of each known change from the current club (the lowest and
highest seen), and how many shots and clubs a session held. `check` compares one session with
that and says, in words, what falls outside. The ranges are measured (scripts/fit_coverage.py),
not typed in, so they follow the training prior.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from golfpfn.sim.measurement import CHANNELS
from golfpfn.sim.readings import GROUPS
from golfpfn.tasks.encoding import HIDEABLE, SPEC_FIELDS, decode_clubs, decode_context
from golfpfn.tasks.schema import TaskBatch

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "coverage.json"
KINDS = ("driver", "iron")
FIRST = len(SPEC_FIELDS) - len(HIDEABLE)


def _range(v: torch.Tensor) -> list[float] | None:
    """The lowest and highest value seen, or None for something training hardly ever had."""
    if v.numel() < 100:
        return None
    return [float(v.min()), float(v.max())]


@dataclass(frozen=True)
class Coverage:
    ranges: dict[str, dict]

    @classmethod
    def fit(cls, batch: TaskBatch) -> "Coverage":
        """From a sample of training sessions."""
        d, q = decode_context(batch.context), decode_clubs(batch.query)
        driver = q["spec"][:, 0, SPEC_FIELDS.index("is_driver")] > 0.5
        shots = batch.context_mask.sum(1)
        clubs = torch.stack(
            [((d["club"] == j) & batch.context_mask).any(1) for j in range(d["club"].max() + 1)], 1
        ).sum(1)
        out = {}
        for kind, of_kind in zip(KINDS, (driver, ~driver), strict=True):
            rows = batch.context_mask & of_kind[:, None]
            spec = torch.cat([d["spec"][rows], q["spec"][of_kind].flatten(0, 1)])
            known = torch.cat([d["known"][rows], q["known"][of_kind].flatten(0, 1)])
            change, change_known = q["change"][of_kind, 1:], q["change_known"][of_kind, 1:]
            out[kind] = {
                "readings": {
                    c: _range(d["values"][rows][:, j][d["mask"][rows][:, j]])
                    for j, c in enumerate(CHANNELS)
                },
                "specs": {
                    f: _range(spec[:, FIRST + j][known[:, j]]) for j, f in enumerate(HIDEABLE)
                },
                "changes": {
                    f: _range(change[..., j][change_known[..., j] & (change[..., j] != 0)])
                    for j, f in enumerate(HIDEABLE)
                },
                "shots": [int(shots[of_kind].min()), int(shots[of_kind].max())],
                "clubs": int(clubs[of_kind].max()),
            }
        return cls(out)

    def save(self, path: Path = ARTIFACT) -> None:
        path.write_text(json.dumps(self.ranges, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path = ARTIFACT) -> "Coverage":
        return cls(json.loads(path.read_text()))

    def check(self, context: torch.Tensor, mask: torch.Tensor, query: torch.Tensor) -> list[str]:
        """What about one session, context (k, ...), mask (k,) and query (c, ...), lies outside
        training. An empty list means nothing found, not that the answer is right."""
        d, q = decode_context(context[mask]), decode_clubs(query)
        found = []
        numbers = torch.cat([d["spec"][:, 0], q["spec"][:, 0]]).unique()
        if len(numbers) > 1:
            found.append(
                "more than one kind of club in the session: the network trained on one at a time"
            )
        driver = bool(q["spec"][0, SPEC_FIELDS.index("is_driver")] > 0.5)
        r = self.ranges["driver" if driver else "iron"]

        def outside(value: float, limits: list[float] | None) -> bool:
            return limits is not None and not limits[0] <= value <= limits[1]

        k = int(mask.sum())
        if not r["shots"][0] <= k <= r["shots"][1]:
            found.append(f"{k} shots: training sessions held {r['shots'][0]} to {r['shots'][1]}")
        hit = d["club"].unique()
        if len(hit) > r["clubs"]:
            found.append(f"{len(hit)} clubs hit: training sessions held at most {r['clubs']}")
        ball = d["mask"][:, CHANNELS.index("ball_speed")]
        if k and not bool(ball.all()):
            found.append(f"{int((~ball).sum())} shots without ball speed: training always had it")
        for j, c in enumerate(CHANNELS):
            v = d["values"][:, j][d["mask"][:, j]]
            n = sum(outside(float(x), r["readings"][c]) for x in v)
            if n:
                found.append(f"{c}: {n} of {len(v)} readings beyond anything in training")
        spec = torch.cat([d["spec"], q["spec"]])
        known = torch.cat([d["known"], q["known"]])
        for j, f in enumerate(HIDEABLE):
            v = spec[:, FIRST + j][known[:, j]].unique()
            if any(outside(float(x), r["specs"][f]) for x in v):
                found.append(f"{f}: a club's value is beyond anything in training")
            c = q["change"][1:, j][q["change_known"][1:, j] & (q["change"][1:, j] != 0)]
            if any(outside(float(x), r["changes"][f]) for x in c):
                found.append(f"{f}: a change from the current club larger than any in training")
        # In training at most one club lacks one group of readings that the others have.
        ragged = 0
        for channels in GROUPS.values():
            j = CHANNELS.index(channels[0])
            has = [bool(d["mask"][d["club"] == c, j].any()) for c in hit]
            ragged += any(has) and not all(has)
        if ragged > 1:
            found.append(
                f"clubs differ in {ragged} groups of readings: in training one club lacked one "
                "group at most"
            )
        if len(hit) > 1 and not bool(d["order_known"].any()):
            found.append(
                "shot order unknown: a golfer warming up cannot be told from a better club"
            )
        return found
