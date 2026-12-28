"""A fitting told club by club: what the network thinks of every club after each one is hit.

All clubs are set against the first one hit, whether hit yet or not, on two things: how much further
the golfer truly carries it on average, and which of the two is better, if either (recommend.py).
In a fitting the first club is the golfer's own and the question is whether another helps
(`advise`). In a club test it is not, and the two are put head to head (`compare`).
"""

from dataclasses import dataclass

from golfpfn.ingest.schema import Session
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import Calibration, ClubTests, Option, advise, compare
from golfpfn.sim.club import ClubSpec


@dataclass(frozen=True)
class Calibrations:
    """For sessions of shots, and for those with averages in them."""

    odds: tuple[Calibration, Calibration]
    gaps: tuple[Calibration, Calibration]
    tests: tuple[ClubTests, ClubTests]


@dataclass(frozen=True)
class Step:
    hit: tuple[str, ...]  # clubs hit so far, the latest last
    options: list[Option]  # every club but the first, against it
    others: list[tuple[str, Option]]  # club test: the other pairs, as in `Comparison`
    warnings: list[str]


@dataclass(frozen=True)
class Replay:
    first: str
    shots: dict[str, int | None]  # per club; None if an average does not say
    seen: dict[str, float]  # average carry minus the first club's, m, of clubs that show carry
    steps: list[Step]
    own: bool  # the first club is the golfer's own


def _hit(session: Session) -> Session:
    """The shots the network gets to see."""
    full = session.right_handed().full_swings()
    return full.model_copy(update={"shots": [s for s in full.shots if s.ball_speed is not None]})


def replay(
    session: Session,
    order: list[str],
    model: Trained,
    calibrations: Calibrations,
    catalogue: dict[str, ClubSpec],
    own: bool,
) -> Replay:
    """The session's clubs were hit in `order`, the first being the golfer's `own` or not. Clubs
    left out of it, or without usable shots, are never hit but are asked about all the same."""
    shots = _hit(session).shots
    counts: dict[str, int | None] = {k: sum(s.club == k for s in shots) for k in session.clubs}
    counts |= {k: a.shots for k, a in session.averages.items()}
    if len(set(order)) != len(order) or not set(order) <= set(session.clubs):
        raise ValueError(f"order must name clubs of the session once each: {order}")
    order = [k for k in order if counts[k] != 0]
    if not order:
        raise ValueError("no club has shots with ball speed")
    first = order[0]
    others = {k: c for k, c in session.clubs.items() if k != first}
    clubs = {k: session.clubs[k] for k in [*order, *(k for k in others if k not in order)]}

    steps = []
    for i in range(1, len(order) + 1):
        hit = tuple(order[:i])
        averages = {k: a for k, a in session.averages.items() if k in hit}
        known = session.model_copy(
            update={
                "shots": [s for s in session.shots if s.club in hit],
                "averages": averages,
                "clubs": {k: session.clubs[k] for k in hit} if own else clubs,
            }
        )
        kind = int(bool(averages))
        if own:
            odds, gaps = calibrations.odds[kind], calibrations.gaps[kind]
            advice = advise(known, first, others, model, odds, catalogue, gaps)
            steps.append(Step(hit, advice.options, [], advice.warnings))
        else:
            c = compare(known, model, calibrations.tests[kind], catalogue)
            against = {o.name: o for a, o in c.pairs if a == first}
            rest = [(a, o) for a, o in c.pairs if a != first]
            steps.append(Step(hit, [against[k] for k in others], rest, c.warnings))

    carry = {k: a.mean["carry"] for k, a in session.averages.items() if "carry" in a.mean}
    for k in order:
        values = [s.carry for s in shots if s.club == k and s.carry is not None]
        if values:
            carry[k] = sum(values) / len(values)
    seen = {k: carry[k] - carry[first] for k in order if k in carry and first in carry}
    return Replay(first, counts, seen, steps, own)
