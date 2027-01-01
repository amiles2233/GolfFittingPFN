"""Advice on candidate clubs from one real session (src/golfpfn/recommend.py).

Two kinds of request file, kept in git-ignored data/. Numbers typed in from a screen, a report or a
video, as averages or shot by shot (src/golfpfn/ingest/typed.py has every field):

    current: Elyte 10.5
    clubs:
      Elyte 10.5: {type: driver, loft: 10.5, shots: 8,
                   average: {ball_speed: 139, launch: 14.2, spin: 3400, carry: 232}}
      Elyte 9: {type: driver, like: Elyte 10.5, changes: {loft: -1.5}}

Leave `current` out when no club is the golfer's own, as in a club test: every two clubs are then
put head to head, with odds for either.

Or the name of an exported session and the clubs to compare:

    notes: data/golftec/sessions.yaml
    session: Export_ShotsHistory_x      # file name without .csv
    current: 8 IRON                     # the export's label
    dropped: {8 IRON: 2}                # bad shots deleted, by club; or true or false for all
    candidates:
      longer: {slot: 8i, like: 8 IRON, changes: {length: 0.0127}}   # current club, adjusted (SI)
      another head: {slot: 8i, loft: 0.593, length: 0.95}   # specs left out are unknown

Networks from before Phase 8 fill a missing spec from the catalogue instead. The saved calibration
belongs to one network, so --model with another needs scripts/fit_advice.py --write first.

uv run python scripts/recommend.py data/golftec/request.yaml

scripts/report.py makes a one-page report from the same file.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from golfpfn.carry import Shown
from golfpfn.config import CONFIG_DIR, load_yaml
from golfpfn.ingest.schema import ClubRecord, Session
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.ingest.typed import read_typed
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    ARTIFACT,
    AVERAGES,
    CARRY,
    CARRY_AVERAGES,
    CLUB_TESTS,
    CLUB_TESTS_AVERAGES,
    DEFAULT_MODEL,
    GAPS,
    GAPS_AVERAGES,
    Advice,
    Calibration,
    ClubTests,
    Comparison,
    Option,
    Scale,
    advise,
    compare,
    of,
)
from golfpfn.runs import RUNS
from golfpfn.sim.club import load_catalogue
from golfpfn.units import YARD

HEAD_TO_HEAD = (
    "Scale by chance of being better: 80% and up likely, 65-80% leans toward it, 35-65% neutral."
)
LEGEND = (
    "Scale by chance of helping: under 20% likely hurts, 20-35% leans toward hurting, "
    "35-65% neutral, 65-80% leans toward helping, 80% and up likely helps."
)


def text(a: Advice | Comparison) -> str:
    def swings(club: str, n: int) -> str:
        if not n:
            return "not hit"
        return f"{n} swings made up from its average" if club in a.averaged else f"{n} full swings"

    def odds(o: Option) -> list[str]:
        if o.words == "the same club":
            return []
        return [
            f"    {o.chance:.0%} chance it helps. By size: helps {o.better:.0%}, about the same "
            f"{o.same:.0%}, hurts {o.worse:.0%}",
            f"    expected {o.expected:+.3f} strokes a shot, "
            f"80% range {o.low:+.3f} to {o.high:+.3f}",
        ]

    lines = []
    if isinstance(a, Advice):
        lines += [f"Current club: {a.current} ({swings(a.current, a.shots)})", ""]
        for o in sorted(a.options, key=lambda o: -o.chance):
            lines += [f"  {o.name}: {o.words} ({swings(o.name, o.shots)})", *odds(o)]
    else:
        lines += ["No current club: every two clubs head to head", ""]
        lines += [f"  {k}: {swings(k, n)}" for k, n in a.shots.items()] + [""]
        if a.standings:
            lines.append("  Of the clubs hit, best bet first (strokes per 100 shots against their "
                         "average, not distance):")  # fmt: skip
            for k, s in sorted(a.standings.items(), key=lambda kv: -kv[1].gain):
                lines.append(f"    {k}: expected {100 * s.gain:+.1f}; {s.best:.0%} chance it is "
                             f"the best, {s.worst:.0%} the worst")  # fmt: skip
            lines.append("")
        for k, o in a.pairs:
            yd = [f"{v / YARD:+.0f}" for v in o.carry]
            lines.append(f"  {k} against {o.name}: {o.words}")
            if o.words == "the same club":
                continue
            lines += [
                f"    {1 - o.chance:.0%} chance {k} is better, {o.chance:.0%} {o.name}. By size: "
                f"{k} {o.worse:.0%}, about the same {o.same:.0%}, {o.name} {o.better:.0%}",
                f"    {o.name} carries {yd[0]} yd against {k}, 80% range {yd[1]} to {yd[2]}",
            ]
    if a.carries:
        lines += ["", "Average carry, yd (80% range): all shots | with bad shots taken out, as a "
                  "fitter's screen may show it"]  # fmt: skip
        for k, both in a.carries.items():
            every, kept = (f"{v[0] / YARD:.0f} ({v[1] / YARD:.0f} to {v[2] / YARD:.0f})"
                           for v in both)  # fmt: skip
            lines.append(f"  {k}: {every} | {kept}")
        lines.append("The odds count all shots.")
    margin = Scale.load().margin
    lines += ["", LEGEND if isinstance(a, Advice) else HEAD_TO_HEAD]
    lines += [f"About the same: within {margin:g} strokes a shot, {100 * margin:g} in 100 shots."]
    if a.averaged:
        lines.append("Based on averages, not every shot; the odds allow for that.")
    lines += [f"Warning: {w}" for w in a.warnings]
    lines += ["", "Chances are for golfers in the simulator, not yet checked on real club changes."]
    return "\n".join(lines)


def exported(request: dict) -> tuple[Session, str, dict[str, ClubRecord]]:
    mapping = HistoryMapping.load(CONFIG_DIR / "ingest" / "shots_history.yaml")
    sessions = {s.session_id: s for s in read_sessions(request["notes"], mapping)}
    if request["session"] not in sessions:
        raise SystemExit(f"no session {request['session']!r}; known: {sorted(sessions)}")
    candidates = {k: ClubRecord.model_validate(v) for k, v in request["candidates"].items()}
    session = sessions[request["session"]]
    if (dropped := request.get("dropped")) is not None:
        session = Session.model_validate(
            dict(session)
            | {"dropped": dropped if isinstance(dropped, dict)
               else dict.fromkeys(session.clubs, bool(dropped))}
        )  # fmt: skip
    return session, request["current"], candidates


@dataclass(frozen=True)
class Consulted:
    """A request file, and what the tool says of it."""

    session: Session
    advice: Advice | Comparison
    model: Trained
    checkpoint: Path


def consult(path: Path, name: str = DEFAULT_MODEL, gaps: bool = False) -> Consulted:
    """Advice on a request file from the network `name`, under runs/. With `gaps`, every candidate
    also says how much farther it carries than the current club (a club test always does)."""
    request = load_yaml(path)
    if "clubs" in request:
        session, current, others = read_typed(path)
        candidates = {k: session.clubs[k] for k in others}
    else:
        session, current, candidates = exported(request)
    checkpoint = RUNS / name
    # Averages of another kind of club are no evidence here, and need no other calibration.
    slot = session.clubs[current or next(iter(session.clubs))].slot
    averaged = any(session.clubs[k].slot == slot for k in session.averages)
    model = Trained.load(checkpoint)
    path = of(checkpoint, CARRY_AVERAGES if averaged else CARRY)
    shown = Shown.load(checkpoint, path) if path.exists() else None  # older networks have none
    if current is None:
        path = of(checkpoint, CLUB_TESTS_AVERAGES if averaged else CLUB_TESTS)
        tests = ClubTests.load(checkpoint, path)
        advice = compare(session, model, tests, load_catalogue(), shown)
    else:
        path = of(checkpoint, AVERAGES if averaged else ARTIFACT)
        calibration = Calibration.load(checkpoint, path)
        gap = None
        if gaps:
            path = of(checkpoint, GAPS_AVERAGES if averaged else GAPS)
            gap = Calibration.load(checkpoint, path)
        advice = advise(session, current, candidates, model, calibration, load_catalogue(),
                        gap, shown)  # fmt: skip
    return Consulted(session, advice, model, checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="under runs/")
    args = parser.parse_args()
    print(text(consult(args.request, args.model).advice))


if __name__ == "__main__":
    main()
