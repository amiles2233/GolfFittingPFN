"""Advice on candidate clubs from one real session (src/golfpfn/recommend.py).

Two kinds of request file, kept in git-ignored data/. Numbers typed in from a screen, a report or a
video, as averages or shot by shot (src/golfpfn/ingest/typed.py has every field):

    current: Elyte 10.5
    clubs:
      Elyte 10.5: {type: driver, loft: 10.5, shots: 8,
                   average: {ball_speed: 139, launch: 14.2, spin: 3400, carry: 232}}
      Elyte 9: {type: driver, like: Elyte 10.5, changes: {loft: -1.5}}

Or the name of an exported session and the clubs to compare:

    notes: data/golftec/sessions.yaml
    session: Export_ShotsHistory_x      # file name without .csv
    current: 8 IRON                     # the export's label
    candidates:
      longer: {slot: 8i, like: 8 IRON, changes: {length: 0.0127}}   # current club, adjusted (SI)
      another head: {slot: 8i, loft: 0.593, length: 0.95}   # specs left out are unknown

Networks from before Phase 8 fill a missing spec from the catalogue instead. The saved calibration
belongs to one network, so --model with another needs scripts/fit_advice.py --write first.

uv run python scripts/recommend.py data/golftec/request.yaml
"""

import argparse
from pathlib import Path

from golfpfn.config import CONFIG_DIR, load_yaml
from golfpfn.ingest.schema import ClubRecord, Session
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.ingest.typed import read_typed
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import ARTIFACT, AVERAGES, Advice, Calibration, advise
from golfpfn.runs import RUNS
from golfpfn.sim.club import load_catalogue


def text(a: Advice) -> str:
    def swings(club: str, n: int) -> str:
        return f"{n} swings made up from its average" if club in a.averaged else f"{n} full swings"

    lines = [f"Current club: {a.current} ({swings(a.current, a.shots)})", ""]
    for o in sorted(a.options, key=lambda o: -o.expected):
        lines.append(
            f"  {o.name}: expected {o.expected:+.3f} strokes a shot "
            f"(80% range {o.low:+.3f} to {o.high:+.3f}), {o.chance:.0%} chance it helps; "
            f"{swings(o.name, o.shots) if o.shots else 'not hit'}"
        )
    lines += ["", "Advice: " + (f"change to {a.pick}" if a.pick else f"keep {a.current}")]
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
    return sessions[request["session"]], request["current"], candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", type=Path)
    parser.add_argument("--model", default="phase8_tier_f_train/best.pt", help="under runs/")
    args = parser.parse_args()
    request = load_yaml(args.request)
    if "clubs" in request:
        session, current, others = read_typed(args.request)
        candidates = {k: session.clubs[k] for k in others}
    else:
        session, current, candidates = exported(request)
    checkpoint = RUNS / args.model
    # Averages of another kind of club are no evidence here, and need no other calibration.
    slot = session.clubs[current].slot
    averaged = any(session.clubs[k].slot == slot for k in session.averages)
    advice = advise(
        session,
        current,
        candidates,
        Trained.load(checkpoint),
        Calibration.load(checkpoint, AVERAGES if averaged else ARTIFACT),
        load_catalogue(),
    )
    print(text(advice))


if __name__ == "__main__":
    main()
