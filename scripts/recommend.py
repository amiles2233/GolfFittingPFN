"""Advice on candidate clubs from one real session (src/golfpfn/recommend.py).

The request file, kept in git-ignored data/, names the session and the clubs to compare:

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
from golfpfn.ingest.schema import ClubRecord
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import Advice, Calibration, advise
from golfpfn.runs import RUNS
from golfpfn.sim.club import load_catalogue


def text(a: Advice) -> str:
    lines = [f"Current club: {a.current} ({a.shots} full swings)", ""]
    for o in sorted(a.options, key=lambda o: -o.expected):
        lines.append(
            f"  {o.name}: expected {o.expected:+.3f} strokes a shot "
            f"(80% range {o.low:+.3f} to {o.high:+.3f}), {o.chance:.0%} chance it helps; "
            f"hit {o.shots} times"
        )
    lines += ["", "Advice: " + (f"change to {a.pick}" if a.pick else f"keep {a.current}")]
    lines += [f"Warning: {w}" for w in a.warnings]
    lines += ["", "Chances are for golfers in the simulator, not yet checked on real club changes."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", type=Path)
    parser.add_argument("--model", default="phase8_tier_f_train/best.pt", help="under runs/")
    args = parser.parse_args()
    request = load_yaml(args.request)
    mapping = HistoryMapping.load(CONFIG_DIR / "ingest" / "shots_history.yaml")
    sessions = {s.session_id: s for s in read_sessions(request["notes"], mapping)}
    if request["session"] not in sessions:
        raise SystemExit(f"no session {request['session']!r}; known: {sorted(sessions)}")
    checkpoint = RUNS / args.model
    advice = advise(
        sessions[request["session"]],
        request["current"],
        {k: ClubRecord.model_validate(v) for k, v in request["candidates"].items()},
        Trained.load(checkpoint),
        Calibration.load(checkpoint),
        load_catalogue(),
    )
    print(text(advice))


if __name__ == "__main__":
    main()
