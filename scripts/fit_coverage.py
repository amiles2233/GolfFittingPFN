"""Measure what training sessions look like, for the check that warns of sessions outside them.

    uv run python scripts/fit_coverage.py configs/experiments/v2_tier_f_train.yaml           # print
    uv run python scripts/fit_coverage.py configs/experiments/v2_tier_f_train.yaml --write   # save

Draws sessions from the experiment's own training stream (its seed plus 3, so none is a training,
validation or prior-sample task) and writes coverage.json (golfpfn.coverage) with the calibrations
of the network of the same name.
"""

import argparse
import json
from pathlib import Path

from golfpfn.coverage import ARTIFACT, Coverage
from golfpfn.models.pfn.train import tasks
from golfpfn.recommend import of
from golfpfn.runs import RUNS
from golfpfn.tasks.generator import Experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--tasks", type=int, default=16384)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    seed = Experiment.load(args.experiment).seed + 3
    coverage = Coverage.fit(tasks(args.experiment, seed, args.tasks))
    print(json.dumps(coverage.ranges, indent=1))
    if args.write:
        path = of(RUNS / args.experiment.stem / "best.pt", ARTIFACT)
        path.parent.mkdir(exist_ok=True)
        coverage.save(path)
        print(f"written to {path}")


if __name__ == "__main__":
    main()
