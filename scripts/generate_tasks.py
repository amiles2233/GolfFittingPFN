"""Generate the shards of an experiment into runs/<experiment>-seed<seed>/tasks/.

uv run python scripts/generate_tasks.py configs/experiments/phase2_smoke.yaml --workers 8
"""

import argparse
import os
from pathlib import Path

from golfpfn.tasks.run import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--shards", type=int, help="override the experiment's shard count")
    parser.add_argument("--shift", help="a prior shift from configs/shifts/")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run, rate = generate(
        args.experiment, args.workers, args.shards, overwrite=args.overwrite, shift=args.shift
    )
    print(f"{rate:.0f} tasks/s with {args.workers} workers; written to {run}")


if __name__ == "__main__":
    main()
