"""Fit the Tier S reference model to an experiment's tasks, for simulation-based calibration.

Generates the experiment's tasks (Tier S), fits every task with NUTS in worker processes of four
chains each, and saves the per-task results to runs/<name>/reference.pt. phase3_gate.py reads them.

uv run python scripts/fit_reference.py configs/experiments/phase3_sbc.yaml --workers 3
"""

import argparse
import time
from pathlib import Path

import torch

from golfpfn.models.bayes.run import run_reference, stack
from golfpfn.runs import start_run
from golfpfn.tasks.generator import Generator
from golfpfn.tasks.schema import TaskBatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--workers", type=int, default=3, help="processes of 4 chains each")
    parser.add_argument("--limit", type=int, help="fit only the first tasks")
    parser.add_argument("--name", help="run name; default the experiment's")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    generator = Generator.load(args.experiment)
    exp = generator.experiment
    info = {"kind": "reference", "experiment": str(args.experiment), "seed": exp.seed,
            "workers": args.workers, "limit": args.limit}  # fmt: skip
    run = start_run(args.name or f"{args.experiment.stem}-seed{exp.seed}", info, args.overwrite)
    batch = TaskBatch.cat([generator.shard(s) for s in range(exp.shards)])
    tasks = run / "tasks.pt"
    batch.save(tasks)

    t0 = time.perf_counter()
    results = run_reference(tasks, args.experiment, args.workers, args.limit)
    wall = time.perf_counter() - t0
    torch.save({"results": stack(results), "wall_s": wall}, run / "reference.pt")
    print(f"{len(results)} tasks in {wall:.0f} s with {args.workers} workers; written to {run}")


if __name__ == "__main__":
    main()
