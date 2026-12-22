"""Generate an experiment's shards in parallel into a run directory."""

import multiprocessing as mp
import time
from pathlib import Path

import torch

from golfpfn.runs import file_hash, start_run
from golfpfn.sim.surrogate import WEIGHTS, physics_hash
from golfpfn.tasks.generator import Generator

_GENERATOR: Generator | None = None


def _init(experiment: str, shift: str | None) -> None:
    global _GENERATOR
    torch.set_num_threads(1)
    _GENERATOR = Generator.load(Path(experiment), shift=shift)


def _shard(args: tuple[int, str]) -> tuple[int, float]:
    shard, out = args
    assert _GENERATOR is not None
    t0 = time.perf_counter()
    _GENERATOR.shard(shard).save(Path(out) / f"shard_{shard:05d}.pt")
    return shard, time.perf_counter() - t0


def generate(
    experiment: Path,
    workers: int,
    shards: int | None = None,
    name: str | None = None,
    overwrite: bool = False,
    shift: str | None = None,
) -> tuple[Path, float]:
    """Write every shard; return the run directory and tasks per second of wall time.

    Each worker runs one thread. Shards are independent, so the output does not depend on the
    number of workers. With `shift`, the simulator runs on configs changed by
    configs/shifts/<shift>.yaml (eval/shift.py).
    """
    exp = Generator.load(experiment).experiment
    shards = shards or exp.shards
    info = {
        "kind": "tasks",
        "experiment": str(experiment),
        "seed": exp.seed,
        "shards": shards,
        "tasks_per_shard": exp.tasks_per_shard,
        "shift": shift,
        "physics_hash": physics_hash(),
        "surrogate_hash": file_hash(WEIGHTS) if WEIGHTS.exists() else None,
    }
    default = f"{experiment.stem}-seed{exp.seed}" + (f"-{shift}" if shift else "")
    run = start_run(name or default, info, overwrite=overwrite)
    out = run / "tasks"
    out.mkdir()
    t0 = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(workers, initializer=_init, initargs=(str(experiment), shift)) as pool:
        list(pool.imap_unordered(_shard, [(s, str(out)) for s in range(shards)]))
    return run, shards * exp.tasks_per_shard / (time.perf_counter() - t0)


def load_run(run: Path, tasks: int | None = None):
    """A run's tasks in shard order; with `tasks`, only the shards holding the first that many."""
    from golfpfn.tasks.schema import TaskBatch

    batches, n = [], 0
    for p in sorted((run / "tasks").glob("shard_*.pt")):
        if tasks is not None and n >= tasks:
            break
        batches.append(TaskBatch.load(p))
        n += batches[-1].n
    return TaskBatch.cat(batches)
