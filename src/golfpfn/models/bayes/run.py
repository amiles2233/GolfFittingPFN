"""Fit the Tier S reference model to every task of an experiment, for simulation-based calibration.

For each task the run keeps convergence diagnostics, timings, posterior means and sds of the
golfer latents, and three kinds of rank of the truth among `rank_draws` thinned posterior draws:

- each golfer latent (`sim/tier_s.latent_names`);
- each candidate club's golfer averages (carry, total, lateral, total lateral over the reference
  shots) and expected strokes gained, simulated for every draw exactly as the generator simulates
  them for the true golfer; with independent simulation noise in both, the truth and the draws are
  still exchangeable, so the ranks are uniform if the posterior is right;
- each query shot's targets against the pooled posterior predictive (a PIT value).

Tasks are spread over worker processes by their number of context shots, because the model is
compiled once per shot count.
"""

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from golfpfn.rng import make_generator
from golfpfn.tasks.generator import Generator
from golfpfn.tasks.schema import TaskBatch

_STATE: dict = {}


def _init(experiment: str, tasks: str) -> None:
    torch.set_num_threads(1)
    from golfpfn.models.bayes.tier_s import ReferenceModel

    generator = Generator.load(Path(experiment))
    _STATE.update(
        generator=generator,
        model=ReferenceModel.for_generator(generator),
        batch=TaskBatch.load(Path(tasks)),
    )


def _seed(seed: int, purpose: int, task: int) -> int:
    g = make_generator(seed, purpose, task)
    return int(torch.randint(2**31 - 1, (1,), generator=g))


def fit_task(i: int) -> dict:
    from golfpfn.models.bayes.tier_s import TaskInputs, diagnostics, latent_draws, predictive

    gen, model, batch = _STATE["generator"], _STATE["model"], _STATE["batch"]
    exp = gen.experiment
    settings = exp.reference or {}
    task = TaskInputs.from_context(batch.context[i], batch.context_mask[i])
    t0 = time.perf_counter()
    model.compiled(task.k)
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    trace = model.sample(
        task,
        seed=_seed(exp.seed, 1, i),
        draws=settings.get("draws", 500),
        tune=settings.get("tune", 500),
        chains=settings.get("chains", 4),
        adaptation=settings.get("adaptation", "low_rank"),
        **settings.get("sampler", {}),
    )
    sample_s = time.perf_counter() - t0
    latent = latent_draws(trace)
    n_rank = settings.get("rank_draws", 99)
    thin = latent[torch.linspace(0, len(latent) - 1, n_rank).round().long()]

    t0 = time.perf_counter()
    pred = predictive(gen, thin, batch.query[i], make_generator(exp.seed, 2, i))
    predictive_s = time.perf_counter() - t0
    truth = batch.targets[i].permute(0, 2, 1)  # (c, TARGETS, q)
    c, n_targets, q = truth.shape
    pooled = pred["targets"].permute(1, 3, 0, 2).reshape(c, n_targets, 1, -1)  # (c, T, 1, L q)
    return {
        "task": i,
        "k": task.k,
        "slot": task.slot,
        "compile_s": compile_s,
        "sample_s": sample_s,
        "predictive_s": predictive_s,
        **diagnostics(trace),
        "latent_rank": (thin < batch.latent[i]).sum(0),
        "latent_thin": thin,  # for predictive comparisons later (phase4_gate.py)
        "latent_mean": latent.mean(0),
        "latent_sd": latent.std(0),
        "mean_rank": (pred["reference_mean"] < batch.reference_mean[i]).sum(0),
        "esg_rank": (pred["expected_sg"] < batch.expected_sg[i]).sum(0),
        "esg_mean": pred["expected_sg"].mean(0),
        "esg_sd": pred["expected_sg"].std(0),
        "reference_mean_mean": pred["reference_mean"].mean(0),
        "pit": (pooled < truth[..., None]).double().mean(-1),  # (c, TARGETS, q)
    }


def run_reference(tasks: Path, experiment: Path, workers: int, limit: int | None = None):
    """Fit every task in `tasks` (a saved TaskBatch); return the per-task results."""
    batch = TaskBatch.load(tasks)
    n = batch.n if limit is None else min(limit, batch.n)
    k = batch.context_mask[:n].sum(1)
    # Workers take whole shot counts, so each compiles only its own models.
    counts = sorted(set(k.tolist()))
    owner = {count: j % workers for j, count in enumerate(counts)}
    jobs = [[i for i in range(n) if owner[int(k[i])] == w] for w in range(workers)]
    context = mp.get_context("spawn")
    with context.Pool(workers, initializer=_init, initargs=(str(experiment), str(tasks))) as pool:
        parts = pool.map(_fit_many, jobs)
    results = sorted((r for part in parts for r in part), key=lambda r: r["task"])
    return results


def _fit_many(indices: list[int]) -> list[dict]:
    return [fit_task(i) for i in indices]


def stack(results: list[dict]) -> dict:
    """Per-task results as arrays keyed by field."""
    out = {}
    for key in results[0]:
        values = [r[key] for r in results]
        out[key] = (
            torch.stack(values).numpy() if isinstance(values[0], torch.Tensor) else np.array(values)
        )
    return out
