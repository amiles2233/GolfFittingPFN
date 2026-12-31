"""Train a PFN on tasks drawn fresh from a tier's prior.

Three independent task streams come from one experiment config: training shards (seed), validation
tasks (seed + 1) and a prior sample (seed + 2) that fixes the bin borders of each target and the
input standardization. Training shards are generated in worker processes, one shard (one batch) at
a time, worker w taking shards w, w + workers, ...; the DataLoader returns them in that order, so
the data a run sees is determined by the config. MPS arithmetic is not bit-reproducible.

With `batch_tasks: n`, a shard is cut into batches of n tasks. Its tasks are drawn independently and
shuffled, so the batches are as good as separate shards, and large shards are several times faster
to simulate on Tier F.

Loss: mean negative log density of the true outcomes of every query shot under the predicted
distribution for its candidate (`Bars`), averaged over targets.

With `gain_loss: w`, w times a second term is added (`GainLoss`): the squared error of the
differences in expected strokes gained between a golfer's candidates, against the simulator's own
expectations from the experiment's `truth_shots`. Single shots say little about which club is
better, because their scatter is some ten times the difference; this says it directly. The tasks
are the same with or without it. The share of the best possible gain that the network's picks
reach on validation sessions with every candidate hit is then logged too: it goes on improving when
the density loss has all but stopped (docs/several_clubs.md).

`no_context: true` trains the no-context baseline: the same network with the shots hidden, so it
predicts from the candidate's and club A's specs alone, a prior predictive given the clubs.
"""

import dataclasses
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from golfpfn.config import CONFIG_DIR, load_yaml
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.transformer import PFN, PFNConfig
from golfpfn.runs import start_run
from golfpfn.tasks.generator import SESSIONS, Experiment, Generator, Tier
from golfpfn.tasks.schema import TARGETS, TaskBatch

FIELDS = ("context", "context_mask", "query", "targets")
SG = TARGETS.index("sg")


def _generator(experiment: Path, seed: int) -> Generator:
    exp = dataclasses.replace(Experiment.load(experiment), seed=seed)
    return Generator.build(exp, Tier.load(exp.tier))


def tasks(experiment: Path, seed: int, n: int) -> TaskBatch:
    """At least n tasks from shards 0, 1, ... of the stream `seed`."""
    gen = _generator(experiment, seed)
    per = gen.experiment.tasks_per_shard
    return TaskBatch.cat([gen.shard(s) for s in range(math.ceil(n / per))])


class TaskStream(IterableDataset):
    def __init__(self, experiment: Path, seed: int, batch_tasks: int | None = None) -> None:
        self.experiment, self.seed = experiment, seed
        per = Experiment.load(experiment).tasks_per_shard
        self.batch_tasks = batch_tasks or per
        if per % self.batch_tasks:
            raise ValueError(f"{experiment}: batch_tasks must divide tasks_per_shard, {per}")
        self.batches = per // self.batch_tasks  # per shard

    def __iter__(self):
        info = get_worker_info()
        w, n = (info.id, info.num_workers) if info is not None else (0, 1)
        torch.set_num_threads(1)
        gen = _generator(self.experiment, self.seed)
        shard = w
        while True:
            b = gen.shard(shard)
            fields = FIELDS if b.true_sg is None else (*FIELDS, "true_sg")
            for i in range(0, b.n, self.batch_tasks):
                yield {f: getattr(b, f)[i : i + self.batch_tasks].clone() for f in fields}
            shard += n


@dataclasses.dataclass(frozen=True)
class Trained:
    model: PFN
    bars: list[Bars]  # one per target, on the model's device
    path: Path | None = None  # the checkpoint it was loaded from

    def logits(self, batch: dict | TaskBatch, chunk: int = 512) -> torch.Tensor:
        """Logits (n, c, targets, bins) for a batch, evaluated in chunks."""
        get = (lambda f: batch[f]) if isinstance(batch, dict) else (lambda f: getattr(batch, f))
        device = next(self.model.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, get("context").shape[0], chunk):
                part = [get(f)[i : i + chunk] for f in FIELDS[:3]]
                part = [part[0].float(), part[1], part[2].float()]
                part = [x.to(device) for x in part]
                out.append(self.model(*part).cpu())
        return torch.cat(out)

    def nll(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Negative log density (n, c, q, targets) of each query shot's outcomes."""
        cols = []
        for t, bars in enumerate(self.bars):
            b = bars.to("cpu", torch.float64)
            cols.append(-b.log_prob(logits[:, :, None, t].double(), targets[..., t].double()))
        return torch.stack(cols, -1)

    def save(self, path: Path, extra: dict) -> None:
        torch.save({"state": self.model.state_dict(), "config": self.model.config(),
                    "borders": [b.borders.cpu() for b in self.bars],
                    "atoms": [b.atom for b in self.bars], **extra}, path)  # fmt: skip

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "Trained":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model = PFN(PFNConfig(**({"layout": 1} | saved["config"])))
        model.load_state_dict(saved["state"])
        model.to(device).eval()
        atoms = saved.get("atoms", [None] * len(saved["borders"]))
        bars = [Bars(b, a).to(device) for b, a in zip(saved["borders"], atoms, strict=True)]
        return cls(model, bars, Path(path))


def loss_fn(logits: torch.Tensor, targets: torch.Tensor, bars: list[Bars]) -> torch.Tensor:
    total = 0.0
    for t, b in enumerate(bars):
        total = total - b.log_prob(logits[:, :, None, t], targets[..., t]).mean()
    return total / len(bars)


@dataclasses.dataclass(frozen=True)
class GainLoss:
    """Mean squared error of expected strokes gained (n, c), each golfer's candidates taken from
    their own average so that only differences between clubs count, in units of `scale`, the typical
    size of a true difference. The network's expectation is the mean of its
    distribution (`Bars.mean`)."""

    bars: Bars
    scale: float
    weight: float

    @staticmethod
    def centred(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(1, keepdim=True)

    @classmethod
    def build(cls, bars: Bars, true_sg: torch.Tensor, weight: float) -> "GainLoss":
        return cls(bars, float(cls.centred(true_sg).square().mean().sqrt()), weight)

    def __call__(self, logits: torch.Tensor, true_sg: torch.Tensor) -> torch.Tensor:
        """Unweighted, so 1 is what predicting no difference scores."""
        mean = self.bars.mean(logits[:, :, SG])
        return ((self.centred(mean) - self.centred(true_sg)) / self.scale).square().mean()


def share_of_best(predicted: torch.Tensor, true_sg: torch.Tensor) -> float:
    """Share of the best possible gain over club A from picking the highest predicted strokes
    gained; both (n, c), club A first."""
    gain = (true_sg - true_sg[:, :1]).double()
    got = gain.gather(1, predicted.argmax(1, keepdim=True).to(gain.device))
    return float(got.sum() / gain.max(1).values.sum())


def train(experiment: Path, name: str | None = None, overwrite: bool = False) -> Path:
    exp = Experiment.load(experiment)
    if exp.iron_credit is None and set(exp.slots) - {"driver"}:
        raise ValueError(f"{experiment}: set iron_credit, whether irons earn strokes for distance")
    settings = dict(exp.training or {})
    model_cfg = PFNConfig(**load_yaml(CONFIG_DIR / "model" / f"{settings['model']}.yaml"))
    device = torch.device(settings.get("device", "mps"))
    no_context = bool(settings.get("no_context", False))
    gain_weight = float(settings.get("gain_loss", 0.0))
    if gain_weight and not exp.truth_shots:
        raise ValueError(f"{experiment}: gain_loss needs truth_shots, to know the true differences")
    run = start_run(name or experiment.stem, {"kind": "pfn", "experiment": str(experiment),
                    "seed": exp.seed, "training": settings}, overwrite)  # fmt: skip

    t0 = time.perf_counter()
    sample = tasks(experiment, exp.seed + 2, int(settings["prior_sample_tasks"]))
    bars_cpu = [
        Bars.from_samples(sample.targets[..., t], model_cfg.bins) for t in range(len(TARGETS))
    ]
    valid = tasks(experiment, exp.seed + 1, int(settings["validation_tasks"]))
    valid.save(run / "validation.pt")
    with torch.random.fork_rng():  # weight init uses torch's default generator; seed it here
        torch.manual_seed(int(settings.get("init_seed", 0)))
        model = PFN(model_cfg)
    model.featurizer.fit(sample.context, sample.context_mask, sample.query)
    model.float().to(device)
    bars = [b.to(device) for b in bars_cpu]
    trained = Trained(model, bars)
    gain = GainLoss.build(bars[SG], sample.true_sg, gain_weight) if gain_weight else None
    print(f"prior sample and validation set: {time.perf_counter() - t0:.0f} s")

    steps, warmup = int(settings["steps"]), int(settings["warmup"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(settings["lr"]),
                            weight_decay=float(settings.get("weight_decay", 0.01)))  # fmt: skip

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    stream = TaskStream(experiment, exp.seed, settings.get("batch_tasks"))
    # Two shards ahead per worker, or a worker would sit idle until its shard was nearly used up.
    loader = DataLoader(stream, batch_size=None,
                        num_workers=int(settings["workers"]),
                        prefetch_factor=max(4, 2 * stream.batches),
                        persistent_workers=True, multiprocessing_context="spawn")  # fmt: skip
    log = (run / "metrics.jsonl").open("w")
    running, best = None, float("inf")
    t_start = time.perf_counter()
    model.train()
    for step, batch in enumerate(loader):
        if step >= steps:
            break
        context = batch["context"].float().to(device)
        mask = batch["context_mask"].to(device)
        if no_context:
            mask = torch.zeros_like(mask)
        logits = model(context, mask, batch["query"].float().to(device))
        loss = loss_fn(logits, batch["targets"].float().to(device), bars)
        if gain is not None:
            loss = loss + gain.weight * gain(logits, batch["true_sg"].float().to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings.get("clip", 1.0)))
        opt.step()
        sched.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (step + 1) % int(settings["eval_every"]) == 0 or step + 1 == steps:
            model.eval()
            v = {f: getattr(valid, f) for f in FIELDS}
            if no_context:
                v["context_mask"] = torch.zeros_like(v["context_mask"])
            logits_v = trained.logits(v)
            per_target = trained.nll(logits_v, valid.targets).mean((0, 1, 2))
            unchanged = trained.nll(logits_v[:, :1].expand_as(logits_v), valid.targets)
            record = {
                "step": step + 1,
                "seconds": round(time.perf_counter() - t_start, 1),
                "lr": sched.get_last_lr()[0],
                "train_loss": running,
                "valid_nll": per_target.mean().item(),
                "valid_nll_by_target": dict(zip(TARGETS, per_target.tolist(), strict=True)),
                "valid_club_a_unchanged_candidates": unchanged[:, 1:].mean().item(),
                "valid_nll_candidates": trained.nll(logits_v, valid.targets)[:, 1:].mean().item(),
            }
            objective = record["valid_nll"]
            if gain is not None:
                record["valid_gain_loss"] = float(
                    gain(logits_v.to(device), valid.true_sg.float().to(device))
                )
                objective += gain.weight * record["valid_gain_loss"]
                several = valid.session == SESSIONS.index("candidates")
                if several.any():
                    record["valid_share_of_best"] = share_of_best(
                        bars_cpu[SG].mean(logits_v[several][:, :, SG]), valid.true_sg[several]
                    )
            log.write(json.dumps(record) + "\n")
            log.flush()
            picks = record.get("valid_share_of_best")
            print(f"step {step + 1:6d}  train {running:.4f}  valid {record['valid_nll']:.4f}  "
                  + (f"picks {picks:.1%}  " if picks is not None else "")
                  + f"{record['seconds']:.0f} s", flush=True)  # fmt: skip
            every = int(settings.get("checkpoint_every", 0))
            if every and (step + 1) % every == 0:
                trained.save(run / f"step{step + 1:06d}.pt", {"step": step + 1})
            if objective < best:
                best = objective
                trained.save(run / "best.pt", {"step": step + 1, "valid_nll": record["valid_nll"]})
            model.train()
    trained.save(run / "last.pt", {"step": steps})
    log.close()
    return run
