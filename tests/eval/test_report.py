"""The Phase 5 evaluation runs end to end on a small set with an untrained network."""

import dataclasses

import torch

from golfpfn.eval.report import evaluate, write_report
from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import Trained
from golfpfn.models.pfn.transformer import PFN, PFNConfig
from golfpfn.tasks.schema import TARGETS


def test_evaluate_and_report(task_generator, tmp_path):
    exp = dataclasses.replace(task_generator.experiment, truth_shots=256, tasks_per_shard=48)
    batch = dataclasses.replace(task_generator, experiment=exp).shard(1)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16))
    net.featurizer.fit(batch.context, batch.context_mask, batch.query)
    bars = [Bars.from_samples(batch.targets[..., t], 16) for t in range(len(TARGETS))]
    model = Trained(net.eval(), bars)
    metrics = evaluate(model, model, batch, list(exp.slots))
    assert set(metrics["scores"]) == {"PFN", "club A unchanged", "no context"}
    r = metrics["regret"]["all"]["keep club A"]
    assert r["gain"] == 0.0 and r["keeps_a"] == 1.0 and r["mean"] >= 0
    assert abs(r["mean"] - r["oracle_gain"]) < 1e-12  # keeping club A forgoes the best gain
    for rule in metrics["regret"]["all"].values():
        assert rule["mean"] >= 0
    write_report(metrics, tmp_path, "test", [])
    assert (tmp_path / "report.md").read_text().startswith("# test")
    assert (tmp_path / "pit.png").exists()
