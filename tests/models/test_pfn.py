"""The PFN's heads and the symmetries its architecture promises."""

import re
from pathlib import Path

import pytest
import torch

from golfpfn.models.pfn.bars import Bars
from golfpfn.models.pfn.train import (
    FIELDS,
    SG,
    GainLoss,
    TaskStream,
    Trained,
    loss_fn,
    share_of_best,
    tasks,
    train,
)
from golfpfn.models.pfn.transformer import PFN, Featurizer, PFNConfig
from golfpfn.tasks.encoding import decode_context

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def bars():
    g = torch.Generator().manual_seed(0)
    return Bars.from_samples(torch.randn(20000, generator=g, dtype=torch.float64) * 3 + 1, 32)


def test_bars_density_integrates_to_one(bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    density = bars.log_prob(logits.expand(len(y), -1), y).exp()
    assert torch.trapezoid(density, y).item() == pytest.approx(1.0, abs=1e-4)


def test_bars_cdf_matches_density_and_mean(bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    density = bars.log_prob(logits.expand(len(y), -1), y).exp()
    cdf = torch.cumulative_trapezoid(density, y)
    for x in (-8.0, 0.3, bars.borders[5].item(), 12.0):
        j = int(torch.searchsorted(y, torch.tensor(x, dtype=torch.float64)))
        assert bars.cdf(logits, torch.tensor(x, dtype=torch.float64)).item() == pytest.approx(
            cdf[j - 1].item(), abs=1e-4
        )
    assert bars.mean(logits).item() == pytest.approx(
        torch.trapezoid(density * y, y).item(), abs=1e-3
    )


def test_bars_from_samples_recovers_a_histogram(bars):
    g = torch.Generator().manual_seed(3)
    samples = torch.randn(200000, generator=g, dtype=torch.float64) * 3 + 1
    p = bars.probs_from_samples(samples[None])[0]
    assert p.sum().item() == pytest.approx(1.0)
    assert torch.allclose(p, torch.full_like(p, 1 / 32), atol=0.004)


@pytest.fixture(scope="module")
def atom_bars():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(20000, generator=g, dtype=torch.float64) * 3 + 1
    x[:300] = 0.0  # 1.5% exactly zero, like topped shots' carry
    return Bars.from_samples(x, 32)


def test_bars_find_an_atom(atom_bars, bars):
    assert atom_bars.atom == 0.0 and atom_bars.n_bins == 31 and atom_bars.n_logits == 32
    assert bars.atom is None and bars.n_logits == 32


def test_bars_with_an_atom_integrate_to_one(atom_bars):
    logits = torch.randn(32, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    y = torch.linspace(-60, 60, 400001, dtype=torch.float64)
    y = y[y != 0]
    density = atom_bars.log_prob(logits.expand(len(y), -1), y).exp()
    mass = atom_bars.log_prob(logits, torch.tensor(0.0, dtype=torch.float64)).exp()
    assert mass.item() == pytest.approx(torch.softmax(logits, -1)[-1].item())
    assert (torch.trapezoid(density, y) + mass).item() == pytest.approx(1.0, abs=1e-4)
    mean = torch.trapezoid(density * y, y)  # the atom adds 0 * mass
    assert atom_bars.mean(logits).item() == pytest.approx(mean.item(), abs=1e-3)


def test_randomized_pit_is_uniform_with_an_atom(atom_bars):
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(32, generator=g, dtype=torch.float64)
    # Draw by inverting the CDF on a fine grid; uniforms inside the atom's jump give the atom.
    n = 100000
    grid = torch.linspace(-80, 80, 200001, dtype=torch.float64)
    grid = grid[grid != 0]
    cdf = atom_bars.cdf(logits, grid)
    zero = torch.tensor(0.0, dtype=torch.float64)
    low = atom_bars.cdf(logits, zero, torch.zeros(()))  # just below the atom
    high = atom_bars.cdf(logits, zero)
    u = torch.rand(n, generator=g, dtype=torch.float64)
    y = grid[torch.searchsorted(cdf, u).clamp(max=len(grid) - 1)]
    y = torch.where((u > low) & (u <= high), zero, y)
    pit = atom_bars.cdf(logits, y, torch.rand(n, generator=g, dtype=torch.float64))
    share = torch.histc(pit.float(), bins=10, min=0, max=1) / n
    assert torch.allclose(share, torch.full_like(share, 0.1), atol=0.01)


def tiny_batch(n=3, k=12, c=4, q=5, seed=0):
    from golfpfn.sim.measurement import CHANNELS
    from golfpfn.tasks.encoding import CONTEXT_FEATURES, QUERY_FEATURES

    g = torch.Generator().manual_seed(seed)
    context = torch.randn(n, k, len(CONTEXT_FEATURES), generator=g)
    flags = 3 * len(CHANNELS)
    context[..., -flags:] = (torch.rand(n, k, flags, generator=g) > 0.7).float()
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[0, 9:] = False
    query = torch.randn(n, c, len(QUERY_FEATURES), generator=g)
    targets = torch.randn(n, c, q, 5, generator=g)
    return context, mask, query, targets


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        m = PFN(PFNConfig(d_model=32, layers=2, heads=4, ff=64, bins=16))
    return m.eval()


def test_context_order_does_not_matter(model):
    context, mask, query, _ = tiny_batch()
    perm = torch.randperm(context.shape[1], generator=torch.Generator().manual_seed(4))
    perm = torch.cat([torch.tensor([0]), perm[perm != 0]])  # club A stays first
    a = model(context, mask, query)
    b = model(context[:, perm], mask[:, perm], query)
    assert torch.allclose(a, b, atol=1e-5)


def test_padded_rows_are_invisible(model):
    context, mask, query, _ = tiny_batch()
    a = model(context, mask, query)
    context[0, 9:] = 100.0
    assert torch.allclose(a, model(context, mask, query), atol=1e-5)


def test_candidates_do_not_see_each_other(model):
    context, mask, query, _ = tiny_batch()
    a = model(context, mask, query)
    b = model(context, mask, query[:, 1:2])
    assert torch.allclose(a[:, 1:2], b, atol=1e-5)


def test_a_tiny_model_learns_a_fixed_batch():
    context, mask, query, targets = tiny_batch(n=8)
    targets = targets + query[..., :1, None] * 0  # shapes only
    with torch.random.fork_rng():
        torch.manual_seed(0)
        m = PFN(PFNConfig(d_model=32, layers=2, heads=4, ff=64, bins=16))
    bars = [Bars.from_samples(targets[..., t], 16).to("cpu") for t in range(5)]
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = None
    for _ in range(150):
        loss = loss_fn(m(context, mask, query), targets, bars)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first - 0.3
    assert len(FIELDS) == 4


def test_unknown_and_missing_inputs_reach_the_network_as_zeros(task_generator):
    from golfpfn.tasks.encoding import CLUB_FEATURES, HIDEABLE, SPEC_FIELDS, decode_clubs

    b = task_generator.shard(0)
    f = Featurizer()
    f.fit(b.context, b.context_mask, b.query)
    x, q = f(b.context, b.context_mask, b.query)
    s, h = len(SPEC_FIELDS), len(HIDEABLE)
    d = decode_clubs(b.query)
    assert (q[..., s - h : s][~d["known"]] == 0).all()
    assert (q[..., s : s + h][~d["change_known"]] == 0).all()
    assert (q[:, 0, s : s + h] == 0).all()  # club A differs from itself by nothing
    mask = decode_context(b.context)["mask"]
    c = len(CLUB_FEATURES)
    values = x[..., c : c + mask.shape[-1]]
    assert (values[~mask] == 0).all() and values[mask].abs().mean() == pytest.approx(0.75, abs=0.25)


def test_networks_from_before_phase_8_still_run(classes_generator, tmp_path):
    """Their inputs are rebuilt exactly: specs, monitor class, readings, and what is present."""
    from golfpfn.models.pfn import layout1

    b = classes_generator.shard(0)
    table = layout1.reference_specs()
    context, query = layout1.convert(b.context, b.context_mask, b.query, table)
    d, s = decode_context(b.context), len(layout1.OLD_SPEC)  # they had no release year
    real = b.context_mask
    assert torch.equal(query, b.query[..., :s])
    assert torch.equal(context[..., :s], d["spec"][..., :s])
    assert torch.equal(
        context[..., s : s + 3].argmax(-1)[real], b.monitor[:, None].expand_as(real)[real]
    )
    assert torch.equal(context[..., s + 3 : s + 17], d["values"][..., :14])
    assert torch.equal(context[..., s + 17 :] > 0, d["mask"][..., :14])

    net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16, layout=1)).eval()
    Trained(net, [Bars.from_samples(b.targets[..., t], 16) for t in range(5)]).save(
        tmp_path / "old.pt", {}
    )
    saved = torch.load(tmp_path / "old.pt", weights_only=False)
    del saved["config"]["layout"]  # they did not record one
    torch.save(saved, tmp_path / "old.pt")
    trained = Trained.load(tmp_path / "old.pt")
    assert trained.model.cfg.layout == 1 and trained.logits(b[:4]).isfinite().all()


def test_phase_8_networks_still_run(task_generator, tmp_path):
    """Their inputs are today's without the release year and the place in the session, column for
    column, and a network saved in that layout loads and predicts."""
    from golfpfn.models.pfn import layout2
    from golfpfn.tasks.encoding import CONTEXT_FEATURES, DROPPED, QUERY_FEATURES

    b = task_generator.shard(0)
    context, query = layout2.convert(b.context, b.query)
    assert context.shape[-1] == 101 and query.shape[-1] == 41  # as the Phase 8 checkpoints hold
    later = ("order", "order_known", *DROPPED)
    kept = [f for f in CONTEXT_FEATURES if not f.endswith("_year") and f not in later]
    assert len(kept) == 101 and kept[:10] == [f"spec_{f}" for f in layout2_spec()]
    assert torch.equal(context[..., 0], b.context[..., 0])
    assert torch.equal(context[..., -1], b.context[..., CONTEXT_FEATURES.index(kept[-1])])
    assert torch.equal(query[..., -1], b.query[..., len(QUERY_FEATURES) - 1])

    net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16, layout=2)).eval()
    Trained(net, [Bars.from_samples(b.targets[..., t], 16) for t in range(5)]).save(
        tmp_path / "phase8.pt", {}
    )
    trained = Trained.load(tmp_path / "phase8.pt")
    assert trained.model.cfg.layout == 2 and trained.logits(b[:4]).isfinite().all()
    # What such a network was never told cannot change its answer.
    changed = b[:4]
    context = changed.context.clone()
    context[..., -4:] = 0.0
    assert torch.equal(
        trained.logits({"context": context, "context_mask": changed.context_mask,
                        "query": changed.query}),
        trained.logits(changed),
    )  # fmt: skip


def test_networks_that_cannot_be_told_of_deleted_shots_still_run(task_generator, tmp_path):
    """Layout 3, the simulator v2 to v4 networks': no columns for deleted shots."""
    from golfpfn.tasks.encoding import CONTEXT_FEATURES, DROPPED

    b = task_generator.shard(0)[:4]
    bars = [Bars.from_samples(b.targets[..., t], 16) for t in range(5)]
    said = b.context.clone()
    said[..., -len(DROPPED) :] = b.context_mask[..., None].to(said)
    told = {"context": said, "context_mask": b.context_mask, "query": b.query}
    for layout, listens in ((3, False), (4, True)):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            net = PFN(PFNConfig(d_model=32, layers=1, heads=4, ff=64, bins=16, layout=layout))
        assert net.featurizer.n_context == len(CONTEXT_FEATURES) - (0 if listens else len(DROPPED))
        Trained(net.eval(), bars).save(tmp_path / "net.pt", {})
        trained = Trained.load(tmp_path / "net.pt")
        assert trained.model.cfg.layout == layout
        assert torch.equal(trained.logits(told), trained.logits(b)) != listens


def layout2_spec() -> tuple[str, ...]:
    from golfpfn.tasks.encoding import SPEC_FIELDS

    return SPEC_FIELDS[:10]


def test_training_must_say_whether_irons_earn_distance(tmp_path):
    """An experiment silent about the credit would train for hours on the old scoring."""
    path = tmp_path / "silent.yaml"
    path.write_text((FIXTURES / "experiment_f.yaml").read_text())
    with pytest.raises(ValueError, match="iron_credit"):
        train(path)


def test_gain_loss_counts_only_differences_between_clubs(bars):
    g = torch.Generator().manual_seed(8)
    logits = torch.randn(6, 4, 5, 32, generator=g, dtype=torch.float64)
    true = bars.mean(logits[:, :, SG])
    gain = GainLoss.build(bars, true, 1.0)
    assert gain(logits, true).item() == pytest.approx(0.0, abs=1e-12)
    level = torch.randn(6, 1, generator=g, dtype=torch.float64)  # a better golfer, the same clubs
    assert gain(logits, true + level).item() == pytest.approx(0.0, abs=1e-12)
    same = logits[:, :1].expand_as(logits)  # says every club is alike
    assert gain(same, true).item() == pytest.approx(1.0)


def test_a_shard_cut_into_batches_is_the_same_tasks(tmp_path):
    raw = (FIXTURES / "experiment_f.yaml").read_text()
    path = tmp_path / "shards.yaml"
    path.write_text(re.sub(r"tasks_per_shard: \d+", "tasks_per_shard: 12", raw))
    stream = iter(TaskStream(path, 7, batch_tasks=4))
    cut = [next(stream) for _ in range(6)]
    whole = tasks(path, 7, 24)
    for f in FIELDS:
        assert torch.equal(torch.cat([b[f] for b in cut]), getattr(whole, f))
    with pytest.raises(ValueError, match="divide"):
        TaskStream(path, 7, batch_tasks=5)


def test_share_of_best_gain():
    true = torch.tensor([[1.0, 3.0, 2.0], [0.0, -1.0, -2.0], [0.0, 0.0, 2.0]])
    assert share_of_best(true, true) == pytest.approx(1.0)
    assert share_of_best(torch.tensor([[1.0, 0, 0]] * 3), true) == pytest.approx(0.0)  # club A
    assert share_of_best(torch.tensor([[0.0, 1, 0]] * 3), true) == pytest.approx(0.25)
