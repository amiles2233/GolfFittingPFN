"""Session summaries for table models: each club's shots stay in that club's columns."""

import dataclasses
from pathlib import Path

import pytest
import torch

from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.encoding import HIDEABLE, decode_clubs, decode_context
from golfpfn.tasks.generator import SESSIONS, Generator
from golfpfn.tasks.summary import SUMMARY_FEATURES, summarize

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture(scope="module")
def batch():
    return Generator.load(FIXTURES / "experiment_sessions.yaml").shard(0)


@pytest.fixture(scope="module")
def table(batch):
    return summarize(batch)


def col(table, name):
    return table[..., SUMMARY_FEATURES.index(name)]


def block(table, prefix, names):
    return torch.stack([col(table, f"{prefix}_{f}") for f in names], -1)


def by_hand(batch, i, club):
    """Mean and sd of each reading over one club's shots, shot by shot."""
    d = decode_context(batch.context[i])
    keep = batch.context_mask[i] & (d["club"] == club)
    mean, sd = [], []
    for c in range(len(CHANNELS)):
        v = d["values"][keep & d["mask"][:, c], c]
        mean.append(v.mean() if len(v) else torch.tensor(torch.nan))
        sd.append(v.std() if len(v) > 1 else torch.tensor(torch.nan))
    return int(keep.sum()), torch.stack(mean).double(), torch.stack(sd).double()


def same(a, b):
    torch.testing.assert_close(a, b, equal_nan=True, rtol=1e-7, atol=1e-8)


def test_shape_and_names(batch, table):
    assert table.shape == (*batch.query.shape[:2], len(SUMMARY_FEATURES))
    assert len(set(SUMMARY_FEATURES)) == len(SUMMARY_FEATURES)


def test_each_candidate_gets_its_own_shots(batch, table):
    q = decode_clubs(batch.query)
    hit_any = False
    for i in range(batch.n):
        n_a, mean_a, sd_a = by_hand(batch, i, 0)
        for j in range(batch.query.shape[1]):
            row = table[i, j]
            assert int(col(row, "a_shots")) == n_a
            same(block(row, "a_mean", CHANNELS), mean_a)
            same(block(row, "a_sd", CHANNELS), sd_a)
            club = int(q["club"][i, j])
            if club < 0:
                assert col(row, "cand_shots") == 0
                assert block(row, "cand_mean", CHANNELS).isnan().all()
                continue
            hit_any |= club > 0
            n, mean, sd = by_hand(batch, i, club)
            assert int(col(row, "cand_shots")) == n
            same(block(row, "cand_mean", CHANNELS), mean)
            same(block(row, "cand_sd", CHANNELS), sd)
            same(block(row, "cand_minus_a", CHANNELS), mean - mean_a)
    assert hit_any


def test_other_club_is_the_second_or_probe_club(batch, table):
    for i in range(batch.n):
        row, name = table[i, 1], SESSIONS[int(batch.session[i])]
        if name not in ("second", "probe"):
            assert col(row, "other_shots") == 0
            assert block(row, "other_minus_a", CHANNELS).isnan().all()
            continue
        d = decode_context(batch.context[i])
        at = int((batch.context_mask[i] & (d["club"] > 0)).long().argmax())
        n, mean, _ = by_hand(batch, i, int(d["club"][at]))
        assert int(col(row, "other_shots")) == n > 0
        same(block(row, "other_minus_a", CHANNELS), mean - by_hand(batch, i, 0)[1])
        change = torch.where(d["change_known"][at], d["change"][at], torch.nan)
        same(block(row, "other_change", HIDEABLE), change)


def test_shot_order_and_hidden_rows_do_not_matter(batch, table):
    order = torch.randperm(batch.context.shape[1], generator=torch.Generator().manual_seed(0))
    noisy = torch.where(batch.context_mask[..., None], batch.context, 7.0)
    moved = dataclasses.replace(
        batch, context=noisy[:, order], context_mask=batch.context_mask[:, order]
    )
    same(summarize(moved), table)
