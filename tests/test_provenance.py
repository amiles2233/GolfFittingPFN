"""The ground rules, enforced: no unsourced priors, no unregistered sources, no orphan rows."""

from pathlib import Path

import pytest

from golfpfn.config import Confidence, load_params, load_yaml
from golfpfn.provenance import (
    assumption_rows,
    registered_sources,
    source_ids_used,
    unsourced_distributions,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES_MD = ROOT / "docs" / "sources.md"
ASSUMPTIONS_MD = ROOT / "docs" / "assumptions.md"
CONFIG_FILES = sorted((ROOT / "configs").rglob("*.yaml"))


def test_sources_table_parses():
    sources = registered_sources(SOURCES_MD)
    assert sources["own-judgment"] == "N/A"
    assert len(sources) > 1


def test_there_are_config_files():
    assert CONFIG_FILES


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_has_no_unsourced_distributions(path):
    assert unsourced_distributions(load_yaml(path)) == []


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_source_ids_are_registered(path):
    unknown = source_ids_used(load_yaml(path)) - registered_sources(SOURCES_MD).keys()
    assert not unknown, f"source ids missing from docs/sources.md: {sorted(unknown)}"


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "configs" / "physics").glob("*.yaml")),
    ids=lambda p: p.name,
)
def test_physics_configs_validate_as_params(path):
    assert load_params(path)


def test_assumptions_ledger_is_consistent():
    sources = registered_sources(SOURCES_MD)
    rows = assumption_rows(ASSUMPTIONS_MD)
    assert rows

    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate assumption ids"

    for row in rows:
        assert row["source_ids"], f"{row['id']} names no source"
        unknown = set(row["source_ids"]) - sources.keys()
        assert not unknown, f"{row['id']} cites unregistered sources: {sorted(unknown)}"
        if row["source_ids"] == ["own-judgment"]:
            assert row["confidence"] is Confidence.GUESS, f"{row['id']} has no source"


def test_unsourced_distribution_is_detected():
    config = {"a": {"dist": "fixed", "value": 1.0}, "b": [{"dist": "normal", "source_id": "x"}]}
    assert unsourced_distributions(config) == ["a", "b[0]"]


def test_source_ids_are_collected_from_nested_configs():
    config = {"a": {"source_id": "x"}, "b": [{"c": {"source_id": "y"}}]}
    assert source_ids_used(config) == {"x", "y"}


def test_duplicate_source_ids_are_rejected(tmp_path):
    path = tmp_path / "sources.md"
    path.write_text("| `a` | VERIFIED | x |\n| `a` | TODO-verify | y |\n")
    with pytest.raises(ValueError, match="duplicate"):
        registered_sources(path)
