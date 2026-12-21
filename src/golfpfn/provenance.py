"""Checks that tie configs and the assumptions ledger to the bibliography in docs/sources.md."""

import re
from pathlib import Path
from typing import Any

from golfpfn.config import Confidence

SOURCE_STATUSES = ("VERIFIED", "TODO-verify", "N/A")

_SOURCE_ROW = re.compile(
    r"^\|\s*`([a-z0-9][a-z0-9-]*)`\s*\|\s*(" + "|".join(SOURCE_STATUSES) + r")\s*\|", re.M
)
_ASSUMPTION_ROW = re.compile(r"^\|\s*(A-\d{3})\s*\|(.+)\|\s*$", re.M)
_BACKTICKED = re.compile(r"`([^`]+)`")


def registered_sources(sources_md: Path) -> dict[str, str]:
    """Map source id -> status, read from the table in docs/sources.md."""
    rows = _SOURCE_ROW.findall(sources_md.read_text())
    ids = [source_id for source_id, _ in rows]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate source ids in {sources_md}: {sorted(duplicates)}")
    return dict(rows)


def assumption_rows(assumptions_md: Path) -> list[dict[str, Any]]:
    """Parse the ledger table: id, statement, source ids, confidence, used-in."""
    rows = []
    for assumption_id, rest in _ASSUMPTION_ROW.findall(assumptions_md.read_text()):
        cells = [c.strip() for c in rest.split("|")]
        if len(cells) != 4:
            raise ValueError(f"{assumption_id}: expected 5 columns, got {len(cells) + 1}")
        statement, source, confidence, used_in = cells
        rows.append(
            {
                "id": assumption_id,
                "statement": statement,
                "source_ids": _BACKTICKED.findall(source),
                "confidence": Confidence(confidence),
                "used_in": used_in,
            }
        )
    return rows


def unsourced_distributions(node: Any, path: str = "") -> list[str]:
    """Paths of mappings that declare a `dist` or a `values` column without its provenance."""
    found = []
    if isinstance(node, dict):
        if node.keys() & {"dist", "values"} and not {"source_id", "confidence"} <= node.keys():
            found.append(path or "<root>")
        for key, value in node.items():
            found += unsourced_distributions(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found += unsourced_distributions(value, f"{path}[{i}]")
    return found


def source_ids_used(node: Any) -> set[str]:
    """Every `source_id` value anywhere in a loaded config."""
    used: set[str] = set()
    if isinstance(node, dict):
        if isinstance(node.get("source_id"), str):
            used.add(node["source_id"])
        for value in node.values():
            used |= source_ids_used(value)
    elif isinstance(node, list):
        for value in node:
            used |= source_ids_used(value)
    return used
