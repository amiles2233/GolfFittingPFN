"""Prior shift: the simulator run on deliberately changed configs.

A shift is configs/shifts/<name>.yaml: a description, its provenance, and a list of edits, each
`{file, path, op, value}`. `path` is dot-separated keys into the YAML file, where `*` matches every
key at that level. Ops:
- add, mul: change a number;
- add_sd: a parameter's mean moves by `value` times its own sd;
- mul_sd: a parameter's sd is multiplied by `value`.

The edits are applied to a temporary copy of the config directory, which the simulator reads once
when it is built. The PFN is not retrained: a shift asks how its predictions degrade when the world
differs from its prior.
"""

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from golfpfn.config import CONFIG_DIR, load_yaml

SHIFT_DIR = CONFIG_DIR / "shifts"


def shift_names(directory: Path = SHIFT_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))


def _targets(node: Any, keys: list[str]) -> Iterator[tuple[Any, str]]:
    """(container, key) pairs the path reaches."""
    head, rest = keys[0], keys[1:]
    if not isinstance(node, dict):
        raise KeyError(f"cannot index {type(node).__name__} with {head!r}")
    names = list(node) if head == "*" else [head]
    for name in names:
        if name not in node:
            raise KeyError(name)
        if rest:
            yield from _targets(node[name], rest)
        else:
            yield node, name


def apply_edit(data: dict, edit: dict) -> int:
    """Apply one edit in place; return how many values it changed."""
    op, value = edit["op"], float(edit["value"])
    count = 0
    for parent, key in _targets(data, edit["path"].split(".")):
        node = parent[key]
        if op in ("add", "mul"):
            if not isinstance(node, (int, float)):
                raise TypeError(f"{edit['path']}: {op} needs a number, found {node!r}")
            parent[key] = node + value if op == "add" else node * value
        elif op == "add_sd":
            node["mean"] = node["mean"] + value * node["sd"]
        elif op == "mul_sd":
            node["sd"] = node["sd"] * value
        else:
            raise ValueError(f"unknown op {op!r}")
        count += 1
    return count


def load_shift(name: str, directory: Path = SHIFT_DIR) -> dict:
    shift = load_yaml(directory / f"{name}.yaml")
    for key in ("description", "source_id", "confidence", "edits"):
        if key not in shift:
            raise ValueError(f"shift {name}: missing {key!r}")
    return shift


@contextmanager
def shifted_configs(name: str, config_dir: Path = CONFIG_DIR) -> Iterator[Path]:
    """A temporary copy of config_dir with the shift's edits applied."""
    shift = load_shift(name, config_dir / "shifts")
    with tempfile.TemporaryDirectory(prefix=f"golfpfn-shift-{name}-") as tmp:
        out = Path(tmp) / "configs"
        shutil.copytree(config_dir, out)
        for edit in shift["edits"]:
            path = out / edit["file"]
            data = load_yaml(path)
            if apply_edit(data, edit) == 0:
                raise ValueError(f"shift {name}: {edit['path']} matched nothing in {edit['file']}")
            path.write_text(yaml.safe_dump(data, sort_keys=False))
        yield out
