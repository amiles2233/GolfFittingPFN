"""TabPFN and CatBoost stay optional: golfpfn never imports them, no core dependency adds them."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL = {"tabpfn", "tabpfn_client", "catboost"}


def imported_modules(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_core_code_never_imports_comparison_models():
    offenders = {
        str(p.relative_to(ROOT)): sorted(imported_modules(p) & OPTIONAL)
        for p in sorted((ROOT / "src" / "golfpfn").rglob("*.py"))
        if imported_modules(p) & OPTIONAL
    }
    assert not offenders


def test_comparison_models_are_only_in_optional_groups():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    core = " ".join(project["project"]["dependencies"]).lower()
    assert "tabpfn" not in core and "catboost" not in core
    groups = project["dependency-groups"]
    assert any("tabpfn==" in d for d in groups["tabpfn"])
    assert any("tabpfn-client==" in d for d in groups["tabpfn-client"])
    assert any("catboost==" in d for d in groups["boosting"])
