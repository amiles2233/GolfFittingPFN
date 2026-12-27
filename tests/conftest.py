from pathlib import Path

import pytest

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.sim.pipeline import Simulator


def benchmark(name: str) -> dict[str, dict[str, float]]:
    """A published table in SI units: column -> row -> value."""
    return {k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"{name}.yaml").items()}


@pytest.fixture(scope="session")
def sim() -> Simulator:
    return Simulator.load()


@pytest.fixture(scope="session")
def tour():
    return benchmark("trackman_tour_2023")


@pytest.fixture(scope="session")
def r22():
    return benchmark("r22_01_6iron")


@pytest.fixture(scope="session")
def r22_driver():
    return benchmark("r22_01_driver")


@pytest.fixture(scope="session")
def yang():
    return benchmark("yang_2024_7iron")


@pytest.fixture(scope="session")
def arccos():
    return benchmark("arccos_2026_drives")


@pytest.fixture(scope="session")
def task_generator():
    from golfpfn.tasks.generator import Generator

    return Generator.load(Path(__file__).parent / "fixtures" / "experiment_f.yaml")


@pytest.fixture(scope="session")
def classes_generator():
    """Tier F as Phases 4 to 7 had it: every reading on every shot, every spec known."""
    from golfpfn.tasks.generator import Generator

    return Generator.load(Path(__file__).parent / "fixtures" / "experiment_classes.yaml")
