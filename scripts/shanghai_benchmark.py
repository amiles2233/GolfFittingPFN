"""Average launch and carry of the 33 Shanghai golfers we may tune on, by sex and club.

Writes configs/benchmarks/shanghai_tune.yaml, which scripts/calibrate_physics.py fits flight to, so
that the fit runs without the git-ignored data and cannot see the 16 held-out golfers (A-106).

uv run python scripts/shanghai_benchmark.py
"""

import csv
from pathlib import Path

import numpy as np

from golfpfn.config import CONFIG_DIR, load_yaml
from golfpfn.eval.holdout import Split
from golfpfn.runs import file_hash

OUT = CONFIG_DIR / "benchmarks" / "shanghai_tune.yaml"
CLUBS = {"Driver": "driver", "Wood-3": "3w", "Hybrid": "hybrid", "Iron-5": "5i", "Iron-7": "7i",
         "Iron-9": "9i", "Wedge-100": "wedge100", "Wedge-70": "wedge70"}  # fmt: skip
COLUMNS = {"ball_speed": ("ballspeed", "mph", 1), "launch_angle": ("launch", "deg", 2),
           "spin_rate": ("spin", "rpm", 0), "carry": ("carry", "yd", 1)}  # fmt: skip
BANDS = {"0-5": (0, 5), "6-10": (6, 10), "11-16": (11, 16)}
HEADER = """\
# Means over the 33 Shanghai golfers we may tune on (configs/experiments/shanghai_split.yaml),
# before stimulation, by sex and club: each golfer's mean of about 5 valid shots, then the mean over
# 19 men or 14 women. TrackMan 4. The other 16 golfers are not in here. Data: Xiang et al. 2026,
# CC BY 4.0. driver_speed, driver_attack, handicap and golfers are by handicap band, driver only.
# *_per_attack: how golfers' mean launch and spin with driver change per degree of attack angle, by
# least squares over golfers with handicap held fixed, and the standard errors.
# Written by scripts/shanghai_benchmark.py; do not edit by hand.
"""


def slope(rows: list[dict[str, str]], sex: str, column: str) -> tuple[float, float]:
    """Change in a golfer's mean per degree of attack angle at equal handicap, and its error."""
    mine = [r for r in rows if r["gender"] == sex]
    x = np.array([[1.0, float(r["attack"]), float(r["handicap"])] for r in mine])
    y = np.array([float(r[column]) for r in mine])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    variance = ((y - x @ beta) ** 2).sum() / (len(y) - x.shape[1])
    return float(beta[1]), float(np.sqrt(variance * np.linalg.inv(x.T @ x)[1, 1]))


def main() -> None:
    st = load_yaml(CONFIG_DIR / "experiments" / "public_data.yaml")["population"]
    split = Split.load(st["split"])
    if file_hash(Path(st["file"])) != split.data_hash:
        raise ValueError(f"{st['file']} is not the file the split was drawn from")
    with Path(st["file"]).open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "A"]
    ids = split.keep({int(r["sid"]) for r in rows}, "tune")
    rows = [r for r in rows if int(r["sid"]) in ids]
    text = HEADER
    for name, (column, unit, digits) in COLUMNS.items():
        text += f"\n{name}:\n  unit: {unit}\n  source_id: xiang-2026-tdcs-data\n"
        text += "  confidence: plausible\n  values:\n"
        for sex in "MF":
            for club, key in CLUBS.items():
                x = [float(r[column]) for r in rows if r["gender"] == sex and r["club"] == club]
                text += f"    {sex.lower()}_{key}: {np.mean(x):.{digits}f}\n"
    drives = [r for r in rows if r["club"] == "Driver"]
    banded = {
        "driver_speed": ("clubspeed", "mph", 1),
        "driver_attack": ("attack", "deg", 2),
        "handicap": ("handicap", "stroke", 1),
    }
    for name, (column, unit, digits) in (banded | {"golfers": (None, "1", 0)}).items():
        text += f"\n{name}:\n  unit: {unit!r}\n  source_id: xiang-2026-tdcs-data\n"
        text += "  confidence: plausible\n  values:\n"
        for sex in "MF":
            for band, (lo, hi) in BANDS.items():
                mine = [r for r in drives if r["gender"] == sex]
                mine = [r for r in mine if lo <= float(r["handicap"]) <= hi]
                value = np.mean([float(r[column]) for r in mine]) if column else len(mine)
                text += f"    {sex.lower()}_{band}: {value:.{digits}f}\n"
    for column, unit, digits in (("launch", "1", 3), ("spin", "rpm/deg", 0)):
        fits = {sex: slope(drives, sex, column) for sex in "MF"}
        for i, suffix in enumerate(("", "_se")):
            text += f"\n{column}_per_attack{suffix}:\n  unit: {unit!r}\n"
            text += "  source_id: xiang-2026-tdcs-data\n  confidence: plausible\n  values:\n"
            for sex, fit in fits.items():
                text += f"    {sex.lower()}_driver: {fit[i]:.{digits}f}\n"
    OUT.write_text(text)
    print(f"{len(ids)} golfers; written to {OUT}")


if __name__ == "__main__":
    main()
