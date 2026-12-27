"""Draw the Shanghai holdout once: a third of the golfers, by sex and handicap band (A-106).

Refuses to replace an existing split: a new draw after tuning would leak the holdout.

uv run python scripts/shanghai_split.py
"""

import csv
from collections import Counter
from pathlib import Path

from golfpfn.config import load_yaml
from golfpfn.eval.holdout import draw
from golfpfn.runs import file_hash

CONFIG = Path("configs/experiments/public_data.yaml")
SEED, SHARE = 20261227, 1 / 3


def main() -> None:
    st = load_yaml(CONFIG)["population"]
    out = Path(st["split"])
    if out.exists():
        raise SystemExit(f"{out} exists. Redrawing would leak held-out golfers into tuning.")
    strata = {}
    with Path(st["file"]).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            h = float(r["handicap"])
            band = next(k for k, (lo, hi) in st["bands"].items() if lo <= h <= hi)
            strata[int(r["sid"])] = f"{r['gender']} {band}"
    held = draw(strata, SHARE, SEED)
    out.write_text(
        "# Shanghai golfers never used to tune the simulator (A-106). Drawn once by\n"
        "# scripts/shanghai_split.py, by golfer within sex and handicap band. Do not redraw or\n"
        "# edit.\n"
        f"data_hash: {file_hash(Path(st['file']))}\nseed: {SEED}\nshare: {SHARE}\n"
        f"golfers: {len(strata)}\nholdout: {held}\n"
    )
    total, kept = Counter(strata.values()), Counter(strata[i] for i in held)
    for k in sorted(total):
        print(f"{k:7s} tune {total[k] - kept[k]}, hold out {kept[k]}")
    print(f"total   tune {len(strata) - len(held)}, hold out {len(held)}; written to {out}")


if __name__ == "__main__":
    main()
