"""Phase 6 gate: TabPFN against the Phase 4 PFN, from the metrics scripts/phase6_tabpfn.py wrote.

Reads every runs/phase6_tabpfn-*/metrics*.json, prints one row per (run, tier) and writes the table
to runs/phase6_gate/gate.txt. Needs no TabPFN package.

uv run python scripts/phase6_gate.py
"""

import json
from pathlib import Path

RUNS = Path("runs")
TIERS = {"s": "S", "f": "F"}


def rows() -> list[tuple[str, str, dict]]:
    out = []
    for run in sorted(RUNS.glob("phase6_tabpfn-*")):
        merged: dict = {}
        for path in sorted(run.glob("metrics*.json")):
            merged.update(json.loads(path.read_text()))
        for tier, r in sorted(merged.items(), key=lambda kv: list(TIERS).index(kv[0])):
            out.append((run.name.removeprefix("phase6_tabpfn-"), tier, r))
    return out


def main() -> None:
    head = (f"{'run':22s} tier tasks  share TabPFN / PFN / specs   gap to PFN (SE)    "
            f"CRPS carry TabPFN / PFN   SG   cov80 carry / SG")  # fmt: skip
    lines = ["Changed candidates. Share: of the best gain over club A. Gap: regret minus the "
             "PFN's, strokes per shot, paired over tasks. CRPS in yd (SG in strokes).",
             "", head]  # fmt: skip
    for name, tier, r in rows():
        g, m = r["regret"], r["methods"]
        d, se = r["regret_minus_pfn"]["TabPFN"]
        t, p = m["TabPFN"], m["PFN"]
        lines.append(
            f"{name:22s} {TIERS[tier]:4s} {r['tasks']:5d}  "
            f"{g['TabPFN']['captured']:4.0%} / {g['PFN']['captured']:4.0%} / "
            f"{g['no context']['captured']:4.0%}    {d:+.4f} ({se:.4f})    "
            f"{t['crps']['carry']:6.2f} / {p['crps']['carry']:6.2f}   "
            f"{t['crps']['sg']:.3f} / {p['crps']['sg']:.3f}   "
            f"{t['cov80']['carry']:.2f} / {t['cov80']['sg']:.2f}"
        )
    out = RUNS / "phase6_gate"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
