"""Same-club check of the PFN on real practice sessions (src/golfpfn/eval/real.py).

Compares the PFN with the golfer's own average and spread and with the no-swings prior, on each
variant of the data, and with the same check on simulated golfers. Writes report.md, shots.csv and
summary.json to runs/<config>-seed<seed>/, which stays out of git: it holds a real golfer's shots.

uv run python scripts/real_same_club.py configs/experiments/real_same_club.yaml
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from golfpfn.eval.real import (
    METHODS,
    OUTCOMES,
    Group,
    Settings,
    advantage,
    groups,
    leave_one_out,
    prior_shots,
    random_contexts,
    score,
    simulate,
    summarize,
)
from golfpfn.ingest.schema import Session
from golfpfn.ingest.shots_history import HistoryMapping, read_sessions
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS, file_hash, start_run
from golfpfn.sim.flight import fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.sim.pipeline import Simulator
from golfpfn.units import YARD


def rebuilt_club_speed(session: Session, sim: Simulator) -> Session:
    """Club speed as the simulator's ball_only monitor reports it: ball speed over a constant."""
    driver, iron = sim.monitors["ball_only"].assumed_smash
    shots = []
    for s in session.shots:
        smash = driver if session.clubs[s.club].slot == "driver" else iron
        shots.append(s.model_copy(update={"club_speed": s.ball_speed / smash}))
    return session.model_copy(update={"shots": shots})


def own_flight(session: Session, sim: Simulator) -> Session:
    """Carry and lateral from our flight model and each shot's measured launch, in place of the
    export's. The network learned our flight, so this isolates the flight disagreement."""
    names = ("ball_speed", "launch_angle", "azimuth", "spin_rate", "spin_axis")
    speed, angle, azimuth, rate, axis = (
        torch.tensor([getattr(s, k) for s in session.shots], dtype=torch.float64) for k in names
    )
    unused = torch.zeros_like(speed)
    spin = spin_vector(rate, axis, angle, azimuth)
    f = fly(Launch(speed, angle, azimuth, spin, unused, unused), sim.flight_params)
    shots = [
        s.model_copy(update={"carry": float(c), "lateral": float(y)})
        for s, c, y in zip(session.shots, f.carry, f.lateral, strict=True)
    ]
    return session.model_copy(update={"shots": shots})


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def numbers(summary: dict[str, dict]) -> dict[str, torch.Tensor]:
    """The quantities reported, each (golfers, OUTCOMES)."""
    return {
        "PFN CRPS": summary["PFN"]["crps"],
        "gain on own average": advantage(summary, "own average")[0],
        "gain on no swings": advantage(summary, "no swings")[0],
        "PFN 80% cover": summary["PFN"]["cover80"],
        "PFN bias": summary["PFN"]["bias"],
    }


class Check:
    """One protocol: every group's shots predicted from `few` of its others, or all if None."""

    def __init__(self, model: Trained, priors: dict, st: Settings, few: int | None, stream: int):
        self.model, self.priors, self.st, self.few, self.stream = model, priors, st, few, stream

    def usable(self, data: list[Group]) -> list[Group]:
        return [d for d in data if self.few is None or d.n > self.few]

    def scores(self, data: list[Group]) -> list[dict]:
        out = []
        for i, d in enumerate(self.usable(data)):
            g = make_generator(self.st.seed, self.stream, i)
            if self.few is None:
                masks = leave_one_out(d.n)
            else:
                masks = random_contexts(d.n, self.few, self.st.subsets, g)
            out.append(score(self.model, d, masks, self.priors[d.label], g))
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    st = Settings.load(args.config)

    checkpoint = RUNS / st.model
    model = Trained.load(checkpoint)
    sim = Simulator.load(fast=True)  # Tier F: mishits, the flight emulator
    mapping = HistoryMapping.load(st.mapping)
    noted = read_sessions(st.notes, mapping)
    variants = {
        "as noted": noted,
        "unsure swings left out": read_sessions(st.notes, mapping, maybe_partial=True),
        "club speed rebuilt": [rebuilt_club_speed(s, sim) for s in noted],
        "our flight model's carry": [own_flight(s, sim) for s in noted],
    }
    real = {k: groups(v, sim.catalogue, st.min_shots) for k, v in variants.items()}
    base = real["as noted"]
    priors = {
        d.label: prior_shots(d, sim, st.prior_golfers, make_generator(st.seed, 1, i))
        for i, d in enumerate(base)
    }
    simulated = {
        "any handicap": simulate(base, sim, st.simulated_golfers, make_generator(st.seed, 2))
    }
    if (handicap := noted[0].handicap) is not None:
        g = make_generator(st.seed, 2)
        same = simulate(base, sim, st.simulated_golfers, g, handicap)
        simulated["the golfer's handicap"] = same

    info = {
        "kind": "real_same_club",
        "experiment": str(args.config),
        "seed": st.seed,
        "checkpoint": str(checkpoint),
        "checkpoint_hash": file_hash(checkpoint),
        "notes_hash": file_hash(Path(st.notes)),
    }
    run = start_run(f"{args.config.stem}-seed{st.seed}", info, args.overwrite)

    lines = [
        f"# Same-club check: {sum(d.n for d in base)} real shots, {len(base)} club-sessions",
        "",
        "CRPS in yards, lower is better. Gain: the other method's CRPS minus the PFN's, positive "
        "when the PFN is better, with its paired SE over shots.",
        "",
    ]
    results: dict = {}
    shots = [["protocol", "group", "row", "outcome", "actual_yd", *(f"crps {m}" for m in METHODS)]]
    for stream, few in ((3, None), (4, st.few)):
        check = Check(model, priors, st, few, stream)
        name = "each shot from all the others" if few is None else f"from {few} swings"
        lines += [f"## Predicting {name}", ""]
        rows = []
        kept: list[dict] = []
        for variant, data in real.items():
            scores = check.scores(data)
            kept = kept or scores  # the first variant is the data as noted
            s = summarize(scores)
            gains = [advantage(s, m) for m in METHODS[1:]]
            for t, outcome in enumerate(OUTCOMES):
                row = [variant, outcome, str(sum(d.n for d in check.usable(data)))]
                row += [f"{float(s[m]['crps'][0, t]):.2f}" for m in METHODS]
                row += [f"{float(a[0, t]):+.2f} ({float(b[0, t]):.2f})" for a, b in gains]
                row += [f"{float(s[m]['cover80'][0, t]):.2f}" for m in METHODS]
                row += [f"{float(s['PFN']['bias'][0, t]):+.1f}"]
                rows.append(row)
        head = ["Data", "Outcome", "Shots", *(f"CRPS {m}" for m in METHODS)]
        head += [f"Gain on {m}" for m in METHODS[1:]] + [f"80% cover {m}" for m in METHODS]
        head += ["PFN bias"]
        lines += table(head, rows)

        lines += [f"By club-session, data as noted. CRPS: {' / '.join(METHODS)}.", ""]
        rows = []
        for d, sc in zip(check.usable(base), kept, strict=True):
            one = summarize([sc])
            row = [d.label, str(d.n)]
            for t, outcome in enumerate(OUTCOMES):
                row.append(" / ".join(f"{float(one[m]['crps'][0, t]):.1f}" for m in METHODS))
                for i in range(d.n):
                    actual = round(float(d.outcomes[0, i, t]) / YARD, 1)
                    crps = [round(float(one[m]["shots"][0, i, t]), 3) for m in METHODS]
                    shots.append([name, d.label, i + 1, outcome, actual, *crps])
            rows.append([*row, f"{float(one['PFN']['bias'][0, 0]):+.1f}"])
        lines += table(["Club-session", "Shots", *OUTCOMES, "PFN carry bias"], rows)

        ours = numbers(summarize(kept))
        for who, golfers in simulated.items():
            lines += [f"Against {st.simulated_golfers} simulated golfers ({who}), same check.", ""]
            rows = []
            for key, v in numbers(summarize(check.scores(golfers))).items():
                for t, outcome in enumerate(OUTCOMES):
                    x, y = float(ours[key][0, t]), v[:, t]
                    low, high = y.quantile(torch.tensor([0.05, 0.95], dtype=y.dtype)).tolist()
                    mean, below = float(y.mean()), float((y < x).double().mean())
                    results[f"{name}: {key}, {outcome}, {who}"] = {
                        "real": x, "simulated": mean, "q05": low, "q95": high, "share_below": below,
                    }  # fmt: skip
                    rows.append([key, outcome, f"{x:.2f}", f"{mean:.2f}",
                                 f"{low:.2f} to {high:.2f}", f"{below:.2f}"])  # fmt: skip
            head = ["Quantity", "Outcome", "Real", "Simulated mean", "5th to 95th percentile"]
            lines += table([*head, "Share of simulated below real"], rows)

    text = "\n".join(lines)
    (run / "report.md").write_text(text)
    (run / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    with (run / "shots.csv").open("w", newline="") as f:
        csv.writer(f).writerows(shots)
    print(text)
    print(f"written to {run}")


if __name__ == "__main__":
    main()
