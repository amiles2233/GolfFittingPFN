"""Tell a fitting club by club: after each club is hit, what do we think of all of them?

Reads a typed session (src/golfpfn/ingest/typed.py), with clubs listed in the order they were hit,
and writes a chart and a table to runs/replay/. With a `current` club the odds are that another
helps; without one, as in a club test, clubs are put head to head. See src/golfpfn/replay.py.

uv run python scripts/replay.py data/public/youtube/shots/vPghbzuKIBc.yaml --title "Srixon 7-irons"
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from golfpfn.ingest.schema import Session  # noqa: E402
from golfpfn.ingest.typed import read_typed  # noqa: E402
from golfpfn.models.pfn.train import Trained  # noqa: E402
from golfpfn.recommend import (  # noqa: E402
    ARTIFACT,
    AVERAGES,
    CLUB_TESTS,
    CLUB_TESTS_AVERAGES,
    DEFAULT_MODEL,
    GAPS,
    GAPS_AVERAGES,
    LONG,
    Calibration,
    ClubTests,
    Option,
    of,
)
from golfpfn.replay import Calibrations, Replay, replay  # noqa: E402
from golfpfn.runs import RUNS  # noqa: E402
from golfpfn.sim.club import load_catalogue  # noqa: E402
from golfpfn.units import YARD  # noqa: E402

INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, PALE, RED, GRAY = "#257de0", "#84b9f3", "#ec4647", "#d9d9d9"
ORANGE = "#f47230"  # for the first club where red would call the other one bad


def words(names: tuple[str, ...]) -> str:
    if len(names) > 3:
        return f"{len(names)} clubs, the last {names[-1]}"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def split(o: Option, own: bool) -> str:
    """Helps / same / hurts, or first better / same / second better, as the header says."""
    first, last = (o.better, o.worse) if own else (o.worse, o.better)
    return f"{first:.0%} / {o.same:.0%} / {last:.0%}"


def yards(v: float) -> str:
    """Signed whole yards, without a minus zero."""
    n = round(v / YARD)
    return f"{n:+d}" if n else "0"


def table(r: Replay) -> str:
    """The same numbers as the chart."""
    odds = "helps / same / hurts" if r.own else f"{r.first} better / same / the other better"
    out = [f"Compared with {r.first}: average carry, yd, with its 80% range; {odds}"]
    for step in r.steps:
        out += ["", f"After hitting {words(step.hit)}"]
        for o in step.options:
            gap, low, high = (yards(v) for v in o.carry)
            seen = f", shown {yards(r.seen[o.name])}" if _seen(r, step.hit, o.name) else ""
            label = o.name if o.name in step.hit else f"{o.name} (prediction)"
            carry = f"{gap} ({low} to {high}){seen}"
            out.append(f"  {label}: {carry}; {split(o, r.own)}, {o.words}")
        for a, o in step.others:
            said = f"{o.worse:.0%} / {o.same:.0%} / {o.better:.0%}, {o.words}"
            out.append(f"  {a} against {o.name}: {said}")
    return "\n".join(out)


def _seen(r: Replay, hit: tuple[str, ...], name: str) -> bool:
    return name in hit and name in r.seen


def chart(r: Replay, title: str, path: Path, notes: list[str]) -> None:
    n, clubs = len(r.steps), len(r.steps[0].options)
    notes = [line for note in notes for line in textwrap.wrap(note, 145)]
    row = 0.42 * clubs + 0.75
    top, foot = 1.35, 0.45 + 0.2 * len(notes)
    height = n * row + top + foot
    fig, axes = plt.subplots(
        n, 2, figsize=(10, height), sharex="col", squeeze=False,
        gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.06, "hspace": 0.62 / (row - 0.62)},
    )  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.17, right=0.98, top=1 - top / height, bottom=foot / height + 0.03)
    ends = [v / YARD for s in r.steps for o in s.options for v in o.carry[1:]]
    ends += [v / YARD for v in r.seen.values()] + [0.0]
    pad = 0.06 * (max(ends) - min(ends))
    for i, step in enumerate(r.steps):
        left, right = axes[i]
        left.set_title(
            f"After hitting {words(step.hit)}", loc="left", fontsize=11, color=INK,
            fontweight="bold", pad=6, x=-0.30,
        )  # fmt: skip
        for y, o in enumerate(step.options):
            hit = o.name in step.hit
            gap, low, high = (v / YARD for v in o.carry)
            left.plot([low, high], [y, y], color=BLUE if hit else PALE, lw=7,
                      solid_capstyle="round", zorder=2)  # fmt: skip
            left.plot(gap, y, "o", ms=9, color=BLUE if hit else PALE, mec=SURFACE, mew=2, zorder=3)
            if _seen(r, step.hit, o.name):
                left.plot(r.seen[o.name] / YARD, y, "D", ms=8, color=INK, mec=SURFACE, mew=1.5,
                          zorder=4)  # fmt: skip
            start, worse = 0.0, RED if r.own else ORANGE
            for share, colour, ink in (
                (o.worse, worse, "white"), (o.same, GRAY, INK), (o.better, BLUE, "white")
            ):  # fmt: skip
                right.barh(y, share, left=start, height=0.52, color=colour, ec=SURFACE, lw=2)
                if share >= 0.09:
                    right.text(start + share / 2, y, f"{share:.0%}", ha="center", va="center",
                               fontsize=9, color=ink)  # fmt: skip
                start += share
        left.axvline(0, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1)
        labels = [o.name if o.name in step.hit else f"{o.name}\n(prediction)" for o in step.options]
        left.set_yticks(range(clubs), labels)
        left.set_xlim(min(ends) - pad, max(ends) + pad)
        left.grid(axis="x", color=GRID, lw=0.8)
        left.set_axisbelow(True)
        right.set_xlim(0, 1)
        right.set_yticks([])
        right.set_xticks([])
        for ax in (left, right):
            ax.set_ylim(clubs - 0.5, -0.5)
            ax.set_facecolor(SURFACE)
            ax.tick_params(length=0, colors=SOFT, labelsize=9)
            ax.spines[:].set_visible(False)
        left.tick_params(axis="y", labelsize=9.5)
        for name, o in zip(left.get_yticklabels(), step.options, strict=True):
            name.set_color(INK if o.name in step.hit else SOFT)
        if i < n - 1:
            left.tick_params(axis="x", labelbottom=False)
    axes[-1][0].xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10]))
    axes[-1][0].xaxis.set_major_formatter(lambda v, _: f"{v:+.0f} yd" if v else "0")

    def at(inches: float) -> float:
        return 1 - inches / height

    fig.text(0.02, at(0.32), title, fontsize=15, fontweight="bold", color=INK)
    x_left, x_right = axes[0][0].get_position().x0, axes[0][1].get_position().x0
    fig.text(x_left, at(0.66), f"How much farther it carries than the {r.first}", fontsize=10.5,
             color=INK)  # fmt: skip
    question = f"Does it help, instead of the {r.first}?" if r.own else "Which one is better?"
    fig.text(x_right, at(0.66), question, fontsize=10.5, color=INK)
    dot = {"marker": "o", "lw": 6, "ms": 8, "mec": SURFACE, "mew": 1.5}
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, label="80% range, hit", **dot),
            Line2D([], [], color=PALE, label="not hit yet", **dot),
            Line2D([], [], color=INK, marker="D", ls="", ms=7, label="what the shots averaged"),
        ],
        loc="center left", bbox_to_anchor=(x_left - 0.012, at(0.88)), ncols=3, frameon=False,
        fontsize=9, labelcolor=SOFT, handlelength=1.8, columnspacing=1.2, handletextpad=0.6,
    )  # fmt: skip
    fig.legend(
        handles=[Patch(color=RED if r.own else ORANGE, label="hurts" if r.own else r.first),
                 Patch(color=GRAY, label="about the same"),
                 Patch(color=BLUE, label="helps" if r.own else "the other club")],
        loc="center left", bbox_to_anchor=(x_right - 0.012, at(0.88)), ncols=3, frameon=False,
        fontsize=9, labelcolor=SOFT, handlelength=1.0, columnspacing=1.2, handletextpad=0.6,
    )  # fmt: skip
    for j, note in enumerate(reversed(notes)):
        fig.text(0.02, (0.12 + 0.2 * j) / height, note, fontsize=8.5, color=SOFT)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def notes(r: Replay, session: Session) -> list[str]:
    counts = [r.shots[k] for k in r.steps[-1].hit]
    if None in counts:
        size = "Shot counts not all given"
    else:
        low, high = min(counts), max(counts)
        size = f"{low} shots a club" if low == high else f"{low} to {high} shots a club"
    made = " Swings made up from averages." if session.averages else ""
    out = [f"{size}.{made} About the same: within one stroke in 100 shots. "
           "Odds hold for simulated golfers; not yet checked on real ones."]  # fmt: skip
    if session.clubs[r.first].slot != "driver":
        out.append(
            "Irons are scored on accuracy at the golfer's own distances: longer earns nothing."
        )
    if LONG in r.steps[-1].warnings:
        out.append("Drives this long are poorly told apart: do not rely on the carry ranges here.")
    if not r.own:
        out.append("No club here is known to be the golfer's own, so none gets a head start. "
                   "This is about the golfer hitting, not the viewer.")  # fmt: skip
    for a, o in r.steps[-1].others if len(r.steps[-1].others) <= 3 else []:
        out.append(f"{a} against {o.name}: {o.worse:.0%} {a} better, {o.same:.0%} about the same, "
                   f"{o.better:.0%} {o.name} better.")  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--note", help="a line to print under the chart")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=RUNS / "replay")
    args = parser.parse_args()
    checkpoint = RUNS / args.model
    model, catalogue = Trained.load(checkpoint), load_catalogue()
    session, current, others = read_typed(args.session)
    order = [current, *others] if current else others

    def pair(shots: Path, averages: Path) -> tuple[Calibration, Calibration]:
        return tuple(Calibration.load(checkpoint, of(checkpoint, p)) for p in (shots, averages))

    tests = tuple(
        ClubTests.load(checkpoint, of(checkpoint, p)) for p in (CLUB_TESTS, CLUB_TESTS_AVERAGES)
    )
    calibrations = Calibrations(pair(ARTIFACT, AVERAGES), pair(GAPS, GAPS_AVERAGES), tests)
    r = replay(session, order, model, calibrations, catalogue, own=current is not None)
    print(table(r))
    below = notes(r, session) + ([args.note] if args.note else [])
    print("", *below, *(f"Warning: {w}" for w in r.steps[-1].warnings), sep="\n")
    path = args.out / f"{args.session.stem}.png"
    chart(r, args.title or args.session.stem, path, below)
    path.with_suffix(".txt").write_text(table(r) + "\n\n" + "\n".join(below) + "\n")
    print(f"\n{path}")


if __name__ == "__main__":
    main()
