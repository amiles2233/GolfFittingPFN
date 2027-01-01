"""A one-page report on a session, from the same request file as scripts/recommend.py.

Writes one HTML file that needs nothing else, to git-ignored runs/report/: open it in a browser, or
print it. What it says and in what order is in src/golfpfn/report.py.

uv run python scripts/report.py configs/examples/two_drivers.yaml --title "Two drivers"
"""

import argparse
from pathlib import Path

from recommend import consult

from golfpfn.behind import BEHIND, Behind, Reasons, reasons
from golfpfn.recommend import DEFAULT_MODEL, Advice, of
from golfpfn.report import html, read
from golfpfn.runs import RUNS
from golfpfn.sim.club import load_catalogue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="under runs/")
    parser.add_argument("--out", type=Path, default=RUNS / "report")
    args = parser.parse_args()
    c = consult(args.request, args.model, gaps=True)
    path = of(c.checkpoint, BEHIND)
    behind = Behind.load(c.checkpoint, path) if path.exists() else None
    own, catalogue = isinstance(c.advice, Advice), load_catalogue()

    def reasons_for(a: str, b: str) -> Reasons | None:
        if behind is None:
            return None
        return reasons(c.session, a, b, c.model, behind, catalogue, own)

    title = args.title or args.request.stem.replace("_", " ").capitalize()
    page = read(c.session, c.advice, title, reasons_for, behind, c.model.model.cfg.layout >= 4)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.request.stem}.html"
    out.write_text(html(page, args.model.split("/")[0]))
    print(page.headline, *page.lead, "", out, sep="\n")


if __name__ == "__main__":
    main()
