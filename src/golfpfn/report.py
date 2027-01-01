"""One page on a session: which club, how sure, why, and what would settle it.

It leads with the comparison, not with predicted distance (docs/next_steps.md, "Deleted shots and
what the tool claims"): the verdict and its odds; what is behind it, as the swings showed it and as
it is expected to last; whether more swings would settle it; then the golfer's own averages. The
network's predicted carries are folded away at the end.

`read` turns advice into a `Page` of plain sentences and numbers; `html` lays it out. The odds,
ranges and words are those of `recommend.py` and `behind.py`; nothing is worked out here but what
the swings themselves showed.
"""

import re
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path

import torch

from golfpfn.behind import FULL, Behind, Reasons, Settle
from golfpfn.carry import kept_shots, least_carry
from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.ingest.schema import Session
from golfpfn.recommend import Advice, Comparison, Option, Range, Scale
from golfpfn.units import YARD


@dataclass(frozen=True)
class Wording:
    settle_unlikely: float
    settle_worth: float
    best_bet: float
    few_shots: float

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "utility" / "report.yaml") -> "Wording":
        return cls(**load_fixed(path))


@dataclass(frozen=True)
class Seen:
    """What the swings with one club showed, in yards. None: not recorded, or too few to say."""

    swings: int | None  # None: an average that does not say how many are behind it
    averaged: bool = False
    carry: float | None = None  # of all shots
    kept: float | None = None  # without the bad ones
    bad: int | None = None
    strip: float | None = None  # width of the strip the middle half of shots landed in
    shots: tuple[tuple[float, bool], ...] = ()  # each shot's carry, and whether it was a bad one


def seen(session: Session, club: str, few: int) -> Seen:
    if (a := session.averages.get(club)) is not None:
        mean = a.mean.get("carry")
        return Seen(a.shots, True, None if mean is None else mean / YARD)
    full = session.right_handed().full_swings().shots
    shots = [s for s in full if s.club == club and s.ball_speed is not None]
    carry = [s.carry / YARD for s in shots if s.carry is not None]
    side = [s.lateral / YARD for s in shots if s.lateral is not None]
    out = Seen(len(shots))
    if carry:
        c = torch.tensor(carry, dtype=torch.float64)
        limit = least_carry() * float(c.quantile(0.5))
        out = replace(
            out, carry=float(c.mean()), kept=float(kept_shots(c, least_carry())[0]),
            bad=int((c < limit).sum()), shots=tuple((v, v < limit) for v in carry),
        )  # fmt: skip
    if len(side) >= few:
        q = torch.tensor(side, dtype=torch.float64).quantile(
            torch.tensor([0.25, 0.75], dtype=torch.float64)
        )
        out = replace(out, strip=float(q[1] - q[0]))
    return out


def turned(o: Option, name: str) -> Option:
    """The same two clubs the other way around: `name`, the first of them, against the second."""

    def back(r: Range) -> Range:
        return -r[0], -r[2], -r[1]

    expected, low, high = back((o.expected, o.low, o.high))
    return replace(
        o, name=name, expected=expected, low=low, high=high, chance=1 - o.chance, better=o.worse,
        worse=o.better, carry=None if o.carry is None else back(o.carry),
    )  # fmt: skip


@dataclass(frozen=True)
class Row:
    label: str
    showed: str
    lasts: str


@dataclass(frozen=True)
class Page:
    title: str
    headline: str
    lead: list[str]
    first: str  # the two clubs the page is about
    second: str
    odds: tuple[float, float, float]  # first better, about the same, second better
    caution: str | None  # what may overturn the verdict
    behind: list[Row]
    behind_note: str | None
    settle: tuple[str, str]
    clubs: dict[str, Seen]
    others: list[tuple[str, str]]  # the other clubs: name, and how they stand
    notes: list[str]
    carries: dict[str, tuple[Range, Range]] = field(default_factory=dict)  # yd


def percent(p: float) -> str:
    """Never a certainty."""
    if p < 0.01:
        return "less than 1%"
    return "more than 99%" if p > 0.99 else f"{p:.0%}"


def listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def headline(a: str, b: str, o: Option, scale: Scale, own: bool) -> str:
    """`o` is b against a."""
    step, mine = scale.step(o.chance), f"your {a}" if own else a
    if step == "neutral":
        return "Little between them" if o.same >= scale.little else "Too close to call"
    better = b if o.chance > 0.5 else mine
    if step.startswith("likely"):
        better = better[0].upper() + better[1:] if better.startswith("your ") else better
        return f"{better} is likely better" + (" for you" if own else "")
    return f"Leaning toward {better}"


def strokes(v: float) -> str:
    n = round(100 * abs(v))
    return f"{n} stroke{'' if n == 1 else 's'}"


def lead(a: str, b: str, o: Option, scale: Scale, own: bool) -> list[str]:
    mine = f"your {a}" if own else a
    better, worse, p = (b, mine, o.chance) if o.chance >= 0.5 else (mine, b, 1 - o.chance)
    out = [f"There's a {percent(p)} chance {better} is better than {worse}."]
    low, high = (o.low, o.high) if o.chance >= 0.5 else (-o.high, -o.low)
    middle = abs(o.expected)
    ends = [f"{strokes(v)} {'saved' if v > 0 else 'lost'}" if round(100 * abs(v)) else "none"
            for v in (low, high)]  # fmt: skip
    guess = f"about {strokes(middle)}" if round(100 * middle) else "less than half a stroke"
    out.append(f"Best guess: {better} saves {guess} in every 100 shots with it, "
               f"with a range from {ends[0]} to {ends[1]}.")  # fmt: skip
    if scale.step(o.chance) == "neutral":
        out.append("That's no reason to prefer either.")
    elif o.same >= scale.little:
        out.append(f"The difference is probably small: {percent(o.same)} chance it's under "
                   f"{strokes(scale.margin)} in 100 shots.")  # fmt: skip
    return out


def _yards(v: float) -> str:
    return f"{abs(round(v))} yd"


def distance(a: str, b: str, sa: Seen, sb: Seen, o: Option) -> Row:
    """Shots as they were hit, bad ones left out if it is known which they were."""
    first, second = (s.carry if sa.averaged or sb.averaged else s.kept for s in (sa, sb))
    if not sb.averaged and sb.swings == 0:
        showed = f"{b} wasn't hit"
    elif first is None or second is None:
        showed = "Carry wasn't recorded"
    elif (gap := round(second) - round(first)) == 0:  # as the table below has it
        showed = "No difference"
    else:
        showed = f"{b if gap > 0 else a} {_yards(gap)} longer"
    if o.carry is None:
        return Row("Distance", showed, "Can't tell")
    gap = o.carry if o.carry[0] >= 0 else turned(o, a).carry
    mid, low, high = (round(v / YARD) for v in gap)
    said = f"{b if o.carry[0] >= 0 else a} about {_yards(mid) + ' longer' if mid else 'as long'}"
    ends = (f"{abs(v)} {'longer' if v > 0 else 'shorter'}" if v else "level" for v in (low, high))
    return Row("Distance", showed, f"{said}; could be {' to '.join(ends)}")


def _leaning(less: float, scale: Scale, a: str, b: str, what: str) -> str | None:
    step = scale.step(less)
    if step == "neutral":
        return None
    return f"{b if less > 0.5 else a} {'likely' if 'likely' in step else 'probably'} {what}"


def straightness(a: str, b: str, sa: Seen, sb: Seen, r: Reasons, scale: Scale) -> Row:
    if sa.strip is None or sb.strip is None:
        showed = "Too few swings with side-to-side readings"
    else:
        showed = (f"Middle half of shots: {_yards(sa.strip)} wide with {a}, "
                  f"{_yards(sb.strip)} with {b}")  # fmt: skip
    said = _leaning(r.width.less, scale, a, b, "straighter")
    if said:
        times = r.width.change if r.width.less > 0.5 else 1 / r.width.change
        said += f", by about {max(1 - times, 0.01):.0%}"
    return Row("Straightness", showed, said or "Can't tell")


def bad_shots(a: str, b: str, sa: Seen, sb: Seen, r: Reasons, scale: Scale, lost: bool) -> Row:
    if sa.bad is None or sb.bad is None:
        showed = "Carry wasn't recorded"
    else:
        showed = f"{sa.bad} of {len(sa.shots)} with {a}, {sb.bad} of {len(sb.shots)} with {b}"
        showed += ", not counting any deleted" if lost else ""
    said = _leaning(r.bad.less, scale, a, b, "fewer")
    if said:
        n = round(100 * abs(r.bad.change))
        said += f", by about {n} in 100 shots" if n else ", but by less than 1 in 100 shots"
    return Row("Bad shots", showed, said or "Can't tell")


def settling(
    a: str, b: str, sa: Seen, sb: Seen, o: Option, settle: Settle | None, scale: Scale,
    words: Wording, driver: bool,
) -> tuple[str, str]:  # fmt: skip
    """What would settle it, in a few words, and the reason."""
    if sa.averaged or sb.averaged:
        return ("Type in every shot", "From averages alone, this page can't judge straightness, "
                "bad shots, or whether more swings would help.")  # fmt: skip
    if max(o.chance, 1 - o.chance) >= scale.likely:
        return ("It's already clear, by this page's standard",
                f"That standard is {scale.likely:.0%} sure. To check it, hit both again on "
                "another day.")  # fmt: skip
    n = [torch.tensor([s.swings or 0]) for s in (sa, sb)]
    if settle is None:  # a club test where nobody hit the second club
        return f"Hit {b}", "So far the odds rest on what's known about the club, not on swings."
    if min(int(v) for v in n) >= FULL:
        return ("More swings today won't help", f"This page learns little from more than {FULL} "
                "swings with each club. Go by feel, looks or price.")  # fmt: skip
    f = settle.features(torch.tensor([driver]), *n)
    now = torch.tensor([o.chance], dtype=torch.float64)
    p = float(settle.clear(f, now, scale.likely))
    unhit = not sb.swings
    chance = (f"With {FULL} swings of each, the chance of a clear answer ({scale.likely:.0%} sure "
              f"or more) would be {'' if p < 0.01 else 'about '}{percent(p)}.")  # fmt: skip
    if p < words.settle_unlikely:
        return (f"Hitting {b} probably won't" if unhit else "More swings probably won't",
                f"{chance} Any difference is small next to how much shots vary from swing to "
                "swing. Go by feel, looks or price.")  # fmt: skip
    if p < words.settle_worth:
        return f"Hitting {b} might" if unhit else "More swings might", chance
    return f"Hit {b}" if unhit else "Hit more of both", chance


def deleted(session: Session, a: str, b: str, allowed_for: bool) -> tuple[str | None, str | None]:
    """A caution about deleted shots that may overturn the verdict, and a note on them."""
    said = {
        k: session.averages[k].dropped if k in session.averages else session.dropped.get(k)
        for k in (a, b)
    }
    lost = [k for k, v in said.items() if v]
    if len(lost) == 1 and not allowed_for:
        other = b if lost[0] == a else a
        unsure = " Nobody said whether any were with" if said[other] is None else " None were with"
        return (f"Bad shots were deleted with {lost[0]}.{unsure} {other}. That makes {lost[0]} "
                "look better than it is, and the odds don't allow for it.", None)  # fmt: skip
    if lost:
        how = "The odds allow for that."
        if not allowed_for:
            how = "The odds don't allow for that, but much of it cancels out between the two."
        return None, f"Bad shots were deleted with {listed(lost)}. {how}"
    if any(v is None for v in said.values()):
        return None, ("Were any shots deleted? Nobody said. If they were with only one club, that "
                      "club looks better here than it is.")  # fmt: skip
    return None, None


PLAIN = (
    (r"(.+): (\d+) of (\d+) spec changes are unknown",
     r"How \1 differs from the other club is only partly known: \2 of \3 specs are missing."),
    (r"shot order unknown.*",
     "The order of the shots isn't known, so a warm-up can't be told from a better club."),
    (r"(.+): shot count not given, (\d+) assumed",
     r"Nobody said how many shots are behind the average for \1; \2 are assumed."),
    (r"(.+) is further from .+ than the clubs it trained on",
     r"\1 is more unusual than the clubs the model learned from, so trust its odds less."),
)  # fmt: skip


def plain(warning: str) -> str:
    """A warning of `recommend.py` or `coverage.py`, for a golfer. Those without a wording of their
    own are passed on as they are: a warning is never lost."""
    for pattern, words in PLAIN:
        if m := re.fullmatch(pattern, warning):
            return m.expand(words)
    return warning[0].upper() + warning[1:] + "."


def read(
    session: Session,
    advice: Advice | Comparison,
    title: str,
    reasons_for,  # (a, b) -> Reasons, for two clubs that were hit
    behind: Behind | None,
    allowed_for: bool = False,  # the network was told of deleted shots
) -> Page:
    scale, words = Scale.load(), Wording.load()
    own = isinstance(advice, Advice)
    others: list[tuple[str, str]] = []
    top = None
    if own:
        a = advice.current
        ranked = sorted((o for o in advice.options if o.words != "the same club"),
                        key=lambda o: -o.chance)  # fmt: skip
        if not ranked:
            raise ValueError("no candidate differs from the current club")
        o = ranked[0]
        b = o.name
        others = [(x.name, f"{percent(x.chance)} chance it's better than your {a}"
                   + ("" if x.shots or x.name in advice.averaged else ", not hit"))
                  for x in ranked[1:]]  # fmt: skip
        names = [a, *(x.name for x in ranked)]
    else:
        pairs = {(x, o.name): o for x, o in advice.pairs if o.words != "the same club"}
        if not pairs:
            raise ValueError("no two clubs differ")
        names = list(advice.shots)
        if advice.standings:
            order = sorted(advice.standings, key=lambda k: -advice.standings[k].best)
            top = order[0]
            a, b = sorted(order[:2], key=names.index)
            others = [(k, f"{percent(advice.standings[k].best)} chance it's the best")
                      for k in order[2:]]  # fmt: skip
            others += [(k, "not hit") for k in names if k not in advice.standings]
        else:
            a, b = max(pairs, key=lambda k: (advice.shots[k[1]] > 0, abs(pairs[k].chance - 0.5)))
            others = [(k, "not hit") if not advice.shots[k] else (k, "the same club as another")
                      for k in names if k not in (a, b)]  # fmt: skip
        o = pairs[a, b] if (a, b) in pairs else turned(pairs[b, a], b)

    clubs = {k: seen(session, k, int(words.few_shots)) for k in names}
    sa, sb = clubs[a], clubs[b]
    lost = any(session.dropped.get(k) for k in (a, b))
    both = not session.averages and bool(sa.swings) and bool(sb.swings)
    rows = [distance(a, b, sa, sb, o)]
    if both and (r := reasons_for(a, b)) is not None:
        rows += [straightness(a, b, sa, sb, r, scale), bad_shots(a, b, sa, sb, r, scale, lost)]
    driver = session.clubs[a].slot == "driver"
    settle = None
    if behind is not None and not session.averages and (own or sb.swings):
        settle = behind.settle_own if own else behind.settle_test
    caution, note = deleted(session, a, b, allowed_for)

    head, text = headline(a, b, o, scale, own), lead(a, b, o, scale, own)
    if top is not None:
        runner = b if top == a else a
        best = advice.standings[top].best
        count = len(advice.standings)
        sure = best >= words.best_bet
        head = f"Best bet of the {count}: {top}" if sure else "Too close to call"
        first = (
            f"There's a {percent(best)} chance {top} is the best of the {count} clubs hit; "
            f"{runner} is next at {percent(advice.standings[runner].best)}."
        )
        pair = text[0].replace("There's", "Between those two, there's", 1)
        text = [first, pair, *(t for t in text[1:] if not t.startswith("That's no reason"))]
    return Page(
        title, head, text, a, b, (o.worse, o.same, o.better), caution, rows,
        None if driver else "With irons, extra distance counts for little here. What counts is how "
        "close shots finish to where that club usually goes.",
        settling(a, b, sa, sb, o, settle, scale, words, driver), clubs, others,
        [*([note] if note else []),
         *(plain(w) for w in advice.warnings if "deleted" not in w)],
        {k: tuple(tuple(x / YARD for x in r) for r in v) for k, v in advice.carries.items()},
    )  # fmt: skip


CLAIM = (
    "A second opinion on the shots that were hit, not a promise about your scores. Its odds were "
    "tested on simulated golfers and haven't yet been proven on real ones."
)
STYLE = """
:root{color-scheme:light;--bg:#f6f7f4;--card:#fff;--ink:#191919;--soft:#5f6360;--line:#e1e4de;
--a:#f47230;--b:#257de0;--on-a:#191919;--on-b:#fff;--mid:#d9dcd6;--warn:#fff4dc;--warn-line:#e0a92e}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#121412;--card:#191919;
--ink:#efefef;--soft:#a3a7a2;--line:#343734;--a:#e76624;--b:#338ced;--on-a:#191919;--on-b:#191919;
--mid:#484c48;--warn:#33290f;--warn-line:#a87f24}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 20px 40px}
.top{color:var(--soft);font-size:14px;margin:0 0 6px}
h1{font-size:clamp(28px,6vw,42px);line-height:1.1;letter-spacing:-.02em;margin:0 0 14px;
text-wrap:balance;overflow-wrap:anywhere}
h2{font-size:17px;margin:32px 0 10px}
p{margin:0 0 8px;max-width:66ch}
.bar{display:flex;gap:2px;height:28px;margin:22px 0 8px}
.bar span{border-radius:4px;font-size:13px;line-height:28px;padding-left:8px;min-width:0;
font-weight:600;white-space:nowrap}
.a{background:var(--a);color:var(--on-a)}.m{background:var(--mid);color:var(--ink)}
.b{background:var(--b);color:var(--on-b)}
.key{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--soft)}
.key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.caution{background:var(--warn);border:1px solid var(--warn-line);border-radius:8px;
padding:10px 14px;margin:20px 0 0;max-width:none}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:left;vertical-align:top;padding:9px 14px 9px 0;border-top:1px solid var(--line)}
thead th{border-top:0;color:var(--soft);font-weight:500;font-size:13.5px;padding-top:0}
tbody th{font-weight:600}
.num td{font-variant-numeric:tabular-nums;white-space:nowrap}
.settle{font-weight:600;margin-bottom:2px}
svg{display:block;width:100%;height:auto;margin:14px 0 4px}
svg text{fill:var(--soft);font-size:12.5px}svg .name{fill:var(--ink);font-size:13.5px}
.small,li,details{font-size:14.5px;color:var(--soft);max-width:none}
ul{padding-left:18px;margin:0}li{margin-bottom:5px}
summary{cursor:pointer;margin-top:28px}details table{margin:10px 0;color:var(--ink);font-size:14px}
footer{margin-top:28px;padding-top:14px;border-top:1px solid var(--line);font-size:14px;
color:var(--soft)}
@page{margin:12mm}
@media print{:root{--bg:#fff}body{font-size:12px;line-height:1.4;
-webkit-print-color-adjust:exact;print-color-adjust:exact}main{padding:0;max-width:none}
h1{font-size:25px;margin-bottom:8px}h2{font-size:14px;margin:12px 0 4px}p{margin-bottom:3px}
.bar{margin:10px 0 5px}.key{font-size:11.5px}.caution{margin-top:10px;padding:7px 11px}
table{font-size:11.5px}thead th{font-size:11px}th,td{padding-top:4px;padding-bottom:4px}
svg{width:66%;margin:6px 0 0}.small,li{font-size:11px}li{margin-bottom:2px}
details{display:none}footer{margin-top:12px;padding-top:8px;font-size:11px}}
"""


def _table(head: list[str], rows: list[list[str]], kind: str = "") -> str:
    """Cells are escaped; the first of each row is its heading."""
    top = "".join(f'<th scope="col">{escape(h)}</th>' for h in head)
    body = "".join(
        f'<tr><th scope="row">{escape(r[0])}</th>'
        + "".join(f"<td>{escape(c)}</td>" for c in r[1:])
        + "</tr>"
        for r in rows
    )
    return (f'<div class="scroll"><table class="{kind}"><thead><tr>{top}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")  # fmt: skip


def _bar(p: Page) -> str:
    names = (f"{p.first} better", "About the same", f"{p.second} better")
    parts, key = [], []
    for css, name, share in zip("amb", names, p.odds, strict=True):
        inside = f"{share:.0%}" if share >= 0.08 else ""
        parts.append(f'<span class="{css}" style="flex:{share:.4f} 1 0;'
                     f'{"" if inside else "padding:0"}" title="{escape(name)}: '
                     f'{percent(share)}">{inside}</span>')  # fmt: skip
        beside = "" if inside else f" ({percent(share)})"
        key.append(f'<span><i class="{css}"></i>{escape(name)}{beside}</span>')
    label = "; ".join(f"{n}: {percent(s)}" for n, s in zip(names, p.odds, strict=True))
    return (f'<div class="bar" role="img" aria-label="{escape(label)}">{"".join(parts)}</div>'
            f'<div class="key">{"".join(key)}</div>')  # fmt: skip


def _ticks(low: float, high: float) -> list[int]:
    step = next((s for s in (5, 10, 20, 25, 50, 100) if (high - low) / s <= 7), 100)
    first = int(-(-low // step)) * step
    return list(range(first, int(high) + 1, step))


def _shots(p: Page) -> str:
    """Every shot's carry, a row per club: filled for a good shot, hollow for a bad one."""
    rows = {k: s for k, s in p.clubs.items() if s.shots}
    if not rows:
        return ""
    values = [v for s in rows.values() for v, _ in s.shots]
    pad = max(5.0, 0.04 * (max(values) - min(values)))
    low, high = max(0.0, min(values) - pad), max(values) + pad
    left, right, row = 24, 692, 52
    height = row * len(rows) + 26

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * (right - left)

    out = [f'<svg viewBox="0 0 720 {height}" role="img" aria-label="Carry of every shot, by club; '
           'the averages are in the table">']  # fmt: skip
    for t in _ticks(low, high):
        at = f"{x(t):.1f}"
        out.append(
            f'<line x1="{at}" x2="{at}" y1="0" y2="{height - 20}" stroke="var(--line)"/>'
            f'<text x="{at}" y="{height - 5}" text-anchor="middle">{t} yd</text>'
        )
    for i, (name, s) in enumerate(rows.items()):
        y, hue = row * i + 34, {p.first: "var(--a)", p.second: "var(--b)"}.get(name, "var(--soft)")
        out.append(f'<text class="name" x="{left}" y="{y - 17}">{escape(name)}</text>')
        for v, bad in s.shots:
            fill = "var(--bg)" if bad else hue
            edge = hue if bad else "var(--bg)"
            tip = f"{name}: {v:.0f} yd" + (", a bad shot" if bad else "")
            out.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="5.5" fill="{fill}" stroke="{edge}" '
                       f'stroke-width="2"><title>{escape(tip)}</title></circle>')  # fmt: skip
        out.append(f'<line x1="{x(s.kept):.1f}" x2="{x(s.kept):.1f}" y1="{y - 11}" y2="{y + 11}" '
                   'stroke="var(--ink)" stroke-width="2.5"/>')  # fmt: skip
    hollow = any(bad for s in rows.values() for _, bad in s.shots)
    key = "Each dot is a shot; the line is the average with bad shots left out."
    if hollow:
        key += " Hollow dots are bad shots."
    return "".join(out) + f'</svg><p class="small">{key}</p>'


def _numbers(p: Page) -> str:
    def yd(v: float | None) -> str:
        return "–" if v is None else f"{v:.0f} yd"

    rows = []
    for k, s in p.clubs.items():
        n = "not given" if s.swings is None else str(s.swings) if s.swings else "not hit"
        rows.append([k, n + (" (average)" if s.averaged else ""), yd(s.kept), yd(s.carry),
                     "–" if s.bad is None else str(s.bad), yd(s.strip)])  # fmt: skip
    head = ["", "Swings", "Carry, bad shots left out", "Carry, all shots", "Bad shots",
            "Middle half, side to side"]  # fmt: skip
    told = [i for i in range(len(head)) if i < 2 or any(r[i] != "–" for r in rows)]
    return _table([head[i] for i in told], [[r[i] for i in told] for r in rows], "num")


def html(p: Page, model: str) -> str:
    def paragraphs(lines: list[str]) -> str:
        return "".join(f"<p>{escape(v)}</p>" for v in lines)

    caution = f'<p class="caution">{escape(p.caution)}</p>' if p.caution else ""
    note = f'<p class="small">{escape(p.behind_note)}</p>' if p.behind_note else ""
    others = ""
    if p.others:
        others = "<h2>The other clubs</h2>" + _table(["", "Where it stands"],
                                                     [list(v) for v in p.others])  # fmt: skip
    notes = ""
    if p.notes:
        notes = ("<h2>Before you rely on this</h2><ul>"
                 + "".join(f"<li>{escape(n)}</li>" for n in p.notes) + "</ul>")  # fmt: skip
    carries = ""
    if p.carries:

        def span(r: Range) -> str:
            return f"{r[0]:.0f} yd ({r[1]:.0f} to {r[2]:.0f})"

        carries = ("<p>The model's own guess at each club's long-run carry, with 80% ranges. It's "
                   "less reliable than the comparison, which is why it's down here.</p>"
                   + _table(["", "Bad shots left out", "All shots"],
                            [[k, span(kept), span(every)]
                             for k, (every, kept) in p.carries.items()], "num"))  # fmt: skip
    scale = Scale.load()
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(p.title)}</title><style>{STYLE}</style></head><body><main>
<p class="top">{escape(p.title)}</p>
<h1>{escape(p.headline)}</h1>
{paragraphs(p.lead)}
{_bar(p)}
{caution}
<h2>What's behind it</h2>
{
        _table(
            ["", "Your swings showed", "What to expect over time"],
            [[r.label, r.showed, r.lasts] for r in p.behind],
        )
    }
{note}
<h2>What would settle it?</h2>
<p class="settle">{escape(p.settle[0])}</p><p>{escape(p.settle[1])}</p>
<h2>Your numbers</h2>
{_numbers(p)}
{_shots(p)}
{others}
{notes}
<details><summary>Predicted distances and how to read the odds</summary>
{carries}
<p>"Likely" means {scale.likely:.0%} sure or more, and "leaning" or "probably" means
{scale.leans:.0%} or more. "About the same" means within {strokes(scale.margin)} in 100 shots. A bad
shot carries less than {least_carry():.1%} of that club's typical carry. Ranges hold 80% of the
time for simulated golfers.</p>
<p>Model: {escape(model)}.</p></details>
<footer>{escape(CLAIM)}</footer>
</main></body></html>
"""
