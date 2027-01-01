"""The one-page report: it says what the odds say, favors neither club, and hides no warning."""

import re
from dataclasses import replace
from html import escape
from pathlib import Path

import pytest

from golfpfn.behind import Behind, Reason, Reasons, Settle
from golfpfn.ingest.typed import read_typed
from golfpfn.recommend import Advice, Comparison, Option, Scale, Standing
from golfpfn.report import (
    CLAIM,
    headline,
    html,
    lead,
    percent,
    plain,
    read,
    seen,
    turned,
)
from golfpfn.units import YARD

EXAMPLE = Path(__file__).parents[1] / "configs" / "examples" / "two_drivers.yaml"
# The odds barely move with more swings, or move a lot.
STUCK, LOOSE = (Settle([1.0, 0, 0, 0], [s, 0, 0, 0], 0.0, 3.0) for s in (-3.0, 1.0))
REASONS = Reasons(Reason(0.7, 0.9, 0.7, 1.1), Reason(0.5, 0.0, -0.1, 0.1))


def option(chance: float, same: float = 0.2, name: str = "B", shots: int = 10) -> Option:
    sign = 1 if chance >= 0.5 else -1
    better = chance * (1 - same)
    return Option(name, 0.02 * sign, 0.02 * sign - 0.05, 0.02 * sign + 0.05, chance, 1.0, shots,
                  better, 1 - same - better, "", (5 * YARD, -4 * YARD, 14 * YARD))  # fmt: skip


def typed(b: str = "shots", **extra) -> dict:
    """Ten shots with club A, one of them bad, and club B hit, averaged or not hit."""
    shots = [{"ball_speed": 140, "carry": 200 + i, "offline": 4 * i} for i in range(9)]
    shots.append({"ball_speed": 110, "carry": 120, "offline": 0})
    second = {"shots": {"shots": [{"ball_speed": 142, "carry": 210, "offline": i}
                                  for i in range(10)]},
              "average": {"average": {"ball_speed": 142, "carry": 210}}, "none": {}}[b]  # fmt: skip
    return {"clubs": {"A": {"type": "driver", "shots": shots}, "B": {"type": "driver", **second}},
            **extra}  # fmt: skip


def page(chance: float = 0.72, data: dict | None = None, settle: Settle = STUCK, warnings=(),
         allowed_for: bool = False, same: float = 0.2):  # fmt: skip
    session, _, _ = read_typed(data or typed(current="A", dropped=False))
    hit = sum(s.club == "B" for s in session.shots)
    advice = Advice("A", 10, [option(chance, same, shots=hit)], list(warnings),
                    tuple(session.averages), {"A": ((200 * YARD,) * 3,) * 2})  # fmt: skip
    behind = Behind({}, {}, settle, settle, "")
    return read(session, advice, "T", lambda a, b: REASONS, behind, allowed_for)


@pytest.mark.parametrize(
    ("chance", "own", "said"),
    [
        (0.85, True, "B is likely better for you"),
        (0.70, True, "Leaning toward B"),
        (0.50, True, "Too close to call"),
        (0.30, True, "Leaning toward your A"),
        (0.10, True, "Your A is likely better for you"),
        (0.10, False, "A is likely better"),
    ],
)
def test_headline_follows_the_scale(chance, own, said):
    assert headline("A", "B", option(chance), Scale.load(), own) == said


def test_little_difference_is_said():
    scale = Scale.load()
    assert headline("A", "B", option(0.5, 0.6), scale, True) == "Little between them"
    assert any("probably small" in t for t in lead("A", "B", option(0.7, 0.6), scale, True))


def test_naming_the_clubs_the_other_way_around_changes_nothing():
    scale, o = Scale.load(), option(0.72)
    back = turned(o, "A")
    assert headline("A", "B", o, scale, False) == headline("B", "A", back, scale, False)
    assert lead("A", "B", o, scale, False) == lead("B", "A", back, scale, False)
    again = turned(back, "B")
    assert (again.chance, again.carry) == (pytest.approx(o.chance), pytest.approx(o.carry))


def test_measured_numbers_are_the_swings_own():
    session, _, _ = read_typed(typed())
    s = seen(session, "A", 5)
    assert (s.swings, s.bad) == (10, 1)
    assert s.kept == pytest.approx(204)
    assert s.carry == pytest.approx((sum(range(200, 209)) + 120) / 10)
    assert seen(session, "A", 11).strip is None  # too few to say


def test_the_order_is_verdict_reasons_settling_numbers_and_predictions_last():
    text = html(page(), "m")
    order = ["<h1>", "class=\"bar\"", "What's behind it", "What would settle it", "Your numbers",
             "<details>", "own guess"]  # fmt: skip
    at = [text.index(k) for k in order]
    assert at == sorted(at)
    assert escape(CLAIM) in text


def test_more_swings_are_advised_only_where_they_may_help():
    assert page(0.5).settle[0] == "More swings probably won't"
    assert page(0.5, settle=LOOSE).settle[0] == "Hit more of both"
    assert "already clear" in page(0.9).settle[0]
    unhit = page(0.5, typed("none", current="A", dropped=False), LOOSE)
    assert unhit.settle[0] == "Hit B"
    assert [r.label for r in unhit.behind] == ["Distance"]


def test_averages_say_what_they_cannot_tell():
    p = page(0.7, typed("average", current="A"))
    assert p.settle[0] == "Type in every shot"
    assert [r.label for r in p.behind] == ["Distance"]
    assert p.clubs["B"].averaged and p.clubs["B"].kept is None


def test_deleted_shots():
    even = page()
    assert even.caution is None and not any("deleted" in n for n in even.notes)
    assert any("Nobody said" in n for n in page(data=typed(current="A")).notes)
    data = typed(current="A", dropped=False)
    data["clubs"]["B"]["dropped"] = 3
    uneven = page(data=data)
    assert "deleted with B" in uneven.caution and "don't allow for it" in uneven.caution
    assert page(data=data, allowed_for=True).caution is None
    both = page(data=typed(current="A", dropped=True))
    assert both.caution is None and any("A and B" in n for n in both.notes)


def test_every_warning_reaches_the_page():
    odd = "something nobody has reworded"
    p = page(warnings=[odd, "B: 7 of 8 spec changes are unknown"])
    assert "Something nobody has reworded." in p.notes
    assert any("7 of 8 specs are missing" in n for n in p.notes)
    assert plain("shot order unknown: x").startswith("The order of the shots")


def test_three_clubs_are_ranked_by_the_chance_of_being_best():
    data = typed()
    data["clubs"]["C"] = data["clubs"]["B"]
    session, _, _ = read_typed(data)
    pairs = [("A", option(0.3)), ("A", option(0.8, name="C")), ("B", option(0.7, name="C"))]
    stands = {
        "A": Standing(0.3, 0.3, 0.0),
        "B": Standing(0.1, 0.6, 0.0),
        "C": Standing(0.6, 0.1, 0),
    }
    c = Comparison({"A": 10, "B": 10, "C": 10}, pairs, [], (), stands)
    p = read(session, c, "T", lambda a, b: REASONS, None)
    assert p.headline == "Best bet of the 3: C"
    assert (p.first, p.second) == ("A", "C")
    assert p.others == [("B", "10% chance it's the best")]
    close = {k: replace(v, best=0.33) for k, v in stands.items()}
    p = read(session, replace(c, standings=close), "T", lambda a, b: REASONS, None)
    assert p.headline == "Too close to call"


def test_names_cannot_break_the_page():
    data = typed(current="A", dropped=False)
    data["clubs"]["<script>x</script>"] = data["clubs"].pop("B")
    session, _, _ = read_typed(data)
    advice = Advice("A", 10, [option(0.5, name="<script>x</script>")], [])
    text = html(read(session, advice, "<b>", lambda a, b: REASONS, None), "m")
    assert "<script" not in text and "<b>" not in text
    assert not re.search(r"https?://", text)  # it needs nothing from elsewhere


def test_percentages_are_never_certain():
    assert percent(0.999) == "more than 99%" and percent(0.0001) == "less than 1%"


def test_the_example_reads():
    session, current, others = read_typed(EXAMPLE)
    assert current == "Old driver" and others == ["New driver"]
    assert all(len([s for s in session.shots if s.club == k]) == 10 for k in session.clubs)
