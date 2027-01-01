"""Score the sealed video comparisons once, by the marks in configs/experiments/video_marks.yaml.

The question: shown only the shots with the club a golfer hit first, does the tool's 80% range for
what the video will then show hold about 80% of the time? docs/video_marks.md has the reasons.

  factors   the ranges' factor for each network, fitted on its own simulator's golfers
  rehearse  the whole scoring on made-up sessions: simulated golfers in the videos' format
  score     the real thing, once. Needs this script, the marks and the sheet of clubs committed

uv run python scripts/score_videos.py factors
"""

import argparse
import csv
import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import replace
from math import cos, hypot, radians
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import yaml
from scipy import stats

from golfpfn.config import load_yaml
from golfpfn.ingest.schema import ClubAverage, ClubRecord, Session, Shot
from golfpfn.models.pfn.train import Trained
from golfpfn.recommend import (
    CLUB_TESTS,
    CLUB_TESTS_AVERAGES,
    GAP_UNIT,
    LONG,
    ClubTests,
    compare,
    features,
    of,
    predicted_gap,
)
from golfpfn.rng import make_generator
from golfpfn.runs import RUNS
from golfpfn.sim.club import load_catalogue
from golfpfn.sim.measurement import CHANNELS
from golfpfn.tasks.club_tests import club_tests
from golfpfn.tasks.encoding import (
    CONTEXT_FEATURES,
    DROPPED,
    HIDEABLE,
    ORDER,
    QUERY_FEATURES,
    SPEC_FIELDS,
    decode_clubs,
    decode_context,
)
from golfpfn.tasks.run import load_run
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.units import DEG, MPH, RPM, YARD

ROOT = Path(__file__).resolve().parents[1]
MARKS = ROOT / "configs" / "experiments" / "video_marks.yaml"
CLUBS = ROOT / "configs" / "experiments" / "video_clubs.yaml"  # which sheet of clubs, by hash
WIDE = ROOT / "data" / "public" / "youtube" / "wide"
OUT = RUNS / "video_score"
NETWORKS = {
    "v2": "v2_tier_f_train",
    "v4": "v4_tier_f_train",
    "v3": "v3_tier_f_train",
    "phase8": "phase8_tier_f_train",
}
MORE = {"v3": "video_golfers-seed20311232", "v4": "video_golfers-seed20311232"}
YD = GAP_UNIT / YARD
Q = 1.2816  # half an 80% range, in sds
CAP = 10  # the most shots a club has in the simulated sessions
# What DATABASE.md publishes of the set, and the power study used: ball speed (middle, sd from the
# quartiles), the share of comparisons with both lofts known, and with one head.
SPEED = {True: (154, 22 / 1.349), False: (117, 14 / 1.349)}
LOFTS = {True: 26 / 79, False: 8 / 43}
ONE_HEAD = 16 / 122
CARRY = TARGETS.index("carry")


def spread(model: Trained, logits: torch.Tensor) -> torch.Tensor:
    """(n, c) yd: how much one shot's carry is expected to vary, (90% - 10% point) / 2.563. The
    first axis may be versions of one session, averaged by the caller's choice of logits."""
    bars = model.bars[CARRY].to("cpu", torch.float64)
    grid = torch.arange(-20, 420, 1.0, dtype=torch.float64) * YARD
    x = logits[:, :, CARRY].double()
    out = []
    for part in x.split(2048):
        below = bars.cdf(part[:, :, None], grid.expand(*part.shape[:2], -1))
        out.append(((below < 0.9).sum(-1) - (below < 0.1).sum(-1)).double() / 2.563)
    return torch.cat(out)


def noise(sd: np.ndarray, n: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    """Sd of the video's gap that luck alone gives: `sd` (..., 2) per club, `n` (..., 2) shots."""
    return np.sqrt((np.clip(sd, *limits) ** 2 / n).sum(-1))


# --- simulated golfers ---


def older(batch: TaskBatch) -> TaskBatch:
    """Phase 8's sessions in today's columns: no release year, order or word of deletions."""

    def widen(x: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
        later = (*ORDER, *DROPPED)
        at = [i for i, f in enumerate(names) if not f.endswith("_year") and f not in later]
        out = torch.zeros(*x.shape[:-1], len(names), dtype=x.dtype)
        out[..., at] = x
        return out

    if batch.context.shape[-1] == len(CONTEXT_FEATURES):
        return batch
    return replace(
        batch,
        context=widen(batch.context, CONTEXT_FEATURES),
        query=widen(batch.query, QUERY_FEATURES),
    )


def simulated(net: str, runs: list[str], pairs: list[tuple[bool, int, int]], seed: int) -> dict:
    """Simulated club tests in which only the first club was seen: the tool's guess of the gap, its
    sd, the expected spreads, and the gap the shots then showed. Yards."""
    checkpoint = RUNS / NETWORKS[net] / "best.pt"
    model = Trained.load(checkpoint, "mps" if torch.backends.mps.is_available() else "cpu")
    tests = ClubTests.load(checkpoint, of(checkpoint, CLUB_TESTS))
    counts = {k: np.array([p[1:] for p in pairs if p[0] == k]) for k in (True, False)}
    carry, ball = CHANNELS.index("carry"), CHANNELS.index("ball_speed")
    parts = []
    for r, run in enumerate(runs):
        batch = older(load_run(RUNS / run))
        for draw in range(4):
            both = club_tests(batch, True, 0.0, make_generator(seed, r, draw))
            one = club_tests(batch, False, 0.0, make_generator(seed, r, draw))
            d, q = decode_context(both.context), decode_clubs(both.query)
            driver = both.query[:, 0, SPEC_FIELDS.index("is_driver")] > 0.5
            on = [both.context_mask & (d["club"] == q["club"][:, c : c + 1]) for c in (0, 1)]
            have = torch.stack([x.sum(1) for x in on], 1).numpy()
            rng = np.random.default_rng([seed, r, draw])
            want = np.zeros((both.n, 2), int)
            for kind, of_kind in counts.items():
                i = np.flatnonzero(driver.numpy() == kind)
                want[i] = np.minimum(of_kind[rng.integers(len(of_kind), size=len(i))], CAP)
            keep = torch.tensor((want <= have).all(1))
            want = torch.tensor(want)
            shown = d["mask"][..., carry] & d["mask"][..., ball]
            keep &= (shown | ~(on[0] | on[1])).all(1)
            first = [x & (x.cumsum(1) <= want[:, c : c + 1]) for c, x in enumerate(on)]
            yards, mph = (d["values"][..., j].double() for j in (carry, ball))

            def mean(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
                return (x * rows).sum(1) / rows.sum(1).clamp(min=1)

            a = decode_context(one.context)["club"] == 0
            seen = one.context_mask & a
            seen = (seen & (seen.cumsum(1) <= want[:, :1]))[keep]
            context, query = one.context[keep], one.query[keep]
            logits = model.logits({"context": context, "context_mask": seen, "query": query})
            gap, top = predicted_gap(model, logits)
            x, gap = tests.even_gaps(features(context, seen, query, gap)[0], gap)
            cal = tests.gaps_unhit
            low, high = cal.interval(x, gap)
            loft = q["change_known"][:, 1, HIDEABLE.index("loft")]
            head = torch.where(q["same_head"][:, 1], 2, loft.long())
            parts.append(
                {
                    "golfer": r * 10**6 + torch.arange(both.n)[keep],
                    "driver": driver[keep],
                    "head": head[keep],
                    "n": want[keep],
                    "ball": mean(mph, first[0])[keep] / MPH,
                    "top": top,
                    "video": ((mean(yards, first[1]) - mean(yards, first[0])) / YARD)[keep],
                    "guess": cal.centre(x, gap)[:, 0] * YD,
                    "own": ((high - low) / 2 / Q)[:, 0] * YD,
                    "sd": spread(model, logits),
                }
            )
    return {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}


def alike(z: dict, pairs: list, reps: int, rng: np.random.Generator) -> np.ndarray:
    """(reps, pairs) rows of `z`: for each comparison a simulated golfer with its kind of club and
    about its shot counts, weighted to the set's ball speeds, known lofts and share of one head."""
    w = np.zeros(len(z["guess"]))
    for kind in (True, False):
        on = z["driver"] == kind
        x = z["ball"][on]
        w[on] = np.minimum(stats.norm.pdf(x, *SPEED[kind]) / stats.gaussian_kde(x)(x), 20)
        share = {2: ONE_HEAD, 1: (1 - ONE_HEAD) * LOFTS[kind]}
        share[0] = 1 - sum(share.values())
        for k, v in share.items():
            m = on & (z["head"] == k)
            if m.any():
                w[m] *= v / w[m].sum()
    out = np.zeros((reps, len(pairs)), int)
    for j, (kind, a, b) in enumerate(pairs):
        a, b = min(a, CAP), min(b, CAP)
        near = (abs(z["n"][:, 0] - a) <= (a > 4) + (a > 7)) & (
            abs(z["n"][:, 1] - b) <= (b > 4) + (b > 7)
        )
        i = np.flatnonzero((z["driver"] == kind) & near)
        out[:, j] = rng.choice(i, reps, p=w[i] / w[i].sum())
    return out


def fit_factor(net: str, pairs: list, marks: dict) -> dict:
    """The factor for drivers and irons, how it holds on simulated golfers left out of its fit, and
    what the other reported numbers need from simulation."""
    limits = tuple(marks["primary"]["spread_limits_yd"])
    runs = [marks["primary"]["factor_fitted_on"][net], *([MORE[net]] if net in MORE else [])]
    z = simulated(net, runs, pairs, marks["seed"])
    rng = np.random.default_rng([marks["seed"], 7])
    u = abs(z["video"] - z["guess"]) / np.hypot(z["own"], noise(z["sd"], z["n"], limits))
    kinds = np.array([p[0] for p in pairs])
    rows = alike(z, pairs, 800, rng)

    def factor(of_rows: np.ndarray, kind: bool) -> float:
        return float(np.quantile(u[of_rows[:, kinds == kind]], 0.8))

    out = {"golfers": len(u), "runs": runs, "checkpoint": NETWORKS[net]}
    # Left out: the factor from one half of the golfers, tested on the other, both ways.
    half = z["golfer"] % 2
    held = []
    for fit, test in ((0, 1), (1, 0)):
        part = {h: {k: v[half == h] for k, v in z.items()} for h in (0, 1)}
        drawn = {h: alike(part[h], pairs, 400, rng) for h in (0, 1)}
        for kind in (True, False):
            f = np.quantile(u[half == fit][drawn[fit][:, kinds == kind]], 0.8)
            inside = u[half == test][drawn[test][:, kinds == kind]] <= f
            held.append((kind, float(inside.mean())))
    for name, kind in (("driver", True), ("iron", False)):
        own = [h for k, h in held if k == kind]
        in_kind = rows[:, kinds == kind]
        t = z["video"][in_kind].ravel()
        r = ((z["video"] - z["guess"]) / np.hypot(z["own"], noise(z["sd"], z["n"], limits)))[
            in_kind
        ].ravel()
        df, _, scale = stats.t.fit(r[:20000], floc=0)
        out[name] = {
            "factor": factor(rows, kind),
            "held_out": fmean(own),
            "no_difference": float(np.quantile(abs(t), 0.8)),
            "true_gap_range_holds": float(
                (abs(z["video"] - z["guess"]) <= Q * z["own"])[in_kind].mean()
            ),
            "df": float(df),
            "scale": float(scale),
        }
    return out


# --- a comparison read from a video ---


class Listening:
    """The network, keeping its last answer: the tool's range does not say how much single shots are
    expected to vary."""

    def __init__(self, model: Trained) -> None:
        self._model, self.last = model, None

    def __getattr__(self, name: str):
        return getattr(self._model, name)

    def logits(self, *args, **kwargs) -> torch.Tensor:
        self.last = self._model.logits(*args, **kwargs)
        return self.last


def total_spin(h: dict, spin_is: str) -> float | None:
    """rpm. Back spin becomes total where side spin or the axis is shown, and is left out if not."""
    if spin_is != "back":
        return h.get("spin_rpm")
    back = h.get("back_spin_rpm")
    back = h.get("spin_rpm") if back is None else back
    if back is None:
        return None
    if h.get("side_spin_rpm") is not None:
        return hypot(back, h["side_spin_rpm"])
    if h.get("spin_axis_deg") is not None:
        return back / cos(radians(h["spin_axis_deg"]))
    return None


READ = {
    "ball_speed": ("ball_speed_mph", MPH),
    "club_speed": ("club_speed_mph", MPH),
    "launch_angle": ("launch_deg", DEG),
    "azimuth": ("direction_deg", DEG),
    "spin_axis": ("spin_axis_deg", DEG),
    "carry": ("carry_yd", YARD),
    "lateral": ("offline_yd", YARD),
    "total": ("total_yd", YARD),
    "apex": ("peak_yd", YARD),
    "attack_angle": ("attack_angle_deg", DEG),
    "path": ("club_path_deg", DEG),
    "face_angle": ("face_angle_deg", DEG),
}


def readings(h: dict, spin_is: str) -> dict[str, float]:
    out = {k: h[f] * unit for k, (f, unit) in READ.items() if h.get(f) is not None}
    spin = total_spin(h, spin_is)
    return out | ({} if spin is None else {"spin_rate": spin * RPM})


def hit_order(shots: list[dict]) -> list[dict]:
    """As numbered on screen, where every shot has a number; otherwise as listed."""
    numbered = all(h.get("shot") is not None for h in shots)
    return sorted(shots, key=lambda h: h["shot"]) if numbered else shots


def records(item: dict, sheet: dict) -> dict[str, ClubRecord]:
    """The two clubs, named "1" and "2", from the sheet and the lofts as given."""
    number = item["iron_number"] or 7
    slot = "driver" if item["kind"] == "driver" else f"{number}i"
    out = {}
    oldest, newest = sheet["years_known"]
    for name, loft, year in zip("12", sheet["lofts"], sheet["years"], strict=True):
        loft = None if loft is None else loft * DEG
        year = None if year is None else min(max(year, oldest), newest)
        out[name] = ClubRecord(slot=slot, loft=loft, year=year)
    if changes := sheet.get("one_head"):
        unit = {"loft": DEG, "shaft_mass": 1e-3, "shaft_flex": 1.0}
        changes = {k: v * unit[k] for k, v in changes.items()}
        out["2"] = ClubRecord(slot=slot, like="1", changes=changes)
    return out


def session(item: dict, sheet: dict, clubs: str) -> Session:
    """Only the shots, or the averages, of `clubs` ("1" or "12")."""
    shots, averages = [], {}
    for name, club, before in zip("12", item["clubs"], sheet["before"], strict=True):
        if name not in clubs:
            continue
        if "shots" in club:
            for i, h in enumerate(hit_order(club["shots"])):
                if h["usable"]:
                    shots.append(
                        Shot(club=name, place=before + i + 1, **readings(h, item["spin_is"]))
                    )
        else:
            mean = {k: v for k, v in readings(club, "total").items() if k in CHANNELS}
            averages[name] = ClubAverage(mean=mean, shots=club.get("shots_n"))
    return Session(
        golfer_id="v", session_id="v", clubs=records(item, sheet), shots=shots, averages=averages
    )


def mean_of(club: dict, field: str) -> float | None:
    if "shots" not in club:
        return club.get(field)
    x = [h[field] for h in club["shots"] if h["usable"] and h.get(field) is not None]
    return fmean(x) if x else None


def answer(item: dict, sheet: dict, model: Listening, tests: ClubTests, limits) -> dict:
    """The tool's guess before the second club is seen, and with both seen. Yards."""
    n = [
        sum(h["usable"] for h in c["shots"]) if "shots" in c else c.get("shots_n") or 10
        for c in item["clubs"]
    ]
    told = compare(session(item, sheet, "1"), model, tests, load_catalogue())
    (_, option), *_ = told.pairs
    centre, low, high = (v / YARD for v in option.carry)
    sd = spread(model, model.last).mean(0).numpy()[None]
    out = {
        "guess": centre,
        "own": (high - low) / 2 / Q,
        "low": low,
        "high": high,
        "noise": float(noise(sd, np.array([n]), limits)[0]),
        "n": n,
        "top": LONG in told.warnings,
        "outside": any("train" in w for w in told.warnings),
    }
    both = compare(session(item, sheet, "12"), model, tests, load_catalogue())
    after = next(o for a, o in both.pairs)
    return out | {"after": [v / YARD * (1 if after.name == "2" else -1) for v in after.carry]}


def tally(inside: np.ndarray) -> str:
    """x of n, and the middle 95% of what a true 80% gives at that n."""
    n = len(inside)
    if not n:
        return "none"
    low, high = (int(stats.binom.ppf(p, n, 0.8)) for p in (0.025, 0.975))
    return f"{int(inside.sum())} of {n} (a true 80%: {low} to {high})"


def wilson(k: int, n: int) -> tuple[float, float]:
    r = stats.binomtest(k, n).proportion_ci(method="wilson")
    return float(r.low), float(r.high)


def interval(x: np.ndarray) -> str:
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return f"{x.mean():+.1f} ({x.mean() - half:+.1f} to {x.mean() + half:+.1f})"


def width(e: np.ndarray, own: np.ndarray, luck: np.ndarray, df: float, scale: np.ndarray) -> str:
    """How many times as wide the range for the true gap would fit best, and a 95% interval."""
    k = np.linspace(0, 6, 241)
    s = scale * np.sqrt((k[:, None] * own) ** 2 + luck**2)
    fit = (stats.t.logpdf(e / s, df) - np.log(s)).sum(1)
    on = k[fit > fit.max() - 1.92]
    return f"{k[fit.argmax()]:.1f} ({on[0]:.1f} to {on[-1]:.1f})"


def score_set(items: list[dict], sheets: list[dict], net: str, f: dict, marks: dict) -> dict:
    """Every comparison's guess and range by one network, and what the video showed. Arrays over
    `items`; without an answer the guess is NaN, and the comparison counts as outside."""
    checkpoint = RUNS / NETWORKS[net] / "best.pt"
    averages = "shots" not in items[0]["clubs"][0]
    tests = ClubTests.load(
        checkpoint, of(checkpoint, CLUB_TESTS_AVERAGES if averages else CLUB_TESTS)
    )
    model = Listening(Trained.load(checkpoint))
    limits = tuple(marks["primary"]["spread_limits_yd"])
    rows = []
    for item, sheet in zip(items, sheets, strict=True):
        kind = f["driver" if item["kind"] == "driver" else "iron"]
        try:
            r = answer(item, sheet, model, tests, limits)
        except ValueError as e:
            r = dict.fromkeys(("guess", "own", "low", "high", "noise"), np.nan)
            r |= {"top": False, "outside": False, "after": [np.nan] * 3, "no_answer": str(e)}
        r["half"] = kind["factor"] * hypot(r["own"], r["noise"])
        r |= {"scale": kind["scale"], "df": kind["df"], "level": kind["no_difference"]}
        rows.append(r)
    first, second = ([mean_of(i["clubs"][c], "carry_yd") for i in items] for c in (0, 1))
    out = {
        k: np.array([r[k] for r in rows])
        for k in (
            "guess",
            "own",
            "low",
            "high",
            "noise",
            "half",
            "top",
            "outside",
            "scale",
            "df",
            "level",
        )
    }
    out["after"] = np.array([r["after"] for r in rows])
    out["video"] = np.array(second) - np.array(first)
    out["inside"] = np.nan_to_num(abs(out["video"] - out["guess"]), nan=np.inf) <= np.nan_to_num(
        out["half"], nan=-1.0
    )
    out["in_true"] = (out["low"] <= out["video"]) & (out["video"] <= out["high"])
    out["no_answer"] = [r.get("no_answer") for r in rows]
    return out


def points(e: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Interval score of an 80% range: its width plus 10 yd for each yard outside; low is good."""
    return 2 * half + 10 * np.maximum(abs(e) - half, 0)


def report(items: list[dict], sheets: list[dict], counts: np.ndarray, r: dict, net: str) -> str:
    """The mark and everything beside it, for one network."""
    c, e = counts, r["video"] - r["guess"]
    ok = c & ~np.isnan(r["guess"])
    k, n = int(r["inside"][c].sum()), int(c.sum())
    low, high = (int(stats.binom.ppf(p, n, 0.8)) for p in (0.025, 0.975))
    verdict = (
        "passes"
        if low <= k <= high
        else "FAILS: too narrow"
        if k < low
        else "does not pass: too wide"
    )
    share = wilson(k, n)
    newer = np.array(
        [
            0.0 if None in s["years"] else float(np.sign(s["years"][1] - s["years"][0]))
            for s in sheets
        ]
    )
    on = ok & (newer != 0)
    less, rng = points(r["video"], r["level"]) - points(e, r["half"]), np.random.default_rng(0)
    draws = less[ok][rng.integers(ok.sum(), size=(4000, ok.sum()))].mean(1)
    lines = [
        f"## {net}: {k} of {n} inside ({k / n:.0%}, {share[0]:.0%} to {share[1]:.0%}); "
        f"{verdict} ({low} to {high})",
        "",
        f"- All {len(items)}: {tally(r['inside'])}",
        f"- No answer: {sum(x is not None for x in r['no_answer'])}",
        f"- Width that fits best, times ours for the true gap (1 is right): "
        f"{width(e[ok], r['own'][ok], r['noise'][ok], float(r['df'][ok].mean()), r['scale'][ok])}",
        f"- Inside the narrower range for the true gap: {r['in_true'][c].mean():.0%}",
        f"- Video minus guess, second minus first: {interval(e[ok])} yd; newer minus older "
        f"({int(on.sum())}): {interval((e * newer)[on])} yd",
        f"- The video's own gap, newer minus older: {interval((r['video'] * newer)[on])} yd; our "
        f"guess {interval((r['guess'] * newer)[on])}",
        f"- Typical miss {abs(e[ok]).mean():.1f} yd; saying no difference "
        f"{abs(r['video'][ok]).mean():.1f}",
        f"- Interval score {points(e, r['half'])[ok].mean():.0f}; no difference "
        f"{points(r['video'], r['level'])[ok].mean():.0f}; ours lower by {less[ok].mean():.1f} "
        f"({np.quantile(draws, 0.025):.1f} to {np.quantile(draws, 0.975):.1f})",
        f"- Rank correlation of guess and video gap: "
        f"{stats.spearmanr(r['guess'][ok], r['video'][ok]).statistic:.2f}",
        f"- Half-width, median: {np.median(r['half'][ok]):.0f} yd; for the true gap "
        f"{np.median(Q * r['own'][ok]):.0f}",
        "",
        "| Group | Inside |",
        "|---|---|",
    ]

    def has(test: Callable[[dict, dict], bool]) -> np.ndarray:
        return np.array([test(i, s) for i, s in zip(items, sheets, strict=True)], dtype=bool)

    def faster(i: dict, s: dict) -> bool:
        a, b = (mean_of(x, "club_speed_mph") for x in i["clubs"])
        return a is not None and b is not None and abs(b / a - 1) > 0.1

    channels: set[str] = set()
    repeat = []
    for i, x in zip(items, c, strict=True):
        repeat.append(x and i["channel"] in channels)
        channels |= {i["channel"]} if x else set()
    left_out = has(lambda i, s: str(i.get("shots_left_out")).lower() in ("yes", "true"))
    lofts = has(lambda i, s: None not in s["lofts"])
    driver, head = has(lambda i, s: i["kind"] == "driver"), has(lambda i, s: s["head"] == "one")
    groups = {
        "drivers": driver,
        "irons": ~driver,
        "W1": has(lambda i, s: i.get("grade") == "W1"),
        "W2": has(lambda i, s: i.get("grade") == "W2"),
        "shots left out": left_out,
        "shots not known to be left out": ~left_out,
        "both lofts known": lofts,
        "a loft unknown": ~lofts,
        "one head": head,
        "two heads": ~head,
        "total spin only": has(lambda i, s: i.get("spin_is") == "total"),
        "drives in the network's last bin": r["top"],
        "warned: outside training": r["outside"],
        "without unticked shots": ~has(
            lambda i, s: any(
                h["usable"] and h["state"] != "ok" for x in i["clubs"] for h in x.get("shots", [])
            )
        ),
        "without TrackMan normalising": ~has(lambda i, s: s["normalised"]),
        "without golfers seen before": ~has(lambda i, s: bool(i.get("seen_before"))),
        "without club speeds over 10% apart": ~has(faster),
        "first comparison of each channel": ~np.array(repeat, dtype=bool),
        "without edNHVNUGy2Y": has(lambda i, s: i["video"] != "edNHVNUGy2Y"),
    }
    lines += [f"| {k} | {tally(r['inside'][c & g])} |" for k, g in groups.items()]
    return "\n".join([*lines, ""])


# --- made-up sessions ---


def made_up(net: str, pairs: list, marks: dict, many: int) -> tuple[list[dict], list[dict]]:
    """Simulated club tests written down as the videos' are, loft and year where they are known."""
    runs = [marks["primary"]["factor_fitted_on"][net]]
    batch = older(load_run(RUNS / runs[0]))
    both = club_tests(batch, True, 0.0, make_generator(marks["seed"], 99))
    d, q = decode_context(both.context), decode_clubs(both.query)
    rng = np.random.default_rng([marks["seed"], 99])
    back = {k: v for k, v in READ.items() if k in CHANNELS} | {"spin_rate": ("spin_rpm", RPM)}
    ball, loft, year = d["values"][..., CHANNELS.index("ball_speed")] / MPH, 0, 0
    loft, year = HIDEABLE.index("loft"), HIDEABLE.index("year")
    items, sheets = [], []
    for g in rng.permutation(both.n):
        driver = bool(both.query[g, 0, SPEC_FIELDS.index("is_driver")] > 0.5)
        on = [both.context_mask[g] & (d["club"][g] == q["club"][g, c]) for c in (0, 1)]
        want = [p[1:] for p in pairs if p[0] == driver]
        want = np.minimum(want[rng.integers(len(want))], CAP)
        if any(int(x.sum()) < w for x, w in zip(on, want, strict=True)):
            continue
        # As fast as the videos' golfers, roughly.
        middle, sd = SPEED[driver]
        mean = float(ball[g][on[0]].mean())
        if rng.random() > np.exp(-0.5 * min(0.0, (mean - middle) / sd) ** 2):
            continue
        clubs, years = [], []
        for c in (0, 1):
            shots = []
            for s in on[c].nonzero()[: int(want[c]), 0].tolist():
                h = {
                    f: float(d["values"][g, s, CHANNELS.index(k)]) / unit
                    for k, (f, unit) in back.items()
                    if d["mask"][g, s, CHANNELS.index(k)]
                }
                shots.append(
                    h
                    | {
                        "usable": "carry_yd" in h and "ball_speed_mph" in h,
                        "state": "ok",
                        "shot": len(shots) + 1,
                    }
                )
            spec, known = q["spec"][g, c, 2:], q["known"][g, c]
            clubs.append({"shots": shots, "loft": float(spec[loft]) / DEG if known[loft] else None})
            years.append(float(spec[year]) if known[year] else None)
        if not all(h["usable"] for c in clubs for h in c["shots"]):
            continue
        number = None if driver else int(both.query[g, 0, 0])
        items.append(
            {
                "video": f"made-up {g}",
                "channel": str(g),
                "kind": "driver" if driver else "iron",
                "iron_number": number,
                "spin_is": "total",
                "clubs": clubs,
            }
        )
        place = d["order"][g][on[0]][: int(want[0])]
        one = bool(q["same_head"][g, 1])
        sheet = {
            "years": years,
            "lofts": [c["loft"] for c in clubs],
            "years_known": [0, 9999],
            "before": [max(0, int(place.min()) - 1), 0],
            "head": "one" if one else "two",
            "normalised": False,
        }
        if one:
            change = {
                "loft": float(q["change"][g, 1, loft]) / DEG,
                "shaft_mass": float(q["change"][g, 1, HIDEABLE.index("shaft_mass")]) * 1e3,
                "shaft_flex": float(q["change"][g, 1, HIDEABLE.index("shaft_flex")]),
            }
            sheet["one_head"] = {k: v for k, v in change.items() if v}
            if not sheet["one_head"]:
                items.pop()
                continue
        sheets.append(sheet)
        if len(items) == many:
            break
    return items, sheets


# --- the run ---


def read_set(name: str) -> list[dict]:
    return yaml.load((WIDE / name).read_text(), Loader=yaml.CSafeLoader)


def sealed(marks: dict) -> None:
    """The files are those the marks were written for."""
    for file, want in (
        ("set.yaml", marks["sealed"]["sha256"]),
        ("averages_set.yaml", marks["sealed"]["averages_sha256"]),
    ):
        if hashlib.sha256((WIDE / file).read_bytes()).hexdigest() != want:
            raise SystemExit(f"{file} is not the sealed file")


def counted(items: list[dict]) -> list[tuple[bool, int, int]]:
    """Kind of club and counted shots of each comparison: all that is taken from the set early."""
    return [
        (i["kind"] == "driver", *(sum(h["usable"] for h in c["shots"]) for c in i["clubs"]))
        for i in items
    ]


def committed(paths: list[Path]) -> str:
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", *map(str, paths)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if changed:
        raise SystemExit(f"commit these first:\n{changed}")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["factors", "rehearse", "score"])
    parser.add_argument("--network", choices=NETWORKS, help="only this one (factors, rehearse)")
    args = parser.parse_args()
    marks = load_yaml(MARKS)
    OUT.mkdir(exist_ok=True)
    nets = [args.network] if args.network else list(NETWORKS)
    sealed(marks)
    items = read_set("set.yaml")
    pairs = counted(items)
    if args.step == "factors":
        for net in nets:
            f = fit_factor(net, pairs, marks)
            (OUT / f"factor_{net}.json").write_text(json.dumps(f, indent=2) + "\n")
            print(net, json.dumps(f))
        return
    factors = {n: json.loads((OUT / f"factor_{n}.json").read_text()) for n in nets}
    if args.step == "rehearse":
        for net in nets:
            fake, sheets = made_up(net, pairs, marks, 1000)
            r = score_set(fake, sheets, net, factors[net], marks)
            print(report(fake, sheets, np.ones(len(fake), dtype=bool), r, f"{net}, made up"))
        return

    done = OUT / "report.md"
    if done.exists():
        raise SystemExit(f"already scored: {done}")
    low, high = marks["primary"]["factor_must_hold_in_simulation"]
    for net, f in factors.items():
        for kind in ("driver", "iron"):
            if not low <= f[kind]["held_out"] <= high:
                raise SystemExit(f"{net}: the {kind} factor holds {f[kind]['held_out']:.3f}")
    sha = committed([Path(__file__), MARKS, CLUBS])
    clubs = load_yaml(CLUBS)
    if hashlib.sha256((ROOT / clubs["file"]).read_bytes()).hexdigest() != clubs["sha256"]:
        raise SystemExit("the sheet of clubs is not the committed one")
    sheet = yaml.load((ROOT / clubs["file"]).read_text(), Loader=yaml.CSafeLoader)
    known = {"years_known": clubs["years_known"]}
    for name, of_set in (("comparisons", items), ("averages", read_set("averages_set.yaml"))):
        if [s["video"] for s in sheet[name]] != [i["video"] for i in of_set]:
            raise SystemExit(f"the sheet's {name} are not the set's")
    with (WIDE / "sessions.csv").open() as file:
        norm = {
            (x["video"], x["golfer_key"]): x["normalised"].startswith("on")
            for x in csv.DictReader(file)
            if x["chosen"] == "True"
        }
    sheets = [
        s | known | {"normalised": norm[i["video"], i["golfer_key"]]}
        for i, s in zip(items, sheet["comparisons"], strict=True)
    ]
    warned = marks["comparisons"]["warnings"]
    counts = np.array([warned.get(i["video"], {"counts": True})["counts"] for i in items])
    if counts.sum() != marks["primary"]["pass"]["n"]:
        raise SystemExit(f"{counts.sum()} comparisons count, not {marks['primary']['pass']['n']}")
    text = ["# The sealed video comparisons, scored once", "", f"Commit {sha}.", ""]
    results = {}
    for net in nets:
        results[net] = score_set(items, sheets, net, factors[net], marks)
        text.append(report(items, sheets, counts, results[net], net))
    a, b = (
        points(results[n]["video"] - results[n]["guess"], results[n]["half"])[counts]
        for n in ("v2", "v4")
    )
    answered = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[answered], b[answered]
    rng = np.random.default_rng(marks["seed"])
    worse = (b - a)[rng.integers(len(a), size=(4000, len(a)))].mean(1)
    text += [
        f"v4's interval score minus v2's: {(b - a).mean():+.1f} "
        f"({np.quantile(worse, 0.025):+.1f} to {np.quantile(worse, 0.975):+.1f})",
        "",
    ]

    mean_items = [
        i | {"kind": "driver" if i["type"] == "driver" else "iron", "spin_is": "total"}
        for i in read_set("averages_set.yaml")
    ]
    mean_sheets = [s | known | {"normalised": False} for s in sheet["averages"]]
    fresh = np.array([not i["also_in_the_shot_set"] for i in mean_items])
    for net in nets:
        r = score_set(mean_items, mean_sheets, net, factors[net], marks)
        text.append(
            f"Averages, {net}: all {tally(r['inside'])}; new golfers {tally(r['inside'][fresh])}"
        )
        results[net + " averages"] = r
    v2, v4 = results["v2"], results["v4"]
    text += [
        "",
        "## Every comparison",
        "",
        "Yards, second club minus first.",
        "",
        "| Video | Kind | Shots | Video's gap | v2's guess | Range for the video | For the true "
        "gap | Inside | v4's guess | v4 inside | v2 with both clubs seen |",
        "|" + "---|" * 11,
    ]
    for j, i in enumerate(items):
        half, after = v2["half"][j], v2["after"][j]
        text.append(
            f"| `{i['video']}`{'' if counts[j] else ' (out)'} | {i['kind']} | "
            f"{pairs[j][1]}/{pairs[j][2]} | {v2['video'][j]:+.0f} | {v2['guess'][j]:+.0f} | "
            f"{v2['guess'][j] - half:+.0f} to {v2['guess'][j] + half:+.0f} | "
            f"{v2['low'][j]:+.0f} to {v2['high'][j]:+.0f} | "
            f"{'yes' if v2['inside'][j] else 'no'} | {v4['guess'][j]:+.0f} | "
            f"{'yes' if v4['inside'][j] else 'no'} | {after[0]:+.0f} ({after[1]:+.0f} to "
            f"{after[2]:+.0f}) |"
        )
    sealed(marks)
    done.write_text("\n".join(text) + "\n")
    np.savez(
        OUT / "results.npz",
        counts=counts,
        **{f"{n}/{k}": v for n, r in results.items() for k, v in r.items() if k != "no_answer"},
    )
    print("\n".join(text))


if __name__ == "__main__":
    main()
