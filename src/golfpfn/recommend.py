"""Advice for one golfer: how likely is each candidate club to help, make no difference, or hurt?

The PFN predicts mean strokes gained per shot with each club. Its difference between a candidate
and the current club is a point estimate that says nothing about how sure it is. `Calibration` maps
that difference to a distribution of the true gain, a Student t whose centre is proportional to the
prediction. The network predicts too much where it has little to go on, so the prediction is shrunk
more on few shots and for a candidate not known to differ much. The scale depends on how far the
candidate is from the current club, whether it is the same head, how many of its changes are
unknown, how many shots were hit with each club, how much the launch monitor reports, and the size
of the prediction. It is fitted to simulated golfers whose true gain is known
(scripts/fit_advice.py), so a "70% chance" is a statement about golfers from the simulator's prior,
not about real ones.

`Scale` puts the distribution in words, from "likely hurts" over "neutral" to "likely helps"
(configs/utility/advice_scale.yaml); there is no verdict to change or keep. Gains with irons count
what the network was taught: accuracy at the golfer's own distances (A-090), and since v4 distance
too, a little (A-141). Whether a longer iron leaves a gap in the bag is not considered.

`advise` takes the current club as the one the golfer is used to, as the simulator does. In a club
test nobody has such a club, and the club called current would get a head start. `compare` puts two
clubs head to head: it asks both ways and takes half the difference, so neither is favored, and has
its own calibrations (`ClubTests`), fitted to golfers whose own club is hidden
(scripts/fit_club_tests.py).

`Calibration` serves a second quantity, the golfer's true average carry with a candidate minus that
with the current club (scripts/fit_gaps.py), which `advise` gives on request. replay.py uses it.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from scipy import stats

from golfpfn import carry
from golfpfn.averages import ARTIFACT as PATTERNS
from golfpfn.averages import Patterns, Settings, rebuild
from golfpfn.carry import Shown
from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.coverage import ARTIFACT as COVERAGE
from golfpfn.coverage import Coverage
from golfpfn.ingest.schema import ClubRecord, Session, Shot, resolve_clubs
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import file_hash
from golfpfn.sim.club import ClubSpec
from golfpfn.tasks.encoding import HIDEABLE, SPEC_FIELDS, decode_clubs, decode_context, unchanged
from golfpfn.tasks.generator import Perturbation
from golfpfn.tasks.schema import TARGETS
from golfpfn.units import YARD

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "advice.json"
AVERAGES = ARTIFACT.with_name("advice_averages.json")  # for sessions with averages (averages.py)
GAPS = ARTIFACT.with_name("carry_gap.json")  # the same two for carry gaps
GAPS_AVERAGES = ARTIFACT.with_name("carry_gap_averages.json")
CLUB_TESTS = ARTIFACT.with_name("club_tests.json")  # and for comparing without a current club
CLUB_TESTS_AVERAGES = ARTIFACT.with_name("club_tests_averages.json")
CARRY = ARTIFACT.with_name("carry_shown.json")  # and for each club's average carry (carry.py)
CARRY_AVERAGES = ARTIFACT.with_name("carry_shown_averages.json")
GAP_UNIT = 100 * YARD  # carry gaps are calibrated in 100 yd, which FLOOR and the fit's start suit
# The network that gives advice unless another is asked for (under runs/): v4, since 2026-12-31
# (docs/head_to_head.md).
DEFAULT_MODEL = "v4_tier_f_train/best.pt"
# The first network's calibrations sit directly in artifacts/; every other's are in a folder of its
# run's name, so that fitting one never overwrites another's.
TOP_RUN = "phase8_tier_f_train"
N_FEATURES = 12  # of `features`
COUNTS = (9, 3, 4)  # among them, log1p shots with: the current club, the candidate, other clubs
DRIVER, FAR_LOG, SIZE_LOG, OTHER_HEAD, UNKNOWN = 1, 2, 5, 6, 7
# How far apart two heads' release years are known to be, and whether that is unknown. Added with
# simulator v2, last, so that calibrations fitted before it still load: they have no coefficients
# for these and ignore them.
YEARS = (10, 11)
HEAD_START = (0, OTHER_HEAD, UNKNOWN)  # what the head start depends on besides the kind of club
N_SLOPE, N_SCALE = len(COUNTS) + 2, N_FEATURES + 6  # of `slope_features`, `scale_features`
BEFORE_YEARS = (len(COUNTS) + 1, N_FEATURES - len(YEARS) + 6)  # the same before simulator v2
DECADE = 10.0  # years; the unit of a known gap in release years
FARTHEST = 4.0  # sds; beyond any training candidate, a prediction earns no more trust
FLOOR = 0.003  # strokes; keeps the log of a near-zero prediction finite


def predicted_gain(model: Trained, logits: torch.Tensor) -> torch.Tensor:
    """(n, c - 1): predicted mean strokes gained of each candidate minus the current club's, which
    is query 0."""
    sg = TARGETS.index("sg")
    mean = model.bars[sg].to("cpu", torch.float64).mean(logits[:, :, sg].double().cpu())
    return mean[:, 1:] - mean[:, :1]


def predicted_gap(model: Trained, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, c - 1): predicted average carry of each candidate minus the current club's, in GAP_UNIT;
    and (n,) whether any club's average falls in the network's wide top bin, where it is poor."""
    j = TARGETS.index("carry")
    bars = model.bars[j].to("cpu", torch.float64)
    mean = bars.mean(logits[:, :, j].double().cpu())
    return (mean[:, 1:] - mean[:, :1]) / GAP_UNIT, (mean > bars.borders[-2]).any(-1)


def distance(query: torch.Tensor, perturb: Perturbation) -> torch.Tensor:
    """(n, c - 1): how far each candidate is known to be from the current club, in candidate-change
    sds (the root sum of squares over spec fields; a flex step counts one)."""
    change = decode_clubs(query[:, 1:])["change"].double()  # zero where unknown
    driver = query[:, :1, SPEC_FIELDS.index("is_driver")] > 0.5
    total = change[..., HIDEABLE.index("shaft_flex")] ** 2
    for name, sd in perturb.sd.items():
        step = change[..., HIDEABLE.index(name)]
        for kind, of_kind in (("driver", driver), ("iron", ~driver)):
            if sd[kind] > 0:
                total = total + torch.where(of_kind, (step / sd[kind]) ** 2, 0.0)
    return total.sqrt()


def shots_with(context: torch.Tensor, mask: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """(n, c): context shots hit with each queried club."""
    hit, asked = decode_context(context)["club"], decode_clubs(query)["club"]
    same = (hit[:, None] == asked[:, :, None]) & (asked[:, :, None] >= 0)
    return (same & mask[:, None]).sum(-1)


def features(
    context: torch.Tensor, mask: torch.Tensor, query: torch.Tensor, predicted: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, c - 1, k) features of the scale, and (n, c - 1) distances (0 for the same club, and
    for another of which nothing is known to differ)."""
    far = distance(query, Perturbation.load())
    hits = shots_with(context, mask, query).double()
    other = mask.sum(-1, keepdim=True) - hits[:, :1] - hits[:, 1:]  # neither club
    driver = (query[:, 1:, SPEC_FIELDS.index("is_driver")] > 0.5).double()
    q = decode_clubs(query[:, 1:])
    # The share of all readings the session has, over its shots.
    seen = decode_context(context)["mask"].double().mean(-1) * mask
    reported = seen.sum(-1) / mask.sum(-1).clamp(min=1)
    year = HIDEABLE.index("year")
    other_head = ~q["same_head"]
    year_known = q["change_known"][..., year]
    x = torch.stack([
        torch.ones_like(far),
        driver,
        far.clamp(min=0.1).log(),
        hits[:, 1:].log1p(),
        other.clamp(min=0).log1p(),
        (predicted.abs() + FLOOR).log(),
        other_head.double(),
        # Of the specs a club had before it had a release year, so that this means what it did
        # to calibrations fitted then. The year has its own feature, last.
        (~q["change_known"][..., :year]).double().mean(-1),
        reported[:, None].expand_as(far),
        hits[:, :1].log1p().expand_as(far),
        torch.where(other_head & year_known, q["change"][..., year].abs() / DECADE, 0.0),
        (other_head & ~year_known).double(),
    ], -1)  # fmt: skip
    return x, far


def slope_features(x: torch.Tensor) -> torch.Tensor:
    """What a prediction's trust depends on besides the kind of club: shots, and known distance."""
    far = x[..., FAR_LOG].exp().clamp(max=FARTHEST)
    return torch.cat([x[..., COUNTS], far[..., None], x[..., YEARS[:1]]], -1)


def scale_features(x: torch.Tensor) -> torch.Tensor:
    """`features`, and how distance and size of the prediction act per kind of club and head. The
    release-year features come last (see YEARS)."""
    driver, far, size, other = (x[..., i] for i in (DRIVER, FAR_LOG, SIZE_LOG, OTHER_HEAD))
    products = [driver * far, driver * size, other * far, other * size, far * size, driver * other]
    first = N_FEATURES - len(YEARS)
    return torch.cat([x[..., :first], torch.stack(products, -1), x[..., first:]], -1)


def home(checkpoint: Path) -> Path:
    """The folder a network's calibrations live in."""
    run = checkpoint.parent.name
    return ARTIFACT.parent if run == TOP_RUN else ARTIFACT.parent / run


def of(checkpoint: Path, path: Path) -> Path:
    """A network's own copy of the calibration that `path` is for the Phase 8 network."""
    return home(checkpoint) / path.name


def own(checkpoint: Path | None, path: Path) -> Path:
    """As `of`, for what describes a network's training prior (typical spreads, ranges covered).
    A network without its own copy uses the one at the top, as all did before 2026-12-29."""
    if checkpoint is None or not of(checkpoint, path).exists():
        return path
    return of(checkpoint, path)


def with_catalogue(
    clubs: dict[str, ClubRecord], catalogue: dict[str, ClubSpec]
) -> dict[str, ClubRecord]:
    """The same clubs with every spec given, unknown ones from the catalogue."""
    return {
        k: ClubRecord(slot=clubs[k].slot, **{f: float(getattr(r.spec, f)) for f in HIDEABLE})
        for k, r in resolve_clubs(clubs, catalogue).items()
    }


@dataclass(frozen=True)
class Calibration:
    slope_driver: float
    slope_iron: float
    log_scale: list[float]  # coefficients of `scale_features`
    df: float
    checkpoint: str  # hash of the network it belongs to
    averages: bool = False  # fitted to sessions reported as averages
    slope_more: tuple[float, ...] = (0.0,) * N_SLOPE  # coefficients of `slope_features`

    @classmethod
    def fit(
        cls,
        x: torch.Tensor,
        predicted: torch.Tensor,
        gain: torch.Tensor,
        checkpoint: str,
        averages: bool = False,
    ) -> "Calibration":
        """Maximum likelihood over candidates: features (m, k), predicted and true gains (m,)."""
        with torch.enable_grad():
            k = 3 + N_SLOPE
            trust, width = slope_features(x), scale_features(x)
            theta = torch.zeros(k + N_SCALE, dtype=torch.float64)
            theta[:2], theta[2], theta[k] = 1.0, 1.0, -3.0
            theta.requires_grad_(True)
            opt = torch.optim.LBFGS([theta], max_iter=1000, line_search_fn="strong_wolfe")

            def loss() -> torch.Tensor:
                opt.zero_grad()
                slope = theta[0] * x[:, DRIVER] + theta[1] * (1 - x[:, DRIVER]) + trust @ theta[3:k]
                scale = (width @ theta[k:]).exp()
                centre = predicted * slope.clamp(min=0)
                t = torch.distributions.StudentT(2 + theta[2].exp(), centre, scale)
                value = -t.log_prob(gain).mean()
                value.backward()
                return value

            opt.step(loss)
        p = theta.detach()
        if not p.isfinite().all():
            raise RuntimeError("the calibration did not converge")
        df = 2 + math.exp(p[2])
        more = tuple(p[3:k].tolist())
        return cls(float(p[0]), float(p[1]), p[k:].tolist(), df, checkpoint, averages, more)

    def save(self, path: Path = ARTIFACT) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, checkpoint: Path, path: Path = ARTIFACT) -> "Calibration":
        return cls(**json.loads(path.read_text())).checked(checkpoint, path)

    def checked(self, checkpoint: Path, path: Path) -> "Calibration":
        sizes = (len(self.slope_more), len(self.log_scale))
        if sizes not in ((N_SLOPE, N_SCALE), BEFORE_YEARS):
            raise RuntimeError(f"{path} has an older form; fit it again")
        if self.checkpoint != file_hash(checkpoint):
            raise RuntimeError(f"{path} belongs to another network; fit it again")
        return self

    def centre(self, x: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
        """Expected true gain."""
        w = torch.tensor(self.slope_more, dtype=torch.float64)
        more = slope_features(x)[..., : len(w)] @ w
        kind = self.slope_driver * x[..., DRIVER] + self.slope_iron * (1 - x[..., DRIVER])
        return predicted * (kind + more).clamp(min=0)  # little evidence never turns it around

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.tensor(self.log_scale, dtype=torch.float64)
        return (scale_features(x)[..., : len(w)] @ w).exp()

    def chance(self, x: torch.Tensor, predicted: torch.Tensor, above: float = 0.0) -> torch.Tensor:
        """P(true gain > above)."""
        z = (self.centre(x, predicted) - above) / self.scale(x)
        return torch.as_tensor(stats.t.cdf(z.numpy(), self.df))

    def interval(self, x: torch.Tensor, predicted: torch.Tensor, level: float = 0.8):
        """Central interval of the true gain."""
        half = float(stats.t.ppf(0.5 + level / 2, self.df)) * self.scale(x)
        centre = self.centre(x, predicted)
        return centre - half, centre + half


def evenly(
    x: torch.Tensor, predicted: torch.Tensor, x_back: torch.Tensor, back: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Features and prediction for B against A, from both ways of asking: what B gains with A as
    the current club (`predicted`), and what A gains with B as the current club (`back`). Swapping
    the two gives the same features and the opposite prediction."""
    even = (predicted - back) / 2
    x = ((x + x_back) / 2).clone()
    x[..., SIZE_LOG] = (even.abs() + FLOOR).log()
    return x, even


@dataclass(frozen=True)
class ClubTests:
    """Calibrations for two clubs of which neither is the golfer's own."""

    odds: Calibration  # both hit; predictions from `evenly`
    gaps: Calibration
    odds_unhit: Calibration  # the second not hit; asked one way, less the head start
    gaps_unhit: Calibration
    # What the network gives the club called current when the other was not hit, on average, as
    # coefficients of HEAD_START: strokes with drivers and irons, then carry in GAP_UNIT. Which club
    # comes first is chance, so the true average is zero whatever is known of the two.
    head_start: tuple[tuple[float, ...], ...]

    def even_odds(self, x: torch.Tensor, predicted: torch.Tensor):
        return self._level(x, predicted, *self.head_start[:2])

    def even_gaps(self, x: torch.Tensor, predicted: torch.Tensor):
        return self._level(x, predicted, *self.head_start[2:])

    @staticmethod
    def _level(x: torch.Tensor, predicted: torch.Tensor, driver: tuple, iron: tuple):
        """Features and prediction without the head start."""
        by_kind = x[..., HEAD_START] @ torch.tensor([driver, iron], dtype=torch.float64).T
        level = predicted + torch.where(x[..., DRIVER] > 0.5, by_kind[..., 0], by_kind[..., 1])
        x = x.clone()
        x[..., SIZE_LOG] = (level.abs() + FLOOR).log()
        return x, level

    @property
    def averages(self) -> bool:
        return self.odds.averages

    def save(self, path: Path = CLUB_TESTS) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, checkpoint: Path, path: Path = CLUB_TESTS) -> "ClubTests":
        raw = json.loads(path.read_text())
        start = tuple(tuple(v) for v in raw.pop("head_start"))
        parts = {k: Calibration(**v).checked(checkpoint, path) for k, v in raw.items()}
        return cls(**parts, head_start=start)


def standings(
    gain: torch.Tensor, scale: torch.Tensor, df: float, draws: int = 100_000
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(n, k) each: every club's chance of being the best of k and of being the worst, and what it
    is expected to gain on the average of the k. From the calibrated head-to-heads: `gain`
    (n, k, k) is what club j gains on club i, `scale` (n, k, k) that gain's Student scale.

    Nothing is assumed beyond them. The spreads of all the differences between k clubs fix how the
    clubs' values vary together, as the distances between k points fix their shape. Where three
    spreads fit no such shape, or the expected gains do not add up, the nearest that do are used."""
    k = gain.shape[-1]
    value = gain.mean(-2)  # of club j over the average club
    centre = torch.eye(k, dtype=torch.float64) - 1.0 / k
    size, axes = torch.linalg.eigh(-0.5 * centre @ scale.square() @ centre)
    root = axes * size.clamp(min=0).sqrt()[..., None, :]
    g = make_generator(SEED)
    z = torch.randn(draws, k, generator=g, dtype=torch.float64)
    u = torch.rand(draws, generator=g, dtype=torch.float64).numpy()
    z = z * torch.as_tensor(df / stats.chi2.ppf(u, df)).sqrt()[:, None]
    best, worst = [], []
    for v, r in zip(value, root, strict=True):
        drawn = v + z @ r.T
        best.append(drawn.argmax(-1).bincount(minlength=k))
        worst.append(drawn.argmin(-1).bincount(minlength=k))
    return torch.stack(best).double() / draws, torch.stack(worst).double() / draws, value


@dataclass(frozen=True)
class Scale:
    """The five steps, and what counts as no difference (configs/utility/advice_scale.yaml)."""

    likely: float  # chance of helping from which a club "likely helps"; mirrored for hurting
    leans: float
    margin: float  # strokes per shot: a smaller gain or loss is "about the same"
    little: float  # chance of "about the same" from which it is worth saying so

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "utility" / "advice_scale.yaml") -> "Scale":
        return cls(**load_fixed(path))

    def step(self, chance: float) -> str:
        if chance >= self.leans:
            return "likely helps" if chance >= self.likely else "leans toward helping"
        if 1 - chance >= self.leans:
            return "likely hurts" if 1 - chance >= self.likely else "leans toward hurting"
        return "neutral"

    def words(self, chance: float, same: float, clubs: tuple[str, str] | None = None) -> str:
        """The step, and which kind of neutral: no difference to speak of, or no way to tell. With
        `clubs`, `chance` is that the second is better than the first, and the step names one."""
        step = self.step(chance)
        if clubs is not None and step != "neutral":
            better = clubs[chance > 0.5]
            step = f"likely {better}" if step.startswith("likely") else f"leans toward {better}"
        if same >= self.little:
            return f"{step}, probably little difference"
        return f"{step}, could go either way" if step == "neutral" else step


@dataclass(frozen=True)
class Rule:
    """Change if the odds pass both thresholds. Advice does not use it: it is how the scripts put a
    number on what following the odds is worth (share of the best gain captured)."""

    min_gain: float
    min_chance: float

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "utility" / "recommendation.yaml") -> "Rule":
        return cls(**load_fixed(path))

    def pick(self, expected: torch.Tensor, chance: torch.Tensor) -> torch.Tensor:
        """(n,): the candidate to change to, counting from 1, or 0 to keep the current club."""
        passes = (expected >= self.min_gain) & (chance >= self.min_chance)
        best = torch.where(passes, expected, -torch.inf).max(-1)
        return torch.where(passes.any(-1), best.indices + 1, 0)


@dataclass(frozen=True)
class Option:
    name: str
    expected: float  # strokes per shot
    low: float  # 80% interval
    high: float
    chance: float  # that it helps at all
    distance: float  # from the current club, in candidate-change sds
    shots: int  # hit with it in the session
    better: float  # chance that it helps by more than Scale.margin
    worse: float  # and that it hurts by more
    words: str  # on the scale
    carry: tuple[float, float, float] | None = None  # average carry gap, m: expected, 80% interval

    @property
    def same(self) -> float:
        """Chance that it makes no difference to speak of."""
        return 1 - self.better - self.worse


Range = tuple[float, float, float]  # expected, and the ends of its 80% range


@dataclass(frozen=True)
class Advice:
    current: str
    shots: int  # with the current club
    options: list[Option]
    warnings: list[str]
    averaged: tuple[str, ...] = ()  # clubs whose swings were made up from an average
    # Each club's average carry, m: of all shots, and with the bad ones taken out (carry.py).
    carries: dict[str, tuple[Range, Range]] = field(default_factory=dict)


@dataclass(frozen=True)
class Standing:
    """A club among the three or more hit in a test."""

    best: float  # chance that it gains the most strokes on average, by however little
    worst: float  # and the fewest
    gain: float  # expected, strokes per shot, on the average of the clubs hit


@dataclass(frozen=True)
class Comparison:
    """Clubs of a test, none of them the golfer's own."""

    shots: dict[str, int]  # per club; 0 for one nobody hit
    # (a, b): b against a, for each two of which a was hit. "Helps" is that b is better than a.
    pairs: list[tuple[str, Option]]
    warnings: list[str]
    averaged: tuple[str, ...] = ()
    standings: dict[str, Standing] = field(default_factory=dict)  # of three or more clubs hit
    carries: dict[str, tuple[Range, Range]] = field(default_factory=dict)  # as Advice.carries


SEED = 0  # of made-up swings: the same averages always get the same advice
FAR = 3.5  # sds; the training candidates' 99th percentile is 3.4 (scripts/fit_advice.py)


@dataclass(frozen=True)
class _Asked:
    """What the network says of c - 1 candidates against the current club, before calibration."""

    x: torch.Tensor  # features for the gain (c - 1, N_FEATURES) and predicted gain (c - 1,)
    predicted: torch.Tensor
    x_gap: torch.Tensor  # the same for the carry gap
    gap: torch.Tensor
    far: list[float]
    same: list[bool]  # the current club again
    hits: list[int]
    shots: int  # with the current club
    long: bool  # drives in the network's wide top bin
    warnings: list[str]
    averaged: tuple[str, ...]
    carries: dict[str, tuple[Range, Range]]
    logits: torch.Tensor  # the prediction itself (versions, c, TARGETS, n_logits); see behind.py


def _ask(
    session: Session,
    current: str,
    candidates: dict[str, ClubRecord],
    model: Trained,
    averaged: bool,
    catalogue: dict[str, ClubSpec],
    shown: Shown | None = None,
) -> _Asked:
    """`averaged`: whether the calibration to be used is the one for sessions with averages."""
    if not candidates:
        raise ValueError("no candidates")
    # Places are fixed before any shot is left out, moved or made up from an average.
    session = session.placed().model_copy(update={"ordered": False})
    slot = session.clubs[current].slot
    averages = {k: a for k, a in session.averages.items() if session.clubs[k].slot == slot}
    session = session.model_copy(update={"averages": averages})
    if bool(averages) != averaged:
        raise ValueError("sessions with averages, and only those, need the calibration for them")
    if model.model.cfg.layout == 1:  # it cannot be told that a spec is unknown
        filled = with_catalogue(session.clubs | candidates, catalogue)
        session = session.model_copy(update={"clubs": {k: filled[k] for k in session.clubs}})
        candidates = {k: filled[k] for k in candidates}
    wrong = [k for k, c in candidates.items() if c.slot != slot]
    if wrong:
        raise ValueError(f"candidates for another slot than {slot}: {wrong}")
    hit = session.right_handed().full_swings()
    ordered = [current, *(k for k, c in hit.clubs.items() if k != current and c.slot == slot)]
    # The network never trained without ball speed, and is badly wrong without it.
    blind = [s for s in hit.shots if s.club in ordered and s.ball_speed is None]
    hit = hit.model_copy(update={"shots": [s for s in hit.shots if s.ball_speed is not None]})
    if averages:
        settings = Settings.load()
        patterns = Patterns.load(own(model.path, PATTERNS))
        versions = rebuild(hit, patterns, settings, make_generator(SEED))
    else:
        versions = [hit]
    hit = versions[0]

    def in_order(version: Session) -> list[Shot]:  # club A's first, as in training
        return [s for k in ordered for s in version.shots if s.club == k]

    shots = in_order(hit)
    n_current = sum(s.club == current for s in shots)
    if n_current == 0:
        missing = " with ball speed" if blind else ""
        raise ValueError(f"no full swings{missing} with {current!r}")

    # A candidate is a club of the session if it has its name, or is the same adjustment of the same
    # head. Equal specs alone do not make two clubs one: two brands' 9-degree drivers are two heads.
    def club_of(name: str, record: ClubRecord) -> str:
        if name in ordered or not record.changes:
            return name
        return next((k for k in ordered if hit.clubs[k] == record), name)

    label = {name: club_of(name, c) for name, c in candidates.items()}
    clash = [n for n, k in label.items() if k in hit.clubs and hit.clubs[k] != candidates[n]]
    if clash:
        raise ValueError(f"candidates named like a club of the session but unlike it: {clash}")
    clubs = hit.clubs | {label[n]: c for n, c in candidates.items()}
    hit = hit.model_copy(update={"shots": shots, "clubs": clubs})
    rows = hit.club_rows(catalogue, current)
    query = torch.stack([rows[current], *(rows[label[n]] for n in candidates)])
    encoded = [
        v.model_copy(update={"shots": in_order(v), "clubs": clubs}).encode(
            catalogue, len(shots), current
        )
        for v in versions
    ]
    context, mask = encoded[0]
    batch = {
        "context": torch.stack([c for c, _ in encoded]),
        "context_mask": torch.stack([m for _, m in encoded]),
        "query": query.expand(len(encoded), -1, -1),
    }
    logits = model.logits(batch)
    predicted = predicted_gain(model, logits).mean(0, keepdim=True)
    x, far = features(context[None], mask[None], query[None], predicted)
    gap, top = predicted_gap(model, logits)
    gap = gap.mean(0, keepdim=True)
    x_gap, _ = features(context[None], mask[None], query[None], gap)
    same = unchanged(query[None])[0, 1:].tolist()
    hit_with = shots_with(context[None], mask[None], query[None])
    hits = hit_with[0, 1:].tolist()
    carries = {}
    if shown is not None:
        if shown.averages != averaged:
            raise ValueError("the calibration for average carry is for the other kind of session")
        average = carry.predicted(model, logits, shown.least).mean(0, keepdim=True)
        x_carry = carry.features(context[None], mask[None], query[None], hit_with, average)
        two = shown.range(x_carry, average)[0].tolist()
        carries = {k: (tuple(v[0]), tuple(v[1]))
                   for k, v in zip([current, *candidates], two, strict=True)}  # fmt: skip

    warnings = []
    if blind:
        warnings.append(f"{len(blind)} shots without ball speed were left out")
    for k, a in averages.items():
        if a.shots is None:
            warnings.append(f"{k}: shot count not given, {settings.assumed_shots} assumed")
        if a.dropped or a.dropped is None:
            how = "leaves" if a.dropped else "may leave"
            warnings.append(f"{k}: the average {how} out bad shots, which flatters the club")
    # Networks from before layout 4 cannot be told that bad shots were deleted (A-142).
    listed = [k for k in ordered if k not in averages and any(s.club == k for s in shots)]
    deleted = [k for k in listed if hit.dropped.get(k)]
    if model.model.cfg.layout < 4:
        if deleted:
            names = ", ".join(deleted)
            warnings.append(
                f"bad shots were deleted with {names}: this network cannot allow for that and "
                "takes the golfer for steadier than they are; their carries are likely too long"
            )
    else:
        if unsaid := [k for k in listed if k not in hit.dropped]:
            warnings.append(f"how many bad shots were deleted with {', '.join(unsaid)}? Say "
                            "`dropped:` and the number, 0 for none, or true for some")  # fmt: skip
    if n_current < 5:
        warnings.append(f"only {n_current} shots with {current}: fewer than the network trained on")
    if len(shots) > 45:
        warnings.append(f"{len(shots)} shots: more than the network trained on")
    specs = HIDEABLE.index("year")  # a release year is not a spec a fitter changes
    unknown = (~decode_clubs(query)["change_known"][..., :specs]).sum(-1)[1:].tolist()
    for name, n, d in zip(candidates, unknown, far[0].tolist(), strict=True):
        if n:
            warnings.append(f"{name}: {n} of {specs} spec changes are unknown")
        if d > FAR:
            warnings.append(f"{name} is further from {current} than the clubs it trained on")
    # Networks trained on simulator v2 come with a measured description of their training sessions.
    if model.model.cfg.layout >= 3:
        warnings += Coverage.load(own(model.path, COVERAGE)).check(context, mask, query)
    others = sorted({session.clubs[s.club].slot for s in session.shots} - {slot})
    if others:
        warnings.append(f"shots with {', '.join(others)} were left out: one kind of club at a time")
    return _Asked(x[0], predicted[0], x_gap[0], gap[0], far[0].tolist(), same, hits, n_current,
                  bool(top.any()), warnings, tuple(averages), carries, logits)  # fmt: skip


LONG = "drives this long are poorly told apart: do not rely on their carries or the gaps"


def _option(
    name: str, far: float, shots: int, same: bool, gain: tuple[Calibration, torch.Tensor,
    torch.Tensor], gap: tuple[Calibration, torch.Tensor, torch.Tensor] | None,
    clubs: tuple[str, str] | None = None,
) -> Option:  # fmt: skip
    """From (calibration, features, prediction) for the gain and the carry gap."""
    if same:
        none = (0.0, 0.0, 0.0)
        return Option(name, *none, 0.0, far, shots, 0.0, 0.0, "the same club",
                      None if gap is None else none)  # fmt: skip
    cal, x, p = gain
    scale = Scale.load()
    low, high = cal.interval(x, p)
    chance, better = float(cal.chance(x, p)), float(cal.chance(x, p, scale.margin))
    worse = 1 - float(cal.chance(x, p, -scale.margin))
    carry = None
    if gap is not None:
        cal_gap, *seen = gap
        parts = (cal_gap.centre(*seen), *cal_gap.interval(*seen))
        carry = tuple(float(v) * GAP_UNIT for v in parts)
    return Option(name, float(cal.centre(x, p)), float(low), float(high), chance, far, shots,
                  better, worse, scale.words(chance, 1 - better - worse, clubs), carry)  # fmt: skip


def advise(
    session: Session,
    current: str,
    candidates: dict[str, ClubRecord],
    model: Trained,
    calibration: Calibration,
    catalogue: dict[str, ClubSpec],
    gaps: Calibration | None = None,
    shown: Shown | None = None,
) -> Advice:
    """Compare candidates with `current`, a club of the session and the golfer's own. Shots with it,
    and with other clubs of the same slot, are the evidence; other slots are left out. Clubs that
    came as averages get made-up swings (averages.py) and need the calibration fitted for them.
    With `gaps`, the calibration for carry, every option also says how much further it carries;
    with `shown`, every club's average carry is given too."""
    if gaps is not None and gaps.averages != calibration.averages:
        raise ValueError("one calibration is for sessions with averages and the other is not")
    a = _ask(session, current, candidates, model, calibration.averages, catalogue, shown)
    options = [
        _option(name, a.far[i], a.hits[i], a.same[i], (calibration, a.x[i], a.predicted[i]),
                None if gaps is None else (gaps, a.x_gap[i], a.gap[i]))
        for i, name in enumerate(candidates)
    ]  # fmt: skip
    carried = gaps is not None or shown is not None
    warnings = [LONG, *a.warnings] if a.long and carried else a.warnings
    return Advice(current, a.shots, options, warnings, a.averaged, a.carries)


def compare(
    session: Session,
    model: Trained,
    tests: ClubTests,
    catalogue: dict[str, ClubSpec],
    shown: Shown | None = None,
) -> Comparison:
    """Every two clubs of a test in which no club is the golfer's own, head to head. At least one
    must have been hit; of two clubs nobody hit, nothing is said."""
    clubs = list(session.clubs)
    if len(clubs) < 2:
        raise ValueError("nothing to compare")
    # The network numbers the clubs, so number them the same way however they are listed.
    fixed = {k: session.clubs[k] for k in sorted(clubs)}
    averages = {k: session.averages[k] for k in fixed if k in session.averages}
    session = session.model_copy(update={"clubs": fixed, "averages": averages})
    usable = [s for s in session.right_handed().full_swings().shots if s.ball_speed is not None]
    hit = [k for k in clubs if k in averages or any(s.club == k for s in usable)]
    if not hit:
        raise ValueError("no full swings with ball speed")
    asked, at = {}, {}
    for k in hit:
        others = [o for o in fixed if o != k]
        records = {o: fixed[o] for o in others}
        asked[k] = _ask(session, k, records, model, tests.averages, catalogue, shown)
        at[k] = {o: i for i, o in enumerate(others)}
    pairs, calibrated, repeated = [], {}, False
    ordered = [*hit, *(k for k in clubs if k not in hit)]
    for n, a in enumerate(ordered):
        for b in ordered[n + 1 :]:
            if a not in hit:
                continue
            there, i = asked[a], at[a][b]
            if b in hit:
                back, j = asked[b], at[b][a]
                odds, gaps = tests.odds, tests.gaps
                even = evenly(there.x[i], there.predicted[i], back.x[j], back.predicted[j])
                even_gap = evenly(there.x_gap[i], there.gap[i], back.x_gap[j], back.gap[j])
                calibrated[a, b] = float(odds.centre(*even)), float(odds.scale(even[0]))
                repeated |= there.same[i]
            else:
                odds, gaps = tests.odds_unhit, tests.gaps_unhit
                even = tests.even_odds(there.x[i], there.predicted[i])
                even_gap = tests.even_gaps(there.x_gap[i], there.gap[i])
            option = _option(b, there.far[i], there.hits[i], there.same[i], (odds, *even),
                             (gaps, *even_gap), (a, b))  # fmt: skip
            pairs.append((a, option))
    warnings = list(dict.fromkeys(w for a in asked.values() for w in a.warnings))
    if any(a.long for a in asked.values()):
        warnings.insert(0, LONG)
    shots = {k: asked[k].shots if k in asked else 0 for k in clubs}
    ranked = {}
    if len(hit) > 2 and not repeated:  # of a club listed twice, neither is the best
        names = sorted(hit)  # the same draws for a club however the clubs are listed
        gain, scale = torch.zeros(2, len(hit), len(hit), dtype=torch.float64)
        for (a, b), (expected, spread) in calibrated.items():
            i, j = names.index(a), names.index(b)
            gain[i, j], gain[j, i] = expected, -expected
            scale[i, j] = scale[j, i] = spread
        numbers = torch.stack(standings(gain[None], scale[None], tests.odds.df))[:, 0].T
        ranked = {k: Standing(*v) for k, v in zip(names, numbers.tolist(), strict=True)}
    # A club's carry is asked with itself as the current club; one nobody hit, with the first hit.
    carries = {k: asked[k if k in asked else hit[0]].carries[k] for k in clubs} if shown else {}
    return Comparison(shots, pairs, warnings, asked[hit[0]].averaged, ranked, carries)
