"""Advice for one golfer: is a candidate club worth changing to?

The PFN predicts mean strokes gained per shot with each club. Its difference between a candidate
and the current club is a point estimate that says nothing about how sure it is. `Calibration` maps
that difference to a distribution of the true gain, a Student t whose centre is proportional to the
prediction, by more the more shots were hit: on few shots the network predicts too much. Its scale
depends on how far the candidate is from the current club, whether it is the
same head, how many of its changes are unknown, whether it was hit in the session, how much the
launch monitor reports, and the size of the prediction. It is fitted to simulated golfers whose
true gain is known (scripts/fit_advice.py), so a "70% chance" is a statement about golfers from the
simulator's prior, not about real ones.

`advise` recommends the candidate with the largest expected gain among those that pass the
thresholds in configs/utility/recommendation.yaml, and otherwise the current club. As in training
(A-090), gains with irons come from accuracy at the golfer's own distances: length earns nothing.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from scipy import stats

from golfpfn.averages import Patterns, Settings, rebuild
from golfpfn.config import CONFIG_DIR, load_fixed
from golfpfn.ingest.schema import ClubRecord, Session, Shot, resolve_clubs
from golfpfn.models.pfn.train import Trained
from golfpfn.rng import make_generator
from golfpfn.runs import file_hash
from golfpfn.sim.club import ClubSpec
from golfpfn.tasks.encoding import HIDEABLE, SPEC_FIELDS, decode_clubs, decode_context, unchanged
from golfpfn.tasks.generator import Perturbation
from golfpfn.tasks.schema import TARGETS

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "advice.json"
AVERAGES = ARTIFACT.with_name("advice_averages.json")  # for sessions with averages (averages.py)
N_FEATURES = 10  # of `features`
COUNTS = (9, 3, 4)  # among them, log1p shots with: the current club, the candidate, other clubs
FLOOR = 0.003  # strokes; keeps the log of a near-zero prediction finite


def predicted_gain(model: Trained, logits: torch.Tensor) -> torch.Tensor:
    """(n, c - 1): predicted mean strokes gained of each candidate minus the current club's, which
    is query 0."""
    sg = TARGETS.index("sg")
    mean = model.bars[sg].to("cpu", torch.float64).mean(logits[:, :, sg].double().cpu())
    return mean[:, 1:] - mean[:, :1]


def distance(query: torch.Tensor, perturb: Perturbation) -> torch.Tensor:
    """(n, c - 1): how far each candidate is known to be from the current club, in candidate-change
    sds (the root sum of squares over spec fields; a flex step counts one)."""
    change = decode_clubs(query[:, 1:])["change"].double()  # zero where unknown
    driver = query[:, :1, SPEC_FIELDS.index("is_driver")] > 0.5
    total = change[..., HIDEABLE.index("shaft_flex")] ** 2
    for field, sd in perturb.sd.items():
        step = change[..., HIDEABLE.index(field)]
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
    x = torch.stack([
        torch.ones_like(far),
        driver,
        far.clamp(min=0.1).log(),
        hits[:, 1:].log1p(),
        other.clamp(min=0).log1p(),
        (predicted.abs() + FLOOR).log(),
        (~q["same_head"]).double(),
        (~q["change_known"]).double().mean(-1),
        reported[:, None].expand_as(far),
        hits[:, :1].log1p().expand_as(far),
    ], -1)  # fmt: skip
    return x, far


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
    log_scale: list[float]  # coefficients of `features`
    df: float
    checkpoint: str  # hash of the network it belongs to
    averages: bool = False  # fitted to sessions reported as averages
    slope_shots: tuple[float, ...] = (0.0,) * len(COUNTS)  # added to the slope per COUNTS feature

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
            k = 3 + len(COUNTS)
            theta = torch.zeros(k + x.shape[-1], dtype=torch.float64)
            theta[:2], theta[2], theta[k] = 1.0, 1.0, -3.0
            theta.requires_grad_(True)
            opt = torch.optim.LBFGS([theta], max_iter=500, line_search_fn="strong_wolfe")

            def loss() -> torch.Tensor:
                opt.zero_grad()
                slope = theta[0] * x[:, 1] + theta[1] * (1 - x[:, 1]) + x[:, COUNTS] @ theta[3:k]
                scale = (x @ theta[k:]).exp()
                t = torch.distributions.StudentT(2 + theta[2].exp(), predicted * slope, scale)
                value = -t.log_prob(gain).mean()
                value.backward()
                return value

            opt.step(loss)
        p = theta.detach()
        if not p.isfinite().all():
            raise RuntimeError("the calibration did not converge")
        df = 2 + math.exp(p[2])
        shots = tuple(p[3:k].tolist())
        return cls(float(p[0]), float(p[1]), p[k:].tolist(), df, checkpoint, averages, shots)

    def save(self, path: Path = ARTIFACT) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, checkpoint: Path, path: Path = ARTIFACT) -> "Calibration":
        out = cls(**json.loads(path.read_text()))
        # Fitted before Phase 8, when all clubs were one head and every change was known, or before
        # shots with the current club counted.
        out.log_scale.extend([0.0] * (N_FEATURES - len(out.log_scale)))
        if out.checkpoint != file_hash(checkpoint):
            raise RuntimeError(f"{path} belongs to another network; rerun scripts/fit_advice.py")
        return out

    def centre(self, x: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
        """Expected true gain."""
        shots = x[..., COUNTS] @ torch.tensor(self.slope_shots, dtype=torch.float64)
        kind = self.slope_driver * x[..., 1] + self.slope_iron * (1 - x[..., 1])
        return predicted * (kind + shots)

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ torch.tensor(self.log_scale, dtype=torch.float64)).exp()

    def chance(self, x: torch.Tensor, predicted: torch.Tensor, above: float = 0.0) -> torch.Tensor:
        """P(true gain > above)."""
        z = (self.centre(x, predicted) - above) / self.scale(x)
        return torch.as_tensor(stats.t.cdf(z.numpy(), self.df))

    def interval(self, x: torch.Tensor, predicted: torch.Tensor, level: float = 0.8):
        """Central interval of the true gain."""
        half = float(stats.t.ppf(0.5 + level / 2, self.df)) * self.scale(x)
        centre = self.centre(x, predicted)
        return centre - half, centre + half


@dataclass(frozen=True)
class Rule:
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


@dataclass(frozen=True)
class Advice:
    current: str
    shots: int  # with the current club
    options: list[Option]
    pick: str | None  # None: keep the current club
    warnings: list[str]
    averaged: tuple[str, ...] = ()  # clubs whose swings were made up from an average


SEED = 0  # of made-up swings: the same averages always get the same advice
FAR = 3.5  # sds; the training candidates' 99th percentile is 3.4 (scripts/fit_advice.py)


def advise(
    session: Session,
    current: str,
    candidates: dict[str, ClubRecord],
    model: Trained,
    calibration: Calibration,
    catalogue: dict[str, ClubSpec],
    rule: Rule | None = None,
) -> Advice:
    """Compare candidates with `current`, a club of the session. Shots with the current club, and
    with other clubs of the same slot, are the evidence; other slots are left out. Clubs that came
    as averages get made-up swings (averages.py) and need the calibration fitted for them."""
    if not candidates:
        raise ValueError("no candidates")
    slot = session.clubs[current].slot
    averages = {k: a for k, a in session.averages.items() if session.clubs[k].slot == slot}
    session = session.model_copy(update={"averages": averages})
    if bool(averages) != calibration.averages:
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
        versions = rebuild(hit, Patterns.load(), settings, make_generator(SEED))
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
    predicted = predicted_gain(model, model.logits(batch)).mean(0, keepdim=True)
    x, far = features(context[None], mask[None], query[None], predicted)
    same = unchanged(query[None])[:, 1:]  # the current club again: no gain, no chance of one
    expected = calibration.centre(x, predicted).masked_fill(same, 0.0)
    chance = calibration.chance(x, predicted).masked_fill(same, 0.0)
    low, high = (v.masked_fill(same, 0.0) for v in calibration.interval(x, predicted))
    hits = shots_with(context[None], mask[None], query[None])[0, 1:]
    options = [
        Option(name, *(float(v[0, i]) for v in (expected, low, high, chance, far)), int(hits[i]))
        for i, name in enumerate(candidates)
    ]
    pick = int((rule or Rule.load()).pick(expected, chance)[0])

    warnings = []
    if blind:
        warnings.append(f"{len(blind)} shots without ball speed were left out")
    for k, a in averages.items():
        if a.shots is None:
            warnings.append(f"{k}: shot count not given, {settings.assumed_shots} assumed")
        if a.dropped is not False:
            how = "leaves" if a.dropped else "may leave"
            warnings.append(f"{k}: the average {how} out bad shots, which flatters the club")
    if n_current < 5:
        warnings.append(f"only {n_current} shots with {current}: fewer than the network trained on")
    if len(shots) > 45:
        warnings.append(f"{len(shots)} shots: more than the network trained on")
    unknown = (~decode_clubs(query)["change_known"]).sum(-1)[1:].tolist()
    for o, n in zip(options, unknown, strict=True):
        if n:
            warnings.append(f"{o.name}: {n} of {len(HIDEABLE)} spec changes are unknown")
        if o.distance > FAR:
            warnings.append(f"{o.name} is further from {current} than the clubs it trained on")
    name = None if pick == 0 else options[pick - 1].name
    return Advice(current, n_current, options, name, warnings, tuple(averages))
