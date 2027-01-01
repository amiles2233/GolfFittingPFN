"""Synthetic fitting tasks drawn from the prior.

A task is one golfer at one slot (driver or an iron). The golfer brings club A, a variant of the
catalogue reference for the slot, and hits a session on one launch monitor. The tier says how it is
read (`readings`), whether every spec is known (`specs`) and whether clubs differ in ways no spec
explains (`club_effects`). The experiment's `sessions`
mix says what a session holds (`SessionMix`): shots with club A only; club A and, for the last
third, a second club of candidate size; club A and a probe club far from it in every field; or club
A and a few shots with each candidate. Without `sessions`, a session is 10 to 25 shots and a share
`p_two_clubs` of them have the second club. The queries are candidate clubs, variants of
club A (the first query is club A itself), each with true outcomes of fresh shots and their
strokes gained on a template hole laid out from the golfer's own averages.

Every random draw in a shard comes from one generator, make_generator(seed, shard), so a shard is
determined by the experiment config, the tier, the configs it loads and (seed, shard).

Evaluation sets (truth_shots > 0) also get each candidate's expected strokes gained from many
more shots, drawn from a second generator seeded from the first one's state, so the rest of the
task is the same as without them. The truth shots reuse the same random draws for every candidate
(common random numbers): each candidate's average is still unbiased, and the difference between
two candidates, which is what a recommendation turns on, is far less noisy.
"""

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from golfpfn.config import CONFIG_DIR, load_tables, load_yaml
from golfpfn.rng import make_generator
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.golfer import Golfers
from golfpfn.sim.heads import HeadPrior, rehead
from golfpfn.sim.measurement import CHANNELS, MONITORS
from golfpfn.sim.pipeline import Shots, Simulator
from golfpfn.sim.readings import GROUPS, Devices, at, device_names
from golfpfn.sim.session import SessionPrior
from golfpfn.sim.tier_s import GaussianPopulation, latents
from golfpfn.tasks.clubs import ClubEffects, SpecKnowledge, Years
from golfpfn.tasks.dropped import DROPPED_SHARES, Dropping, renumbered, what_is_said
from golfpfn.tasks.encoding import UNSAID, encode_clubs, encode_context, spec_features
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.utility.holes import Holes

PERTURBED = ("loft", "lie", "length", "head_mass", "shaft_mass", "face_address", "cg_toe")
MAX_FLEX = 2.0  # flex steps run R = 0, S = 1, X = 2 (configs/prior/clubs.yaml)


@dataclass(frozen=True)
class Tier:
    name: str
    flight: str  # "ode", "emulator" (ODE outside its domain) or "emulator_only" (clamped)
    mishits: bool
    # With readings "classes", the three old monitor classes and their weights; with "devices",
    # profiles of configs/monitors/profiles.yaml, or None for the weights given there.
    monitors: dict[str, float] | None = None
    readings: str = "classes"
    specs: str = "known"  # or "partial" (configs/tasks/specs_known.yaml)
    club_effects: bool = False  # configs/prior/club_effects.yaml
    heads: bool = False  # heads of any release year (sim/heads.py); needs club_effects
    session: bool = False  # blocks, warm-up and drift within a session (sim/session.py)
    strong_share: float = 0.0  # share of golfers drawn as strong players, and their handicaps
    strong_handicap: tuple[float, float] = (-5.0, 5.0)
    ragged: float = 0.0  # share of sessions where one club's shots lack a group of readings
    # None: no shots deleted, and nobody says so. Otherwise (tasks/dropped.py, DROPPED_SHARES):
    # `share` of sessions have their bad shots deleted, if any; in `uneven` of those only with clubs
    # other than the golfer's own. In `told` of all sessions someone says whether any were: in
    # `counted` of those how many with each club, in `each` yes or no for each club, and otherwise
    # one yes or no for the session, unless only some clubs lost shots: then club by club too.
    dropped: dict[str, float] | None = None
    # Evaluation sets: every other club another head at least this many years from club A's; and
    # sessions that start cold with club A, their order known.
    year_gap: float = 0.0
    cold_start: bool = False
    population: str = "full"  # or "gaussian" (sim/tier_s.py)
    population_draws: int = 0
    population_seed: int = 0

    @classmethod
    def load(cls, name: str, directory: Path = CONFIG_DIR / "tasks") -> "Tier":
        raw = load_yaml(directory / f"{name}.yaml")
        tier = cls(**(raw | {"strong_handicap": tuple(raw.get("strong_handicap", (-5.0, 5.0)))}))
        if tier.heads and not tier.club_effects:
            raise ValueError(f"{name}: heads of other years need club_effects")
        if tier.flight not in ("ode", "emulator", "emulator_only"):
            raise ValueError(f"{name}: unknown flight model {tier.flight!r}")
        if tier.population not in ("full", "gaussian"):
            raise ValueError(f"{name}: unknown population {tier.population!r}")
        if tier.readings not in ("classes", "devices") or tier.specs not in ("known", "partial"):
            raise ValueError(f"{name}: unknown readings or specs option")
        if tier.readings == "classes" and set(tier.monitors or {"": 0}) - set(MONITORS):
            raise ValueError(f"{name}: monitors must be among {MONITORS}")
        if tier.dropped is not None and set(tier.dropped) != set(DROPPED_SHARES):
            raise ValueError(f"{name}: dropped needs {', '.join(DROPPED_SHARES)}")
        return tier


@dataclass(frozen=True)
class Experiment:
    tier: str
    seed: int
    tasks_per_shard: int
    shards: int
    slots: dict[str, float]
    context_shots: tuple[int, int]
    p_two_clubs: float
    candidates: int
    query_shots: int
    reference_shots: int
    # Settings for fitting the Tier S reference model to these tasks (models/bayes/run.py).
    reference: dict[str, Any] | None = None
    # Settings for training a PFN on these tasks (models/pfn/train.py).
    training: dict[str, int | float | str | bool] | None = None
    # Evaluation sets: shots per candidate behind true_sg (0 for none).
    truth_shots: int = 0
    # Session designs and their weights (SessionMix); None for the original single/second mix.
    sessions: dict[str, dict] | None = None
    # Whether irons earn strokes for distance (A-141). None, as experiments written before the
    # credit have it, means they do not; training must say which.
    iron_credit: bool | None = None

    @classmethod
    def load(cls, path: Path) -> "Experiment":
        raw = load_yaml(path)
        raw["context_shots"] = tuple(raw["context_shots"])
        return cls(**raw)


@dataclass(frozen=True)
class Perturbation:
    p_club_a: float
    p_candidate: float
    sd: dict[str, dict[str, float]]  # field -> {"driver": sd, "iron": sd}, SI
    p_big: float = 0.0  # chance that a changed field moves `big` times as far
    big: float = 1.0
    floor: dict[str, float] = dataclasses.field(default_factory=dict)  # field -> least value, SI

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "tasks" / "candidates.yaml") -> "Perturbation":
        tables = {k: t.si for k, t in load_tables(path).items()}
        p, big = tables.pop("p_change"), tables.pop("big_change")
        sd = {f: tables[f"{f}_change_sd"] for f in PERTURBED}
        floor = {f: tables[f"{f}_floor"]["least"] for f in ("head_mass", "shaft_mass")}
        return cls(p["club_a"], p["candidate"], sd, big["p"], big["multiple"], floor)

    def floored(self, club: ClubSpec) -> ClubSpec:
        """`club` with no mass below what anyone builds, whatever was added to it."""
        least = {f: getattr(club, f).clamp(min=v) for f, v in self.floor.items()}
        return club.with_(**least)

    def usual(self) -> "Perturbation":
        """Without the occasional large change, as tiers before simulator v2 had it."""
        return dataclasses.replace(self, p_big=0.0)

    def __call__(self, club: ClubSpec, n: int, p: float, generator: torch.Generator) -> ClubSpec:
        """n variants of `club` (shape () or (n,)): each field changes with probability p."""
        kind = "driver" if bool(club.is_driver.reshape(-1)[0]) else "iron"
        changes: dict[str, torch.Tensor] = {}
        for name in PERTURBED:
            on = torch.rand(n, generator=generator, dtype=torch.float64) < p
            step = torch.randn(n, generator=generator, dtype=torch.float64) * self.sd[name][kind]
            if self.p_big > 0:
                large = torch.rand(n, generator=generator, dtype=torch.float64) < self.p_big
                step = torch.where(large, self.big * step, step)
            changes[name] = getattr(club, name) + torch.where(on, step, 0.0)
            if name in self.floor:  # a large change must not leave a club nobody could build
                changes[name] = changes[name].clamp(min=self.floor[name])
        on = torch.rand(n, generator=generator, dtype=torch.float64) < p
        up = torch.rand(n, generator=generator, dtype=torch.float64) < 0.5
        flex = club.shaft_flex + torch.where(on, torch.where(up, 1.0, -1.0), 0.0)
        changes["shaft_flex"] = flex.clamp(0.0, MAX_FLEX)
        expanded = {f.name: getattr(club, f.name).expand(n) for f in dataclasses.fields(club)}
        return ClubSpec(**(expanded | changes))

    def probe(self, club: ClubSpec, n: int, multiple: float, g: torch.Generator) -> ClubSpec:
        """n probe clubs: every field of `club` moved `multiple` candidate-change sds, up or down
        at random, and the flex one step (the other way at either end): a club a fitter hands
        over to see how the golfer reacts to change, not a candidate (A-099)."""
        kind = "driver" if bool(club.is_driver.reshape(-1)[0]) else "iron"
        changes: dict[str, torch.Tensor] = {}
        for name in PERTURBED:
            sign = torch.where(torch.rand(n, generator=g, dtype=torch.float64) < 0.5, -1.0, 1.0)
            changes[name] = getattr(club, name) + sign * multiple * self.sd[name][kind]
        up = torch.rand(n, generator=g, dtype=torch.float64) < 0.5
        flex = club.shaft_flex + torch.where(up, 1.0, -1.0)
        changes["shaft_flex"] = torch.where(
            (flex < 0) | (flex > MAX_FLEX), 2 * club.shaft_flex - flex, flex
        )
        expanded = {f.name: getattr(club, f.name).expand(n) for f in dataclasses.fields(club)}
        return ClubSpec(**(expanded | changes))


SESSIONS = ("single", "second", "probe", "candidates")


@dataclass(frozen=True)
class SessionMix:
    """What a fitting session holds, per design, and how often each design is drawn.

    - single: `a` shots with club A;
    - second: `a` shots, the last third with a second club, a candidate-sized variant of club A;
    - probe: `a` shots with club A, then `probe` shots with a probe club (`Perturbation.probe`);
    - candidates: `a` shots with club A, then `each` shots with each candidate other than club A.
    Ranges are inclusive [low, high] shot counts.
    """

    weight: dict[str, float]
    a: dict[str, tuple[int, int]]
    probe: tuple[int, int] = (0, 0)
    probe_multiple: float = 2.0
    each: tuple[int, int] = (0, 0)

    @classmethod
    def from_experiment(cls, exp: "Experiment") -> "SessionMix":
        if exp.sessions is None:
            p = exp.p_two_clubs
            return cls(weight={"single": 1 - p, "second": p},
                       a={"single": exp.context_shots, "second": exp.context_shots})  # fmt: skip
        unknown = set(exp.sessions) - set(SESSIONS)
        if unknown:
            raise ValueError(f"unknown session designs {sorted(unknown)}")
        spec = exp.sessions
        mix = cls(
            weight={k: float(v["weight"]) for k, v in spec.items()},
            a={k: tuple(v["a"]) for k, v in spec.items()},
            probe=tuple(spec.get("probe", {}).get("probe", (0, 0))),
            probe_multiple=float(spec.get("probe", {}).get("multiple", 2.0)),
            each=tuple(spec.get("candidates", {}).get("each", (0, 0))),
        )
        if abs(sum(mix.weight.values()) - 1.0) > 1e-9:
            raise ValueError("session weights must sum to 1")
        return mix

    def max_shots(self, candidates: int) -> int:
        extra = {"probe": self.probe[1], "candidates": (candidates - 1) * self.each[1]}
        return max(self.a[k][1] + extra.get(k, 0) for k in self.weight)

    def draw(
        self, m: int, candidates: int, g: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each task's design (m,), an index into SESSIONS, and shots per club (m, 3 + c - 1):
        club A, the second club, the probe club, then each candidate other than club A."""
        names = list(self.weight)
        w = torch.tensor([self.weight[k] for k in names], dtype=torch.float64)
        local = torch.multinomial(w, m, replacement=True, generator=g)
        design = torch.tensor([SESSIONS.index(k) for k in names])[local]

        def counts(low_high: tuple[int, int]) -> torch.Tensor:
            low, high = low_high
            return torch.randint(low, high + 1, (m,), generator=g)

        a = torch.stack([counts(self.a[k]) for k in names], 1).gather(1, local[:, None])[:, 0]
        probe, each = counts(self.probe), counts(self.each)
        n = torch.zeros(m, 3 + candidates - 1, dtype=torch.long)
        is_ = {k: design == SESSIONS.index(k) for k in SESSIONS}
        second = torch.where(is_["second"], a // 3, 0)
        n[:, 0] = a - second
        n[:, 1] = second
        n[:, 2] = torch.where(is_["probe"], probe, 0)
        n[:, 3:] = torch.where(is_["candidates"], each, 0)[:, None]
        return design, n


def assemble(parts: list[Any], club_of: torch.Tensor, shot_of: torch.Tensor) -> Any:
    """Context rows from per-club shot batches: row (i, r) is shot shot_of[i, r] of club
    club_of[i, r] for golfer i. Parts are Shots trees of shape (m, n_j, ...), or None."""
    first = next(x for x in parts if x is not None)
    if isinstance(first, torch.Tensor):
        rows = torch.arange(club_of.shape[0])[:, None].expand_as(club_of)
        out = first[rows, torch.zeros_like(shot_of)].clone()
        for j, x in enumerate(parts):
            if x is None:
                continue
            on = club_of == j
            out[on] = x[rows[on], shot_of[on]]
        return out
    if dataclasses.is_dataclass(first):
        return type(first)(**{
            f.name: assemble([None if x is None else getattr(x, f.name) for x in parts],
                             club_of, shot_of)
            for f in dataclasses.fields(first)
        })  # fmt: skip
    return first


def tree_map(fn, obj: Any) -> Any:
    """Apply fn to every tensor in a (nested) frozen dataclass; other fields are kept."""
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if dataclasses.is_dataclass(obj):
        return type(obj)(
            **{f.name: tree_map(fn, getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        )
    if isinstance(obj, dict):
        return {k: tree_map(fn, v) for k, v in obj.items()}
    return obj


def tree_map2(fn, a: Any, b: Any) -> Any:
    if isinstance(a, torch.Tensor):
        return fn(a, b)
    return type(a)(
        **{
            f.name: tree_map2(fn, getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(a)
        }
    )


@dataclass(frozen=True)
class Generator:
    experiment: Experiment
    tier: Tier
    sim: Simulator
    perturb: Perturbation
    holes: Holes
    knowledge: SpecKnowledge
    effects: ClubEffects
    heads: HeadPrior
    years: Years
    session: SessionPrior
    dropping: Dropping
    gaussian: GaussianPopulation | None = None  # Tier S golfers

    @classmethod
    def load(
        cls, experiment: Path, config_dir: Path = CONFIG_DIR, shift: str | None = None
    ) -> "Generator":
        """With `shift`, the configs are first changed by configs/shifts/<shift>.yaml."""
        exp = Experiment.load(experiment)
        if shift is None:
            return cls.build(exp, Tier.load(exp.tier, config_dir / "tasks"), config_dir)
        from golfpfn.eval.shift import shifted_configs

        with shifted_configs(shift, config_dir) as shifted:
            return cls.build(exp, Tier.load(exp.tier, shifted / "tasks"), shifted)

    @classmethod
    def build(cls, exp: Experiment, tier: Tier, config_dir: Path = CONFIG_DIR) -> "Generator":
        sim = Simulator.load(
            config_dir,
            fast=tier.flight == "emulator",
            emulator_only=tier.flight == "emulator_only",
        )
        gaussian = None
        if tier.population == "gaussian":
            gaussian = GaussianPopulation.fit(
                sim.population, tier.population_draws, tier.population_seed
            )
        perturb = Perturbation.load(config_dir / "tasks" / "candidates.yaml")
        return cls(
            exp,
            tier,
            sim,
            perturb if tier.heads else perturb.usual(),
            Holes.load(config_dir / "utility", iron_credit=bool(exp.iron_credit)),
            SpecKnowledge.load(config_dir / "tasks" / "specs_known.yaml"),
            ClubEffects.load(config_dir / "prior" / "club_effects.yaml"),
            HeadPrior.load(config_dir / "prior" / "heads.yaml"),
            Years.load(config_dir / "tasks" / "years.yaml"),
            SessionPrior.load(config_dir / "prior" / "session.yaml").cold(tier.cold_start),
            Dropping.load(config_dir / "tasks" / "dropped.yaml"),
            gaussian,
        )

    def shard(self, shard: int) -> TaskBatch:
        exp = self.experiment
        g = make_generator(exp.seed, shard)
        slots = list(exp.slots)
        weights = torch.tensor(list(exp.slots.values()), dtype=torch.float64)
        slot = torch.multinomial(weights, exp.tasks_per_shard, replacement=True, generator=g)
        parts = []
        for i, name in enumerate(slots):
            m = int((slot == i).sum())
            if m:
                part = self._slot(name, m, g)
                parts.append(dataclasses.replace(part, slot=torch.full((m,), i)))
        batch = TaskBatch.cat(parts)
        return batch[torch.randperm(batch.n, generator=g)]

    def read(
        self, shots: Shots, loft: torch.Tensor, reference: ClubSpec, kind: str, g: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Readings (m, k, C), their states, and each session's device, an index into
        `device_names`."""
        m, k = loft.shape
        if self.tier.readings == "devices":
            d: Devices = self.sim.readings.draw(m, g, self.tier.monitors)
            r = self.sim.read(shots, d, loft, kind, g)
            return r.values, r.state, d.name
        names = list(self.tier.monitors)
        weight = torch.tensor(list(self.tier.monitors.values()), dtype=torch.float64)
        local = torch.multinomial(weight, m, replacement=True, generator=g)
        values = torch.zeros(m, k, len(CHANNELS), dtype=torch.float64)
        state = torch.zeros(m, k, len(CHANNELS), dtype=torch.long)
        for j, name in enumerate(names):
            idx = (local == j).nonzero(as_tuple=True)[0]
            if len(idx):
                sub: Shots = tree_map(lambda t, idx=idx: t[idx], shots)
                r = self.sim.measure(sub, name, g, reference)
                values[idx], state[idx] = r.values, r.state
        return values, state, torch.tensor([device_names().index(n) for n in names])[local]

    def queries(
        self, golfers: Golfers, slot: str, candidates: list[ClubSpec], g: torch.Generator
    ) -> tuple[torch.Tensor, ...]:
        """Fresh shots with each candidate: targets (m, c, q + reference shots, TARGETS), strokes
        gained (m, c, same shots), the golfer's averages (m, c, 4) over the reference shots, and
        the hole length (drivers) or pins (irons) laid out from them."""
        exp, sim = self.experiment, self.sim
        m = golfers.n
        q, n_ref = exp.query_shots, exp.reference_shots
        outcome = []
        for club in candidates:
            f = sim.swing(golfers, slot, q + n_ref, g, club).flight
            outcome.append(torch.stack([f.carry, f.total, f.lateral, f.total_lateral], dim=-1))
        outcome = torch.stack(outcome, dim=1)  # (m, c, q + n_ref, 4)
        mean = outcome[:, :, q:].mean(2)  # the golfer's averages with each club
        if slot == "driver":
            pick = torch.randint(len(self.holes.driver_multiple), (m,), generator=g)
            hole = self.holes.driver_multiple[pick] * mean[:, 0, 1]
            pin = torch.full((m, len(candidates)), torch.nan, dtype=torch.float64)
        else:
            hole = torch.full((m,), torch.nan, dtype=torch.float64)
            pin = mean[..., 1]
        sg = self.score(slot, outcome[..., 1], outcome[..., 3], mean, hole, pin)
        targets = torch.cat([outcome, sg[..., None]], dim=-1)
        assert targets.shape[-1] == len(TARGETS)
        return targets, sg, mean, hole, pin

    def score(
        self,
        slot: str,
        total: torch.Tensor,
        total_lateral: torch.Tensor,
        mean: torch.Tensor,
        hole: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        """Strokes gained of shots (m, c, s) on the task's layout: the hole (m,) for drivers, the
        pins (m, c) for irons, and the aim from the golfer's averages (m, c, 4)."""
        across = total_lateral + self.holes.aim(mean[..., 3])[..., None]
        if slot == "driver":
            return self.holes.tee_shot(hole[:, None, None], total, across)
        pin_a = pin[:, :1].expand_as(pin)
        return self.holes.iron_shot(pin_a[..., None], pin[..., None], total, across)

    def truth(
        self,
        golfers: Golfers,
        slot: str,
        candidates: list[ClubSpec],
        layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        g: torch.Generator,
        chunk: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expected strokes gained (m, c) over truth_shots shots per candidate, the standard
        error of each pairwise difference (m, c, c), and average carry (m, c) over the same shots.

        Every candidate gets the same random draws, and the layout (the aim with each club, the
        iron pins, the driver hole's length) is taken from these shots' own averages instead of
        the 64 reference shots', so the truth does not carry their noise: a candidate identical
        to club A ties with it exactly. `layout` is the task's (mean, hole, pin)."""
        n = self.experiment.truth_shots
        parts = []
        done = 0
        while done < n:
            size = min(chunk, n - done)
            state = g.get_state()
            outcome = []
            for club in candidates:
                g.set_state(state)
                f = self.sim.swing(golfers, slot, size, g, club).flight
                outcome.append(torch.stack([f.total, f.total_lateral, f.carry], dim=-1))
            parts.append(torch.stack(outcome, dim=1))  # (m, c, size, 3)
            done += size
        shots = torch.cat(parts, dim=2)
        ref_mean, hole, _ = layout
        mean = torch.zeros_like(ref_mean)
        mean[..., 1], mean[..., 3] = shots[..., 0].mean(-1), shots[..., 1].mean(-1)
        hole = hole * mean[:, 0, 1] / ref_mean[:, 0, 1]  # the same multiple of club A's average
        pin = mean[..., 1] if slot != "driver" else torch.full_like(mean[..., 1], torch.nan)
        sg = self.score(slot, shots[..., 0], shots[..., 1], mean, hole, pin)  # (m, c, n)
        diff = sg[:, :, None] - sg[:, None, :]
        return sg.mean(-1), diff.std(-1) / n**0.5, shots[..., 2].mean(-1)

    def _slot(self, slot: str, m: int, g: torch.Generator) -> TaskBatch:
        exp, sim = self.experiment, self.sim
        reference = sim.catalogue[slot]
        kind = "driver" if slot == "driver" else "iron"
        if self.gaussian is not None:
            golfers = self.gaussian.sample(m, kind, g)
        elif self.tier.strong_share > 0:
            # Some golfers are strong players whatever the population says, so that long hitters
            # are common enough to learn from (A-135).
            low, high = self.tier.strong_handicap
            u = torch.rand(m, 2, generator=g, dtype=torch.float64)
            handicap = torch.where(
                u[:, 0] < self.tier.strong_share, low + (high - low) * u[:, 1], torch.nan
            )
            golfers = sim.population.sample(m, g, handicap=handicap)
        else:
            golfers = sim.population.sample(m, g)
        if not self.tier.mishits:
            golfers = dataclasses.replace(golfers, fat_log_loss_10mm=0.0)
            far = torch.tensor(1.0, dtype=torch.float64)  # 1 m: no strike reaches an edge
            reference = reference.with_(edge_low=-far, edge_high=far)

        # The golfer's own club: a head of some year, adjusted.
        head_a = reference
        if self.tier.heads:
            head_a = self.heads.draw(reference, self.years.own(m, g), kind, g)
        club_a = self.perturb(head_a, m, self.perturb.p_club_a, g)
        candidates = [club_a] + [
            self.perturb(club_a, m, self.perturb.p_candidate, g) for _ in range(exp.candidates - 1)
        ]
        second = self.perturb(club_a, m, self.perturb.p_candidate, g)
        mix = SessionMix.from_experiment(exp)
        probe = self.perturb.probe(club_a, m, mix.probe_multiple, g)

        others = [second, probe, *candidates[1:]]
        same_head = torch.ones(m, 1 + len(others), dtype=torch.bool)
        if self.tier.club_effects:
            same_head[:, 1:] = torch.rand(m, len(others), generator=g) < self.knowledge.same_head
            if self.tier.year_gap > 0:
                same_head[:, 1:] = False
            if self.tier.heads:  # another head is of its own year, with all that brings
                def year() -> torch.Tensor:
                    if self.tier.year_gap > 0:
                        return self.years.apart(head_a.year, self.tier.year_gap, g)
                    return self.years.other(m, g)

                others = [
                    self.perturb.floored(
                        rehead(club, head_a, self.heads.draw(reference, year(), kind, g),
                               ~same_head[:, j])
                    )
                    for j, club in enumerate(others, 1)
                ]  # fmt: skip
            others = [
                self.effects.apply(club, ~same_head[:, j], kind, g)
                for j, club in enumerate(others, 1)
            ]
            candidates = [club_a, *others[2:]]

        # Context: club A's shots first, then the other clubs', in the order of `clubs`.
        clubs = [club_a, *others]
        design, n_shots = mix.draw(m, exp.candidates, g)
        k_max = mix.max_shots(exp.candidates)
        k = n_shots.sum(1)
        row = torch.arange(k_max)
        in_context = row < k[:, None]
        club_of = torch.zeros(m, k_max, dtype=torch.long)
        shot_of = torch.zeros(m, k_max, dtype=torch.long)
        for i in range(m):
            c = torch.repeat_interleave(torch.arange(len(clubs)), n_shots[i])
            club_of[i, : len(c)] = c
            shot_of[i, : len(c)] = torch.cat([torch.arange(int(x)) for x in n_shots[i]])
        # What the session does to its shots, and where each falls in it. Queries get none of it.
        session = self.session.draw(golfers, n_shots, g) if self.tier.session else None
        order = None
        if session is not None:
            told = self.session.order_known(m, g)[:, None] & in_context
            order = torch.where(told, session.place(club_of, shot_of), 0)
        parts = [
            sim.swing(golfers, slot, int(n), g, club, None if session is None else
                      session.shift(j, int(n)))
            if (n := n_shots[:, j].max()) > 0 else None
            for j, club in enumerate(clubs)
        ]  # fmt: skip
        shots = assemble(parts, club_of, shot_of)
        two = ((club_of != 0) & in_context).any(1)

        specs = torch.stack([spec_features(c, m, slot) for c in clubs], 1)  # (m, clubs, F)
        loft = torch.stack([c.loft.expand(m) for c in clubs], 1).gather(1, club_of)
        seen = shots
        if self.tier.heads:  # a monitor reads club speed a little differently on another head
            sd = sim.readings.behavior["club_speed_head_sd"].sample_si((m, 1), g)
            z = torch.randn(m, len(clubs), generator=g, dtype=torch.float64)
            factor = torch.exp(torch.where(same_head, 0.0, sd * z)).gather(1, club_of)
            seen = dataclasses.replace(shots, delivery=dataclasses.replace(
                shots.delivery, club_speed=shots.delivery.club_speed * factor))  # fmt: skip
        values, state, monitor = self.read(seen, loft, reference, kind, g)
        state = state * in_context[..., None]
        if self.tier.ragged > 0:  # one club's shots lack a group of readings the others have
            u = torch.rand(m, 2, generator=g, dtype=torch.float64)
            hit = n_shots > 0
            # One of the clubs that were hit, evenly, in sessions with two or more of them.
            pick = torch.rand(m, len(clubs), generator=g, dtype=torch.float64)
            club = torch.where(hit, pick, -1.0).argmax(1)
            group = (u[:, 0] * len(GROUPS)).long()
            lost = torch.zeros(m, len(CHANNELS), dtype=torch.bool)
            for i, channels in enumerate(GROUPS.values()):
                lost[:, at(*channels)] = (group == i)[:, None]
            on = (u[:, 1] < self.tier.ragged) & (hit.sum(1) > 1)
            rows = (club_of == club[:, None]) & on[:, None]
            state = torch.where(rows[..., None] & lost[:, None, :], 0, state)
        said = None
        if self.tier.dropped is not None:
            # Its own random stream, so that the same seed gives the same golfers, shots and
            # outcomes whatever was deleted.
            digest = hashlib.sha256(b"dropped" + g.get_state().numpy().tobytes()).digest()
            g_drop = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
            shares = torch.tensor([self.tier.dropped[k] for k in ("share", "uneven", "told")])
            u = torch.rand(m, 4, generator=g_drop, dtype=torch.float64)
            deletes, uneven, told = (u[:, :3] < shares).T
            bad = self.dropping.bad(values, state > 0, club_of, in_context, g_drop)
            bad &= in_context & deletes[:, None] & ~(uneven[:, None] & (club_of == 0))
            in_context = in_context & ~bad
            counted, each = self.tier.dropped["counted"], self.tier.dropped["each"]
            # One answer for the session means every club, as in a typed session, so a fitter who
            # spared the golfer's own club answers club by club.
            by_club = uneven | (u[:, 3] < counted + each)
            said = what_is_said(bad, club_of, told, u[:, 3] < counted, by_club)
            if order is not None:
                order = renumbered(order, in_context)
            # The remaining shots close up, as a session's rows always come first.
            up = (~in_context).long().argsort(dim=1, stable=True)
            in_context, club_of = in_context.gather(1, up), club_of.gather(1, up)
            order = None if order is None else order.gather(1, up)
            values, state = (x.gather(1, up[..., None].expand_as(x)) for x in (values, state))
            state = state * in_context[..., None]
            said = torch.where(in_context, said.gather(1, up), UNSAID)
        known = self.knowledge.draw(m, len(clubs), g) if self.tier.specs == "partial" else None
        # Club A is number 0; the others' numbers mean nothing, so they are shuffled.
        number = 1 + torch.rand(m, len(clubs) - 1, generator=g).argsort(-1)
        number = torch.cat([torch.zeros(m, 1, dtype=torch.long), number], 1)
        number = torch.where((n_shots > 0) | (torch.arange(len(clubs)) == 0), number, -1)
        rows = encode_clubs(specs, known, same_head, number)
        shot_clubs = rows[torch.arange(m)[:, None], club_of] * in_context[..., None]
        context = encode_context(shot_clubs, values, state, order, said)
        query = rows[:, [0, *range(3, len(clubs))]]

        # Queries: true outcomes of fresh shots with each candidate, and their strokes gained.
        targets, sg, mean, hole, pin = self.queries(golfers, slot, candidates, g)
        q = exp.query_shots
        true_sg = true_sg_diff_se = true_carry = None
        if exp.truth_shots:
            digest = hashlib.sha256(g.get_state().numpy().tobytes()).digest()
            g_truth = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
            true_sg, true_sg_diff_se, true_carry = self.truth(
                golfers, slot, candidates, (mean, hole, pin), g_truth
            )

        return TaskBatch(
            context=context,
            context_mask=in_context,
            query=query,
            targets=targets[:, :, :q],
            expected_sg=sg[:, :, q:].mean(-1),
            reference_mean=mean,
            slot=torch.zeros(m, dtype=torch.long),
            monitor=monitor,
            two_clubs=two,
            session=design,
            handicap=golfers.handicap,
            female=golfers.female,
            hole_length=hole,
            pin=pin,
            latent=latents(golfers, sim.population.base_shot_sd(), kind),
            true_sg=true_sg,
            true_sg_diff_se=true_sg_diff_se,
            true_carry=true_carry,
        )
