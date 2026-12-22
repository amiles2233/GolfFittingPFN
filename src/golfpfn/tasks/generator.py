"""Synthetic fitting tasks drawn from the prior.

A task is one golfer at one slot (driver or an iron). The golfer brings club A, a variant of the
catalogue reference for the slot, and hits 10 to 25 shots on one monitor; in a fifth of tasks the
last third of those shots are with a second club. The queries are candidate clubs, variants of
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
from golfpfn.sim.measurement import CHANNELS, MONITORS
from golfpfn.sim.pipeline import Shots, Simulator
from golfpfn.sim.tier_s import GaussianPopulation, latents
from golfpfn.tasks.encoding import encode_context, spec_features
from golfpfn.tasks.schema import TARGETS, TaskBatch
from golfpfn.utility.holes import Holes

PERTURBED = ("loft", "lie", "length", "head_mass", "shaft_mass")
MAX_FLEX = 2.0  # flex steps run R = 0, S = 1, X = 2 (configs/prior/clubs.yaml)


@dataclass(frozen=True)
class Tier:
    name: str
    flight: str  # "ode", "emulator" (ODE outside its domain) or "emulator_only" (clamped)
    mishits: bool
    monitors: dict[str, float]
    population: str = "full"  # or "gaussian" (sim/tier_s.py)
    population_draws: int = 0
    population_seed: int = 0

    @classmethod
    def load(cls, name: str, directory: Path = CONFIG_DIR / "tasks") -> "Tier":
        raw = load_yaml(directory / f"{name}.yaml")
        tier = cls(**raw)
        if tier.flight not in ("ode", "emulator", "emulator_only"):
            raise ValueError(f"{name}: unknown flight model {tier.flight!r}")
        if tier.population not in ("full", "gaussian"):
            raise ValueError(f"{name}: unknown population {tier.population!r}")
        if set(tier.monitors) - set(MONITORS):
            raise ValueError(
                f"{name}: unknown monitors {sorted(set(tier.monitors) - set(MONITORS))}"
            )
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
    reference: dict[str, int | str] | None = None
    # Settings for training a PFN on these tasks (models/pfn/train.py).
    training: dict[str, int | float | str | bool] | None = None
    # Evaluation sets: shots per candidate behind true_sg (0 for none).
    truth_shots: int = 0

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

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "tasks" / "candidates.yaml") -> "Perturbation":
        tables = {k: t.si for k, t in load_tables(path).items()}
        p = tables.pop("p_change")
        sd = {f: tables[f"{f}_change_sd"] for f in PERTURBED}
        return cls(p_club_a=p["club_a"], p_candidate=p["candidate"], sd=sd)

    def __call__(self, club: ClubSpec, n: int, p: float, generator: torch.Generator) -> ClubSpec:
        """n variants of `club` (shape () or (n,)): each field changes with probability p."""
        kind = "driver" if bool(club.is_driver.reshape(-1)[0]) else "iron"
        changes: dict[str, torch.Tensor] = {}
        for name in PERTURBED:
            on = torch.rand(n, generator=generator, dtype=torch.float64) < p
            step = torch.randn(n, generator=generator, dtype=torch.float64) * self.sd[name][kind]
            changes[name] = getattr(club, name) + torch.where(on, step, 0.0)
        on = torch.rand(n, generator=generator, dtype=torch.float64) < p
        up = torch.rand(n, generator=generator, dtype=torch.float64) < 0.5
        flex = club.shaft_flex + torch.where(on, torch.where(up, 1.0, -1.0), 0.0)
        changes["shaft_flex"] = flex.clamp(0.0, MAX_FLEX)
        expanded = {f.name: getattr(club, f.name).expand(n) for f in dataclasses.fields(club)}
        return ClubSpec(**(expanded | changes))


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
        return cls(
            exp,
            tier,
            sim,
            Perturbation.load(config_dir / "tasks" / "candidates.yaml"),
            Holes.load(config_dir / "utility"),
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
        start = pin if self.holes.iron_distance_credit else pin[:, :1].expand_as(pin)
        return self.holes.approach(start[..., None], pin[..., None], total, across)

    def truth(
        self,
        golfers: Golfers,
        slot: str,
        candidates: list[ClubSpec],
        layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        g: torch.Generator,
        chunk: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expected strokes gained (m, c) over truth_shots shots per candidate, and the standard
        error of each pairwise difference (m, c, c).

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
                outcome.append(torch.stack([f.total, f.total_lateral], dim=-1))
            parts.append(torch.stack(outcome, dim=1))  # (m, c, size, 2)
            done += size
        shots = torch.cat(parts, dim=2)
        ref_mean, hole, _ = layout
        mean = torch.zeros_like(ref_mean)
        mean[..., 1], mean[..., 3] = shots[..., 0].mean(-1), shots[..., 1].mean(-1)
        hole = hole * mean[:, 0, 1] / ref_mean[:, 0, 1]  # the same multiple of club A's average
        pin = mean[..., 1] if slot != "driver" else torch.full_like(mean[..., 1], torch.nan)
        sg = self.score(slot, shots[..., 0], shots[..., 1], mean, hole, pin)  # (m, c, n)
        diff = sg[:, :, None] - sg[:, None, :]
        return sg.mean(-1), diff.std(-1) / n**0.5

    def _slot(self, slot: str, m: int, g: torch.Generator) -> TaskBatch:
        exp, sim = self.experiment, self.sim
        reference = sim.catalogue[slot]
        kind = "driver" if slot == "driver" else "iron"
        if self.gaussian is None:
            golfers = sim.population.sample(m, g)
        else:
            golfers = self.gaussian.sample(m, kind, g)
        if not self.tier.mishits:
            golfers = dataclasses.replace(golfers, fat_speed_log_per_height=0.0)
            far = torch.tensor(1.0, dtype=torch.float64)  # 1 m: no strike reaches an edge
            reference = reference.with_(edge_low=-far, edge_high=far)

        club_a = self.perturb(reference, m, self.perturb.p_club_a, g)
        candidates = [club_a] + [
            self.perturb(club_a, m, self.perturb.p_candidate, g) for _ in range(exp.candidates - 1)
        ]
        second = self.perturb(club_a, m, self.perturb.p_candidate, g)

        # Context: k shots, the last third with the second club in two-club tasks.
        k_max = exp.context_shots[1]
        low, high = exp.context_shots
        k = torch.randint(low, high + 1, (m,), generator=g)
        two = torch.rand(m, generator=g, dtype=torch.float64) < exp.p_two_clubs
        row = torch.arange(k_max)
        in_context = row < k[:, None]
        with_second = two[:, None] & (row >= (k - k // 3)[:, None]) & in_context
        shots = sim.swing(golfers, slot, k_max, g, club_a)
        if two.any():
            shots_b = sim.swing(golfers, slot, k_max, g, second)
            shots = tree_map2(
                lambda a, b: torch.where(
                    with_second.reshape(*with_second.shape, *[1] * (a.dim() - 2)), b, a
                ),
                shots,
                shots_b,
            )

        names = list(self.tier.monitors)
        mix = torch.tensor(list(self.tier.monitors.values()), dtype=torch.float64)
        monitor_local = torch.multinomial(mix, m, replacement=True, generator=g)
        monitor = torch.tensor([MONITORS.index(n) for n in names])[monitor_local]
        values = torch.zeros(m, k_max, len(CHANNELS), dtype=torch.float64)
        mask = torch.zeros(m, k_max, len(CHANNELS), dtype=torch.bool)
        for j, name in enumerate(names):
            idx = (monitor_local == j).nonzero(as_tuple=True)[0]
            if len(idx):
                sub: Shots = tree_map(lambda t, idx=idx: t[idx], shots)
                r = sim.measure(sub, name, g, reference)
                values[idx] = r.values
                mask[idx] = r.mask.expand(len(idx), k_max, len(CHANNELS))
        mask = mask & in_context[..., None]
        spec_a, spec_b = spec_features(club_a, m, slot), spec_features(second, m, slot)
        spec = torch.where(with_second[..., None], spec_b[:, None, :], spec_a[:, None, :])
        context = encode_context(spec, monitor, values, mask)

        # Queries: true outcomes of fresh shots with each candidate, and their strokes gained.
        targets, sg, mean, hole, pin = self.queries(golfers, slot, candidates, g)
        q = exp.query_shots
        true_sg = true_sg_diff_se = None
        if exp.truth_shots:
            digest = hashlib.sha256(g.get_state().numpy().tobytes()).digest()
            g_truth = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
            true_sg, true_sg_diff_se = self.truth(
                golfers, slot, candidates, (mean, hole, pin), g_truth
            )

        return TaskBatch(
            context=context,
            context_mask=in_context,
            query=torch.stack([spec_features(c, m, slot) for c in candidates], dim=1),
            targets=targets[:, :, :q],
            expected_sg=sg[:, :, q:].mean(-1),
            reference_mean=mean,
            slot=torch.zeros(m, dtype=torch.long),
            monitor=monitor,
            two_clubs=two,
            handicap=golfers.handicap,
            female=golfers.female,
            hole_length=hole,
            pin=pin,
            latent=latents(golfers, sim.population.base_shot_sd(), kind),
            true_sg=true_sg,
            true_sg_diff_se=true_sg_diff_se,
        )
