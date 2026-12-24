"""How much session does a fitting need? (docs/design.md, "Session size")

The golfers, clubs and truth are those of an existing evaluation set (by default the Phase 5
reference tasks): each task's true latent vector rebuilds its golfer exactly
(`golfers_from_latent`), its query rows are the candidates (the first is club A), and its
`true_sg` is each candidate's true expected strokes gained. Only the session changes. A design
says how many shots the golfer hits with each club:

- `a`: shots with club A;
- `probe`: shots with a probe club, club A with every spec field moved by `probe.multiple`
  candidate-change sds and the flex one step (down if already at X), a club a fitter would hand
  over to see how the golfer reacts to a change, not a candidate;
- `candidates`: shots with each candidate other than club A.

Shots are hit in that order and measured in one camera session (one per-session offset), as the
Tier S reference model assumes. The Tier S reference posterior is fitted to each session, and its
pick is the candidate with the highest posterior expected strokes gained, with the hole laid out
from many shots of each posterior golfer (the "ideal layout" rule of Phase 5, the definition of the
truth). The plain-average baseline (`plain_pick`) picks from the same session by averaging each
club's own shots, scored where they finished. Every (task, design) pair has its own random
stream, make_generator(seed, design index, task), so adding a design leaves the others' sessions
unchanged.
"""

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from golfpfn.config import load_yaml
from golfpfn.rng import make_generator
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.measurement import MONITORS
from golfpfn.tasks.encoding import encode_context, spec_features
from golfpfn.tasks.generator import MAX_FLEX, PERTURBED, Generator, tree_map2
from golfpfn.tasks.schema import TaskBatch


@dataclass(frozen=True)
class Design:
    name: str
    a: int
    probe: int = 0
    candidates: int = 0  # shots with each candidate other than club A

    def shots(self, n_candidates: int) -> int:
        return self.a + self.probe + self.candidates * (n_candidates - 1)


@dataclass(frozen=True)
class Study:
    tasks_from: str  # experiment whose saved tasks are reused
    run: str  # its run folder under runs/
    seed: int
    tasks: int
    probe_multiple: float
    designs: tuple[Design, ...]
    reference: dict[str, Any]
    decision_shots: int

    @classmethod
    def load(cls, path: Path) -> "Study":
        raw = load_yaml(path)
        designs = tuple(Design(name, **spec) for name, spec in raw["designs"].items())
        return cls(
            tasks_from=raw["tasks_from"],
            run=raw["run"],
            seed=raw["seed"],
            tasks=raw["tasks"],
            probe_multiple=float(raw["probe"]["multiple"]),
            designs=designs,
            reference=raw["reference"],
            decision_shots=raw["decision_shots"],
        )


def probe_club(gen: Generator, club_a: ClubSpec, slot: str, multiple: float) -> ClubSpec:
    """Club A with every perturbed field moved up by `multiple` candidate-change sds, and the
    flex one step stiffer (softer if club A is already X)."""
    kind = "driver" if slot == "driver" else "iron"
    sd = gen.perturb.sd
    moved = {f: getattr(club_a, f) + multiple * sd[f][kind] for f in PERTURBED}
    flex = club_a.shaft_flex
    moved["shaft_flex"] = torch.where(flex + 1 <= MAX_FLEX, flex + 1, flex - 1)
    return club_a.with_(**moved)


def swings(
    gen: Generator,
    latent: torch.Tensor,
    query: torch.Tensor,
    design: Design,
    probe_multiple: float,
    g: torch.Generator,
) -> tuple[str, list[ClubSpec], list[tuple[ClubSpec, int]], Any]:
    """The session's shots before measurement: the slot, the candidate clubs, the clubs hit in
    order with their shot counts, and the shots (1 golfer, k shots)."""
    from golfpfn.models.bayes.tier_s import golfers_from_latent, query_clubs

    golfers = golfers_from_latent(gen, latent[None])
    slot, clubs = query_clubs(query, gen.sim.catalogue)
    groups = [(clubs[0], design.a)]
    if design.probe:
        groups.append((probe_club(gen, clubs[0], slot, probe_multiple), design.probe))
    if design.candidates:
        groups += [(club, design.candidates) for club in clubs[1:]]
    shots = None
    for club, n in groups:
        s = gen.sim.swing(golfers, slot, n, g, club)
        shots = s if shots is None else tree_map2(lambda x, y: torch.cat([x, y], 1), shots, s)
    return slot, clubs, groups, shots


def session(
    gen: Generator,
    latent: torch.Tensor,
    query: torch.Tensor,
    design: Design,
    probe_multiple: float,
    g: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One golfer's session under `design`: encoded context (k, features) and row mask (k,)."""
    slot, _, groups, shots = swings(gen, latent, query, design, probe_multiple, g)
    specs = [spec_features(club, 1, slot).expand(n, -1) for club, n in groups]
    far = torch.tensor(1.0, dtype=torch.float64)
    reference = gen.sim.catalogue[slot].with_(edge_low=-far, edge_high=far)
    readings = gen.sim.measure(shots, "camera", g, reference)
    k = sum(n for _, n in groups)
    mask = readings.mask.expand(1, k, readings.values.shape[-1])
    monitor = torch.tensor([MONITORS.index("camera")])
    context = encode_context(torch.cat(specs)[None], monitor, readings.values, mask)
    return context[0], torch.ones(k, dtype=torch.bool)


def plain_average(
    gen: Generator, slot: str, total: list[torch.Tensor], lateral: list[torch.Tensor]
) -> torch.Tensor:
    """Average strokes gained of each candidate's own shots (c,), the first candidate club A.

    `total` and `lateral` hold, per candidate, where its shots finished (any number of shots
    each). The layout follows `Generator.score` and `Generator.truth`, with each club's averages
    taken from its own shots: the aim allows for the club's average curve, iron pins sit at the
    club's average total (approached from club A's when irons get no distance credit), and a
    drive is scored on every hole multiple of club A's average total, equally weighted, as the
    reference posterior's rule draws them.
    """
    holes = gen.holes
    mean_total = torch.stack([t.mean() for t in total])
    sg = []
    for t, lat, pin in zip(total, lateral, mean_total, strict=True):
        across = lat + holes.aim(lat.mean())
        if slot == "driver":
            length = holes.driver_multiple[:, None] * mean_total[0]
            sg.append(holes.tee_shot(length, t[None], across[None]).mean())
        else:
            start = pin if holes.iron_distance_credit else mean_total[0]
            sg.append(holes.approach(start, pin, t, across).mean())
    return torch.stack(sg)


def plain_pick(
    gen: Generator,
    latent: torch.Tensor,
    query: torch.Tensor,
    design: Design,
    probe_multiple: float,
    g: torch.Generator,
) -> int:
    """The candidate a fitter would pick by averaging each club's own shots in the session, scored
    where they actually finished (no monitor error, so generous to the baseline). Club A when the
    session hits no candidate."""
    if not design.candidates:
        return 0
    slot, clubs, _, shots = swings(gen, latent, query, design, probe_multiple, g)
    f = shots.flight
    start = design.a + design.probe
    edges = [(0, design.a)] + [
        (start + j * design.candidates, start + (j + 1) * design.candidates)
        for j in range(len(clubs) - 1)
    ]
    total = [f.total[0, a:b] for a, b in edges]
    lateral = [f.total_lateral[0, a:b] for a, b in edges]
    return int(plain_average(gen, slot, total, lateral).argmax())


def decide(
    gen: Generator, thin: torch.Tensor, query: torch.Tensor, shots: int, g: torch.Generator
) -> torch.Tensor:
    """Posterior expected strokes gained per candidate (c,) from thinned posterior draws, with the
    layout taken from `shots` shots of each posterior golfer (common random numbers across
    candidates), as `eval.report.against_reference`'s "ideal layout" rule."""
    from golfpfn.models.bayes.tier_s import golfers_from_latent, query_clubs

    gen_d = dataclasses.replace(
        gen, experiment=dataclasses.replace(gen.experiment, truth_shots=shots)
    )
    golfers = golfers_from_latent(gen_d, thin)
    slot, clubs = query_clubs(query, gen_d.sim.catalogue)
    d, c = thin.shape[0], len(clubs)
    hole = torch.full((d,), torch.nan, dtype=torch.float64)
    if slot == "driver":
        m = gen_d.holes.driver_multiple
        hole = m[torch.randint(len(m), (d,), generator=g)].double()
    ones = torch.ones(d, c, 4, dtype=torch.float64)
    mean_sg, _ = gen_d.truth(golfers, slot, clubs, (ones, hole, None), g)
    return mean_sg.mean(0)


_STATE: dict = {}


def init_worker(study: str) -> None:
    torch.set_num_threads(1)
    from golfpfn.models.bayes.tier_s import ReferenceModel
    from golfpfn.tasks.run import load_run

    st = Study.load(Path(study))
    gen = Generator.load(Path("configs/experiments") / f"{st.tasks_from}.yaml")
    _STATE.update(
        study=st,
        generator=gen,
        model=ReferenceModel.for_generator(gen),
        batch=load_run(Path("runs") / st.run, tasks=st.tasks),
    )


def fit(job: tuple[int, int]) -> dict:
    """Fit the reference posterior to task `i`'s session under design `j`, and pick."""
    from golfpfn.models.bayes.tier_s import TaskInputs, diagnostics, latent_draws

    j, i = job
    st: Study = _STATE["study"]
    gen: Generator = _STATE["generator"]
    batch: TaskBatch = _STATE["batch"]
    model = _STATE["model"]
    design = st.designs[j]
    context, mask = session(
        gen, batch.latent[i], batch.query[i], design, st.probe_multiple,
        make_generator(st.seed, j, i),
    )  # fmt: skip
    task = TaskInputs.from_context(context, mask)
    t0 = time.perf_counter()
    model.compiled(task.k)
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    seed = int(torch.randint(2**31 - 1, (1,), generator=make_generator(st.seed, 100 + j, i)))
    ref = st.reference
    trace = model.sample(
        task, seed=seed, draws=ref["draws"], tune=ref["tune"], chains=ref["chains"],
        adaptation=ref["adaptation"], **ref.get("sampler", {}),
    )  # fmt: skip
    sample_s = time.perf_counter() - t0
    latent = latent_draws(trace)
    thin = latent[torch.linspace(0, len(latent) - 1, ref["rank_draws"]).round().long()]
    t0 = time.perf_counter()
    esg = decide(gen, thin, batch.query[i], st.decision_shots, make_generator(st.seed, 200 + j, i))
    return {
        "design": j,
        "task": i,
        "k": task.k,
        "compile_s": compile_s,
        "sample_s": sample_s,
        "decide_s": time.perf_counter() - t0,
        **diagnostics(trace),
        "esg": esg,
        "pick": int(esg.argmax()),
        "latent_mean": latent.mean(0),
        "latent_sd": latent.std(0),
    }
