"""Reference posterior for Tier S: the exact Bayesian answer a Tier S PFN is compared with.

One task is one golfer. Its latent variables are the golfer's vector (`sim/tier_s.GOLFER`), lie
error and adaptation coefficients, and every context shot's delivery. Its data are the camera's
readings of those shots and the club behind each one. The generative model is Tier S exactly:

    golfer ~ N(mean_kind, cov_kind)        lie, adaptation ~ their priors
    shot j ~ N(mean(golfer, adaptation, club j), diag(s_j) R diag(s_j)),  speed on a log scale
    reading ~ truth(shot j) + per-session offset + per-shot error

The per-session offsets are integrated out: for each channel, a session's errors are jointly
Gaussian with covariance shot_sd^2 I + bias_sd^2 11'. Carry and lateral are left out because the
camera computes them from its own ball readings, so they add nothing. The camera also clamps ball
speed at 1 m/s and spin at 0; Tier S shots never come near either, and the model ignores the clamps.

The functions that build the means and the readings take an `ops` argument and run on torch and
on PyTensor (`golfpfn.backend`). The torch path is tested against the simulator, and the PyTensor
path against the torch path, so the model and the task generator cannot drift apart.

The posterior predictive for a candidate club reuses the task generator's own query simulation
(`Generator.queries`) on golfers rebuilt from posterior draws.
"""

import dataclasses
from dataclasses import dataclass, fields
from math import log, pi
from typing import Any

import numpy as np
import torch

from golfpfn.backend import TORCH, PytensorOps
from golfpfn.sim.club import ClubSpec
from golfpfn.sim.delivery import speed_response
from golfpfn.sim.impact import Delivery, ImpactParams, impact, spin_axis, spin_rate
from golfpfn.sim.measurement import CHANNELS, Monitor
from golfpfn.sim.tier_s import GOLFER, GaussianPopulation
from golfpfn.tasks.encoding import SPEC_FIELDS, decode_context

# Camera channels in the likelihood: all but carry and lateral, which it computes itself.
OBSERVED = tuple(c for c in CHANNELS if c not in ("carry", "lateral", "apex"))
CLUB_FIELDS = tuple(f.name for f in fields(ClubSpec))
SHOT_SPEC = (
    "loft", "lie", "length", "head_mass", "shaft_mass", "shaft_flex", "face_address", "cg_toe",
)  # fmt: skip
EDGE = 1.0  # m: Tier S faces have no edges a strike can reach (tasks/generator.py)


def slot_of(number: float) -> str:
    return "driver" if round(number) == 1 else f"{round(number)}i"


@dataclass(frozen=True)
class Constants:
    """Everything the likelihood needs that is the same for every task."""

    iron7_length: float
    iron7_loft: float
    iron_speed_log_per_length: float
    iron_attack_per_length: float
    iron_loft_per_static_loft: float
    iron_strike_scale: float
    speed_length_knee: float
    inertia_butt_offset: float
    inertia_grip_radius: float
    adaptation: tuple[str, ...]
    adaptation_mean: np.ndarray
    adaptation_sd: np.ndarray
    lie_mean: float
    lie_sd: float
    base_sd: np.ndarray  # (7,) shot-to-shot sd at log scale 0
    corr_chol: np.ndarray  # (7, 7)
    shot_sd: np.ndarray  # (len(OBSERVED),) camera error per shot
    bias_sd: np.ndarray  # (len(OBSERVED),) camera offset per session
    impact: ImpactParams

    @classmethod
    def build(
        cls, gaussian: GaussianPopulation, iron7: ClubSpec, camera: Monitor, params: ImpactParams
    ) -> "Constants":
        pop = gaussian.full

        def si(name: str) -> float:
            return pop.params[name].si

        names = tuple(pop.adaptation)
        for name in (*names, "lie_error_mean"):
            spec = (pop.adaptation | pop.params)[name].spec
            if spec.dist != "normal":
                raise ValueError(f"{name}: the reference model assumes a normal prior")
        lie = pop.params["lie_error_mean"]
        return cls(
            iron7_length=float(iron7.length),
            iron7_loft=float(iron7.loft),
            iron_speed_log_per_length=si("iron_speed_log_per_length"),
            iron_attack_per_length=si("iron_attack_per_length"),
            iron_loft_per_static_loft=si("iron_loft_per_static_loft"),
            iron_strike_scale=si("iron_strike_scale"),
            speed_length_knee=si("speed_length_knee"),
            inertia_butt_offset=si("inertia_butt_offset"),
            inertia_grip_radius=si("inertia_grip_radius"),
            adaptation=names,
            adaptation_mean=np.array([pop.adaptation[k].spec.mean * pop.adaptation[k].to_si
                                      for k in names]),
            adaptation_sd=np.array([pop.adaptation[k].spec.sd * pop.adaptation[k].to_si
                                    for k in names]),
            lie_mean=lie.spec.mean * lie.to_si,
            lie_sd=lie.spec.sd * lie.to_si,
            base_sd=gaussian.base_sd.numpy(),
            corr_chol=torch.linalg.cholesky(gaussian.corr).numpy(),
            shot_sd=np.array([camera.shot_sd[c] for c in OBSERVED]),
            bias_sd=np.array([camera.bias_sd[c] for c in OBSERVED]),
            impact=params,
        )  # fmt: skip


def shot_means(
    golfer: Any,
    lie: Any,
    adaptation: dict[str, Any],
    spec: dict[str, Any],
    reference: dict[str, Any],
    c: Constants,
    ops: Any = TORCH,
) -> tuple[Any, Any, Any]:
    """One golfer's mean delivery for each shot's club: (k, 7) in SHOT_CHANNELS order with speed
    as a log, the sd of each channel (k, 7), and the lie error (k,). Mirrors
    `sim.delivery.mean_delivery` and `deliver` for a Tier S golfer (`GaussianPopulation.golfers`).

    `golfer` has shape (len(GOLFER),); `spec` holds SHOT_SPEC fields of shape (k,), `reference`
    the slot's reference club (CLUB_FIELDS, scalars).
    """
    v = {name: golfer[i] for i, name in enumerate(GOLFER)}
    a = adaptation
    reference = {f: ops.asarray(x) for f, x in reference.items()}
    spec = {f: ops.asarray(x) for f, x in spec.items()}
    iron = 1.0 - reference["is_driver"]
    from_iron7 = iron * (reference["length"] - c.iron7_length)
    speed = ops.exp(v["speed_log"]) * ops.exp(c.iron_speed_log_per_length * from_iron7)
    attack = v["attack"] + c.iron_attack_per_length * from_iron7
    loft = v["loft"] + iron * c.iron_loft_per_static_loft * (reference["loft"] - c.iron7_loft)

    d = {f: spec[f] - reference[f] for f in SHOT_SPEC}
    dl, dh, ds, df = d["length"], d["head_mass"], d["shaft_mass"], d["shaft_flex"]
    parts = ("length", "head_mass", "shaft_mass", "grip_mass")
    response = speed_response(
        a,
        {f: spec[f] if f in spec else reference[f] for f in parts},
        {f: reference[f] for f in parts},
        c.speed_length_knee,
        c.inertia_butt_offset,
        c.inertia_grip_radius,
        ops,
    )
    club_speed = speed * ops.exp(response) + a["speed_per_flex"] * df
    mean = ops.stack(
        [
            ops.log(club_speed),
            attack
            + a["attack_per_length"] * dl
            + a["attack_per_head_mass"] * dh
            + a["attack_per_shaft_mass"] * ds,
            v["path"] + a["path_per_length"] * dl,
            v["face"]
            + a["face_per_length"] * dl
            + a["face_per_head_mass"] * dh
            + a["face_per_flex"] * df
            + a["face_passthrough"] * d["face_address"]
            + a["face_per_cg_toe"] * d["cg_toe"],
            loft
            + a["loft_passthrough"] * d["loft"]
            + a["loft_per_head_mass"] * dh
            + a["loft_per_shaft_mass"] * ds
            + a["loft_per_flex"] * df,
            v["strike_toe"] + a["strike_toe_per_length"] * dl,
            v["strike_high"] + a["strike_high_per_length"] * dl,
        ],
        -1,
    )
    lie_k = lie + d["lie"] + a["lie_per_length"] * dl

    log_spread = (
        a["dispersion_log_per_length"] * dl
        + a["dispersion_log_per_head_mass"] * dh
        + a["dispersion_log_per_flex"] * df
    )
    contact, control = v["contact_log"], v["control_log"]
    strike = 1.0 - (1.0 - c.iron_strike_scale) * iron
    scale = (
        [ops.exp(contact)] * 2
        + [ops.exp(control)] * 2
        + [ops.exp(contact)]
        + [strike * ops.exp(contact)] * 2
    )
    spread = ops.exp(log_spread)
    sd = ops.stack([s * b * spread for s, b in zip(scale, c.base_sd, strict=True)], -1)
    return mean, sd, lie_k


def readings_truth(
    shots: Any, lie: Any, spec: dict[str, Any], reference: dict[str, Any], c: Constants, ops=TORCH
) -> Any:
    """True values of the OBSERVED channels (k, len(OBSERVED)) for deliveries (k, 7)."""
    delivery = Delivery(
        club_speed=ops.exp(shots[..., 0]),
        attack_angle=shots[..., 1],
        path=shots[..., 2],
        face_angle=shots[..., 3],
        dynamic_loft=shots[..., 4],
        strike_toe=shots[..., 5],
        strike_high=shots[..., 6],
        lie_error=lie,
        turf_loss=ops.zeros_like(shots[..., 0]),
    )
    club = ClubSpec(
        **{f: reference[f] for f in CLUB_FIELDS}
        | {"head_mass": spec["head_mass"], "cg_toe": spec["cg_toe"]}
    )
    launch = impact(delivery, club, c.impact, ops)
    truth = {
        "ball_speed": launch.ball_speed,
        "launch_angle": launch.launch_angle,
        "azimuth": launch.azimuth,
        "spin_rate": spin_rate(launch.spin, ops),
        "spin_axis": spin_axis(launch.spin, launch.launch_angle, launch.azimuth, ops),
        "club_speed": delivery.club_speed,
        "attack_angle": delivery.attack_angle,
        "path": delivery.path,
        "face_angle": launch.contact_face,
        "dynamic_loft": launch.contact_loft,
        "strike_toe": delivery.strike_toe,
        "strike_high": delivery.strike_high,
    }
    return ops.stack([truth[ch] for ch in OBSERVED], -1)


def readings_logp(readings: Any, truth: Any, k: int, c: Constants, ops: Any = TORCH) -> Any:
    """Log density of a session's k readings (k, len(OBSERVED)), per-session offsets integrated."""
    s2, b2 = c.shot_sd**2, c.bias_sd**2
    r = readings - truth
    quad = ops.sum(r**2, 0) / ops.asarray(s2) - ops.sum(r, 0) ** 2 * ops.asarray(
        b2 / (s2 * (s2 + k * b2))
    )
    logdet = float(((k - 1) * np.log(s2) + np.log(s2 + k * b2)).sum())
    return -0.5 * (ops.sum(quad, 0) + logdet + k * len(OBSERVED) * log(2 * pi))


@dataclass(frozen=True)
class TaskInputs:
    """What the reference model conditions on for one task (numpy, SI)."""

    slot: str
    spec: dict[str, np.ndarray]  # SHOT_SPEC fields, (k,)
    readings: np.ndarray  # (k, len(OBSERVED))

    @property
    def k(self) -> int:
        return self.readings.shape[0]

    @property
    def kind(self) -> str:
        return "driver" if self.slot == "driver" else "iron"

    @classmethod
    def from_context(cls, context: torch.Tensor, row_mask: torch.Tensor) -> "TaskInputs":
        """From one task's encoded context (k_max, features) and row mask (k_max,)."""
        d = decode_context(context[row_mask])
        if not d["mask"][:, [CHANNELS.index(ch) for ch in OBSERVED]].all():
            raise ValueError("the Tier S reference model needs every camera channel")
        number = d["spec"][:, SPEC_FIELDS.index("number")].unique()
        assert len(number) == 1
        spec = {f: d["spec"][:, SPEC_FIELDS.index(f)].numpy() for f in SHOT_SPEC}
        readings = d["values"][:, [CHANNELS.index(ch) for ch in OBSERVED]].numpy()
        return cls(slot_of(float(number[0])), spec, readings)


def tier_s_reference(club: ClubSpec) -> dict[str, float]:
    """A catalogue club as the Tier S generator uses it, as plain floats."""
    values = {f: float(getattr(club, f)) for f in CLUB_FIELDS}
    return values | {"edge_low": -EDGE, "edge_high": EDGE}


class ReferenceModel:
    """Builds, compiles (once per number of context shots) and samples the Tier S posterior."""

    def __init__(
        self, gaussian: GaussianPopulation, catalogue: dict[str, ClubSpec], c: Constants
    ) -> None:
        self.gaussian, self.catalogue, self.c = gaussian, catalogue, c
        self._compiled: dict[int, Any] = {}

    @classmethod
    def for_generator(cls, generator: Any) -> "ReferenceModel":
        """The reference model for a Tier S task generator (`tasks.generator.Generator`)."""
        if generator.gaussian is None or generator.tier.mishits:
            raise ValueError("the reference model needs Tier S tasks")
        if set(generator.tier.monitors) != {"camera"}:
            raise ValueError("the reference model needs camera-only tasks")
        sim = generator.sim
        c = Constants.build(
            generator.gaussian, sim.catalogue["7i"], sim.monitors["camera"], sim.impact_params
        )
        return cls(generator.gaussian, sim.catalogue, c)

    def model(self, k: int):
        import pymc as pm

        c, ops = self.c, PytensorOps()
        n_golfer = len(GOLFER)
        with pm.Model() as model:
            kind_mean = pm.Data("kind_mean", np.zeros(n_golfer))
            kind_chol = pm.Data("kind_chol", np.eye(n_golfer))
            ref_values = pm.Data("reference", np.zeros(len(CLUB_FIELDS)))
            spec_values = pm.Data("spec", np.zeros((k, len(SHOT_SPEC))))
            readings = pm.Data("readings", np.zeros((k, len(OBSERVED))))
            reference = {f: ref_values[i] for i, f in enumerate(CLUB_FIELDS)}
            spec = {f: spec_values[:, i] for i, f in enumerate(SHOT_SPEC)}

            golfer = pm.MvNormal("golfer", mu=kind_mean, chol=kind_chol)
            lie = pm.Normal("lie", c.lie_mean, c.lie_sd)
            coef = pm.Normal("adaptation", c.adaptation_mean, c.adaptation_sd)
            adaptation = {name: coef[i] for i, name in enumerate(c.adaptation)}

            mean, sd, lie_k = shot_means(golfer, lie, adaptation, spec, reference, c, ops)
            chol = sd[:, :, None] * c.corr_chol[None, :, :]
            shots = pm.MvNormal("shots", mu=mean, chol=chol, shape=(k, 7))
            truth = readings_truth(shots, lie_k, spec, reference, c, ops)
            pm.Potential("readings_logp", readings_logp(readings, truth, k, c, ops))
        return model

    def compiled(self, k: int):
        if k not in self._compiled:
            import nutpie

            self._compiled[k] = nutpie.compile_pymc_model(self.model(k))
        return self._compiled[k]

    def data(self, task: TaskInputs) -> dict[str, np.ndarray]:
        reference = tier_s_reference(self.catalogue[task.slot])
        cov = self.gaussian.cov[task.kind]
        return {
            "kind_mean": self.gaussian.mean[task.kind].numpy(),
            "kind_chol": torch.linalg.cholesky(cov).numpy(),
            "reference": np.array([reference[f] for f in CLUB_FIELDS]),
            "spec": np.stack([task.spec[f] for f in SHOT_SPEC], -1),
            "readings": task.readings,
        }

    def initial_point(self, task: TaskInputs) -> dict[str, np.ndarray]:
        """A starting point near the posterior, from the readings: shots at their club readings
        (loft and face moved from the contact point back to the face centre), the golfer at the
        average of those, lie error and adaptation at their prior means."""
        c, r = self.c, {ch: task.readings[:, i] for i, ch in enumerate(OBSERVED)}
        ref = tier_s_reference(self.catalogue[task.slot])
        shots = np.stack(
            [
                np.log(r["club_speed"]),
                r["attack_angle"],
                r["path"],
                r["face_angle"] - r["strike_toe"] * ref["face_curvature_h"],
                r["dynamic_loft"] - r["strike_high"] * ref["face_curvature_v"],
                r["strike_toe"],
                r["strike_high"],
            ],
            -1,
        )
        iron = 1.0 - ref["is_driver"]
        from_iron7 = iron * (ref["length"] - c.iron7_length)
        offset = np.zeros(len(GOLFER))
        offset[GOLFER.index("speed_log")] = c.iron_speed_log_per_length * from_iron7
        offset[GOLFER.index("attack")] = c.iron_attack_per_length * from_iron7
        offset[GOLFER.index("loft")] = (
            iron * c.iron_loft_per_static_loft * (ref["loft"] - c.iron7_loft)
        )
        golfer = self.gaussian.mean[task.kind].numpy().copy()
        golfer[:7] = shots.mean(0) - offset[:7]
        return {
            "golfer": golfer,
            "lie": np.array(c.lie_mean),
            "adaptation": c.adaptation_mean.copy(),
            "shots": shots,
        }

    def _start(self, compiled, task: TaskInputs):
        """nutpie's initial-point function for this task, jittered per chain by its seed."""
        centre = self.initial_point(task)
        prior_sd = self.gaussian.cov[task.kind].diag().sqrt().numpy()
        jitter = {
            "golfer": 0.1 * prior_sd,
            "lie": np.array(0.2 * self.c.lie_sd),
            "adaptation": 0.2 * self.c.adaptation_sd,
            "shots": None,  # one camera error per channel, below
        }
        names, slices, shapes = compiled.shape_info
        camera = {ch: self.c.shot_sd[i] for i, ch in enumerate(OBSERVED)}
        shot_scale = np.array(
            [
                camera["club_speed"] / np.exp(centre["shots"][:, 0].mean()),
                camera["attack_angle"],
                camera["path"],
                camera["face_angle"],
                camera["dynamic_loft"],
                camera["strike_toe"],
                camera["strike_high"],
            ]
        )
        jitter["shots"] = np.broadcast_to(shot_scale, centre["shots"].shape)

        def start(seed=None) -> np.ndarray:
            rng = np.random.default_rng(seed)
            flat = np.empty(compiled.n_dim)
            for name, where, shape in zip(names, slices, shapes, strict=True):
                value = centre[name] + jitter[name] * rng.standard_normal(centre[name].shape)
                flat[where] = np.asarray(value).reshape(tuple(shape)).ravel()
            return flat

        return start

    def sample(
        self,
        task: TaskInputs,
        seed: int,
        draws: int = 500,
        tune: int = 500,
        chains: int = 4,
        adaptation: str = "low_rank",
        **options: Any,
    ):
        """NUTS with nutpie. The low-rank mass matrix matters: lie error tilts every shot's face,
        so it is correlated with all of them, and a diagonal one mixes it over ten times slower.
        `options` go to nutpie.sample (e.g. mass_matrix_eigval_cutoff, target_accept)."""
        import nutpie

        compiled = self.compiled(task.k).with_data(**self.data(task))
        compiled = dataclasses.replace(compiled, initial_point_func=self._start(compiled, task))
        return nutpie.sample(
            compiled, draws=draws, tune=tune, chains=chains, cores=chains, seed=seed,
            progress_bar=False, adaptation=adaptation, **options,
        )  # fmt: skip


def latent_draws(trace: Any) -> torch.Tensor:
    """Posterior draws (chains * draws, len(latent_names)): golfer, lie error, adaptation."""
    post = trace.posterior
    golfer = post["golfer"].values.reshape(-1, len(GOLFER))
    lie = post["lie"].values.reshape(-1, 1)
    coef = post["adaptation"].values
    coef = coef.reshape(-1, coef.shape[-1])
    return torch.from_numpy(np.concatenate([golfer, lie, coef], -1))


def diagnostics(trace: Any) -> dict[str, float]:
    """Divergences, worst R-hat and smallest bulk and tail ESS over every latent variable."""
    import arviz as az

    post = trace.posterior.to_dataset()[["golfer", "lie", "adaptation", "shots"]]
    rhat = az.rhat(post)
    bulk, tail = az.ess(post, method="bulk"), az.ess(post, method="tail")
    stats = trace.sample_stats

    def worst(ds, fn) -> float:
        return float(fn([float(fn(ds[v].values)) for v in ds.data_vars]))

    return {
        "divergences": int(stats["diverging"].values.sum()),
        "max_rhat": worst(rhat, np.max),
        "min_ess_bulk": worst(bulk, np.min),
        "min_ess_tail": worst(tail, np.min),
        "mean_depth": float(stats["depth"].values.mean()),
        "draws": int(post.sizes["chain"] * post.sizes["draw"]),
    }


def query_clubs(query: torch.Tensor, catalogue: dict[str, ClubSpec]) -> tuple[str, list[ClubSpec]]:
    """Candidate clubs from one task's query rows (c, SPEC_FIELDS), on Tier S reference heads."""
    slot = slot_of(float(query[0, SPEC_FIELDS.index("number")]))
    reference = tier_s_reference(catalogue[slot])
    clubs = []
    for row in query:
        values = reference | {f: float(row[SPEC_FIELDS.index(f)]) for f in SHOT_SPEC}
        clubs.append(ClubSpec(**{f: torch.tensor(values[f], dtype=torch.float64)
                                 for f in CLUB_FIELDS}))  # fmt: skip
    return slot, clubs


def golfers_from_latent(generator: Any, latent: torch.Tensor):
    """Tier S golfers (one per row of latent draws), as the generator simulates them."""
    gaussian = generator.gaussian
    n_golfer = len(GOLFER)
    names = tuple(gaussian.full.adaptation)
    adaptation = {name: latent[:, n_golfer + 1 + j] for j, name in enumerate(names)}
    golfers = gaussian.golfers(latent[:, :n_golfer], latent[:, n_golfer], adaptation)
    return dataclasses.replace(golfers, fat_log_loss_10mm=0.0)


def predictive(
    generator: Any, latent: torch.Tensor, query: torch.Tensor, g: torch.Generator
) -> dict[str, torch.Tensor]:
    """Posterior predictive for a task's candidates, one simulated golfer per posterior draw,
    through the task generator's own query simulation (`Generator.queries`).

    Returns per draw: `targets` (n, c, query_shots, TARGETS) for fresh shots, `reference_mean`
    (n, c, 4) and `expected_sg` (n, c) over the reference shots, as the generator defines them.
    """
    golfers = golfers_from_latent(generator, latent)
    slot, clubs = query_clubs(query, generator.sim.catalogue)
    targets, sg, mean, _, _ = generator.queries(golfers, slot, clubs, g)
    q = generator.experiment.query_shots
    return {
        "targets": targets[:, :, :q],
        "reference_mean": mean,
        "expected_sg": sg[:, :, q:].mean(-1),
    }
