"""The Tier S reference model against the simulator that generates Tier S tasks.

Three links: the torch path of the model's functions against the simulator (`deliver`, `impact`,
the camera), the PyTensor path against the torch path, and the assembled PyMC log density against
an independent sum of its parts. Tolerances are floating-point, not modelling, tolerances.
"""

import dataclasses

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import torch
from scipy import stats

from golfpfn.backend import PytensorOps
from golfpfn.models.bayes.tier_s import (
    CLUB_FIELDS,
    OBSERVED,
    SHOT_SPEC,
    Constants,
    ReferenceModel,
    TaskInputs,
    readings_logp,
    readings_truth,
    shot_means,
    tier_s_reference,
)
from golfpfn.rng import make_generator
from golfpfn.sim.delivery import mean_delivery
from golfpfn.sim.measurement import CHANNELS
from golfpfn.sim.tier_s import GaussianPopulation, golfer_vectors
from golfpfn.tasks.generator import Perturbation, Tier

N, K = 6, 9


@pytest.fixture(scope="module")
def gaussian(sim):
    tier = Tier.load("tier_s")
    return GaussianPopulation.fit(sim.population, tier.population_draws, tier.population_seed)


@pytest.fixture(scope="module")
def constants(sim, gaussian):
    camera = sim.monitors["camera"]
    return Constants.build(gaussian, sim.catalogue["7i"], camera, sim.impact_params)


@pytest.fixture(scope="module", params=["driver", "5i", "8i"])
def swings(request, sim, gaussian):
    """N Tier S golfers, each with a club whose every field differs from the reference."""
    slot = request.param
    g = make_generator(11, len(slot))
    kind = "driver" if slot == "driver" else "iron"
    golfers = dataclasses.replace(gaussian.sample(N, kind, g), fat_speed_log_per_height=0.0)
    far = torch.tensor(1.0, dtype=torch.float64)
    reference = sim.catalogue[slot].with_(edge_low=-far, edge_high=far)
    club = Perturbation.load()(reference, N, 1.0, g)
    shots = sim.swing(golfers, slot, K, g, club)
    readings = sim.measure(shots, "camera", g, reference)
    return slot, kind, golfers, reference, club, shots, readings


def one(swings, gaussian, i):
    """Golfer i's inputs to the model's functions, as torch tensors."""
    slot, kind, golfers, reference, club, shots, readings = swings
    golfer = golfer_vectors(golfers, gaussian.base_sd, kind)[i]
    adaptation = {k: v[i] for k, v in golfers.adaptation.items()}
    spec = {f: getattr(club, f)[i].expand(K) for f in SHOT_SPEC}
    d = shots.delivery
    delivery = torch.stack(
        [d.club_speed[i].log(), d.attack_angle[i], d.path[i], d.face_angle[i],
         d.dynamic_loft[i], d.strike_toe[i], d.strike_high[i]], -1,
    )  # fmt: skip
    obs = readings.values[i][:, [CHANNELS.index(ch) for ch in OBSERVED]]
    return (
        golfer,
        golfers.lie_error[i],
        adaptation,
        spec,
        tier_s_reference(reference),
        delivery,
        obs,
    )


def test_gaussian_golfers_round_trip(gaussian):
    for kind in ("driver", "iron"):
        golfers = gaussian.sample(40000, kind, make_generator(3))
        v = golfer_vectors(golfers, gaussian.base_sd, kind)
        sd = gaussian.cov[kind].diag().sqrt()
        assert torch.allclose(v.mean(0), gaussian.mean[kind], atol=float(4 * sd.max() / 200))
        assert torch.allclose(torch.cov(v.T) / torch.outer(sd, sd),
                              gaussian.cov[kind] / torch.outer(sd, sd), atol=0.03)  # fmt: skip


def test_shot_means_follow_the_simulator(swings, gaussian, constants, sim):
    slot, kind, golfers, reference, club, shots, _ = swings
    expected, log_spread = mean_delivery(golfers, club, reference, sim.catalogue["7i"])
    strike = 1.0 if slot == "driver" else golfers.iron_strike_scale
    for i in range(N):
        golfer, lie, adaptation, spec, ref, _, _ = one(swings, gaussian, i)
        mean, sd, lie_k = shot_means(golfer, lie, adaptation, spec, ref, constants)
        want = [expected.club_speed[i].log(), expected.attack_angle[i], expected.path[i],
                expected.face_angle[i], expected.dynamic_loft[i], expected.strike_toe[i],
                expected.strike_high[i]]  # fmt: skip
        assert torch.allclose(mean, torch.stack(want).expand(K, 7), rtol=1e-12, atol=1e-14)
        want_sd = golfers.shot_sd[i] * log_spread[i].exp()
        want_sd = want_sd * torch.tensor([1, 1, 1, 1, 1, strike, strike])
        assert torch.allclose(sd, want_sd.expand(K, 7), rtol=1e-12)
        assert torch.allclose(lie_k, shots.delivery.lie_error[i], rtol=1e-12, atol=1e-15)


def test_readings_truth_follows_the_simulator(swings, gaussian, constants):
    *_, shots, _ = swings
    launch, d = shots.launch, shots.delivery
    truth = {"ball_speed": launch.ball_speed, "launch_angle": launch.launch_angle,
             "azimuth": launch.azimuth, "spin_rate": launch.spin_rate,
             "spin_axis": launch.spin_axis, "club_speed": d.club_speed,
             "attack_angle": d.attack_angle, "path": d.path, "face_angle": launch.contact_face,
             "dynamic_loft": launch.contact_loft, "strike_toe": d.strike_toe,
             "strike_high": d.strike_high}  # fmt: skip
    for i in range(N):
        golfer, lie, adaptation, spec, ref, delivery, _ = one(swings, gaussian, i)
        _, _, lie_k = shot_means(golfer, lie, adaptation, spec, ref, constants)
        got = readings_truth(delivery, lie_k, spec, ref, constants)
        want = torch.stack([truth[ch][i] for ch in OBSERVED], -1)
        assert torch.allclose(got, want, rtol=1e-11, atol=1e-12)


def test_pytensor_path_equals_torch_path(swings, gaussian, constants):
    ops = PytensorOps()
    golfer_v, lie_v, coef_v = pt.dvector("golfer"), pt.dscalar("lie"), pt.dvector("coef")
    spec_v, ref_v = pt.dmatrix("spec"), pt.dvector("reference")
    shots_v, obs_v = pt.dmatrix("shots"), pt.dmatrix("obs")
    names = constants.adaptation
    adaptation = {n: coef_v[j] for j, n in enumerate(names)}
    spec = {f: spec_v[:, j] for j, f in enumerate(SHOT_SPEC)}
    ref = {f: ref_v[j] for j, f in enumerate(CLUB_FIELDS)}
    mean, sd, lie_k = shot_means(golfer_v, lie_v, adaptation, spec, ref, constants, ops)
    truth = readings_truth(shots_v, lie_k, spec, ref, constants, ops)
    logp = readings_logp(obs_v, truth, K, constants, ops)
    f = pytensor.function([golfer_v, lie_v, coef_v, spec_v, ref_v, shots_v, obs_v],
                          [mean, sd, lie_k, truth, logp])  # fmt: skip
    for i in range(N):
        golfer, lie, a, spec_t, ref_d, delivery, obs = one(swings, gaussian, i)
        want_mean, want_sd, want_lie = shot_means(golfer, lie, a, spec_t, ref_d, constants)
        want_truth = readings_truth(delivery, want_lie, spec_t, ref_d, constants)
        want_logp = readings_logp(obs, want_truth, K, constants)
        coef = np.array([a[n].item() for n in names])
        spec_np = np.stack([spec_t[s].numpy() for s in SHOT_SPEC], -1)
        ref_np = np.array([ref_d[c] for c in CLUB_FIELDS])
        got = f(golfer.numpy(), lie.item(), coef, spec_np, ref_np, delivery.numpy(), obs.numpy())
        for g_, w in zip(got, (want_mean, want_sd, want_lie, want_truth, want_logp), strict=True):
            np.testing.assert_allclose(g_, w.numpy(), rtol=1e-11, atol=1e-12)


def test_readings_logp_integrates_session_offsets(constants):
    rng = np.random.default_rng(0)
    k = 5
    r = rng.standard_normal((k, len(OBSERVED))) * (constants.shot_sd + constants.bias_sd)
    want = 0.0
    for j in range(len(OBSERVED)):
        cov = constants.shot_sd[j] ** 2 * np.eye(k) + constants.bias_sd[j] ** 2 * np.ones((k, k))
        want += stats.multivariate_normal(np.zeros(k), cov).logpdf(r[:, j])
    got = readings_logp(torch.tensor(r), torch.zeros(k, len(OBSERVED)), k, constants)
    assert got.item() == pytest.approx(want, rel=1e-10)


def test_model_logp_is_the_sum_of_its_parts(swings, gaussian, constants, sim):
    """The assembled PyMC model at the true latents equals an independent scipy sum."""
    slot, kind = swings[0], swings[1]
    model = ReferenceModel(gaussian, sim.catalogue, constants)
    pymc_model = model.model(K)
    logp = pymc_model.compile_logp()
    for i in range(2):
        golfer, lie, a, spec, ref, delivery, obs = one(swings, gaussian, i)
        task = TaskInputs(slot, {f: spec[f].numpy() for f in SHOT_SPEC}, obs.numpy())
        with pymc_model:
            pm.set_data(model.data(task))
        coef = np.array([a[n].item() for n in constants.adaptation])
        point = {"golfer": golfer.numpy(), "lie": lie.item(), "adaptation": coef,
                 "shots": delivery.numpy()}  # fmt: skip
        mean, sd, lie_k = shot_means(golfer, lie, a, spec, ref, constants)
        corr = gaussian.corr.numpy()
        want = stats.multivariate_normal(gaussian.mean[kind], gaussian.cov[kind]).logpdf(golfer)
        want += stats.norm(constants.lie_mean, constants.lie_sd).logpdf(lie.item())
        want += stats.norm(constants.adaptation_mean, constants.adaptation_sd).logpdf(coef).sum()
        for j in range(K):
            cov = np.outer(sd[j], sd[j]) * corr
            want += stats.multivariate_normal(mean[j].numpy(), cov).logpdf(delivery[j].numpy())
        truth = readings_truth(delivery, lie_k, spec, ref, constants)
        want += readings_logp(obs, truth, K, constants).item()
        assert float(logp(point)) == pytest.approx(want, rel=1e-9)


@pytest.mark.slow
def test_reference_fit_recovers_a_task():
    """One Tier S task end to end: converges, covers the golfer, predicts every candidate."""
    from pathlib import Path

    from golfpfn.models.bayes.tier_s import diagnostics, latent_draws, predictive
    from golfpfn.tasks.generator import Generator

    generator = Generator.load(Path(__file__).parents[1] / "fixtures" / "experiment_s.yaml")
    batch = generator.shard(0)
    i = int((batch.context_mask.sum(1) == batch.context_mask.sum(1).min()).nonzero()[0])
    model = ReferenceModel.for_generator(generator)
    task = TaskInputs.from_context(batch.context[i], batch.context_mask[i])
    trace = model.sample(task, seed=3, draws=300, tune=300)
    d = diagnostics(trace)
    assert d["divergences"] == 0 and d["max_rhat"] < 1.05
    draws = latent_draws(trace)
    z = (draws.mean(0) - batch.latent[i]) / draws.std(0)
    assert z.abs().max() < 4.5
    pred = predictive(generator, draws[::40], batch.query[i], make_generator(5))
    assert pred["targets"].shape[1:] == batch.targets.shape[1:]
    assert torch.isfinite(pred["expected_sg"]).all()
