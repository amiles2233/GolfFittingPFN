"""The simple hierarchical model: its formulas, and that it recovers a population it simulated."""

import dataclasses

import pytest
import torch

from golfpfn.models.bayes.hierarchical import (
    C,
    F,
    Hierarchical,
    Scales,
    Sessions,
    Types,
    fit,
    log_sd_moments,
    noise_correlation,
    reading_correlation,
    standardized_shots,
)
from golfpfn.rng import make_generator
from golfpfn.sim.measurement import CHANNELS

T = torch.float64
SHOTS = 16
TWO = ["carry", "lateral"]
SIX = ["ball_speed", "launch_angle", "carry", "lateral", "path", "apex"]
VERSIONS = [(TWO, None), (SIX, 24)]
both = pytest.mark.parametrize(("channels", "rank"), VERSIONS, ids=["two", "six"])


def fake_sessions(n: int, g: torch.Generator, c: int = 3) -> Sessions:
    """Designs only: `simulate` fills in readings and labels. Sessions lack some readings."""
    clubs = c + 1
    change = torch.randn(n, clubs, F, generator=g, dtype=T)
    known = torch.rand(n, clubs, F, generator=g) < 0.8
    same = torch.rand(n, clubs, generator=g) < 0.5
    known = known | same[..., None]
    change[:, 0], known[:, 0], same[:, 0] = 0.0, True, True
    hit = torch.rand(n, clubs, generator=g) < 0.6
    hit[:, 0] = True
    shots = (torch.randint(3, 16, (n, clubs), generator=g) * hit)[..., None]
    has = torch.rand(n, 1, C, generator=g) < 0.8
    has[..., CHANNELS.index("carry")] = True
    none = torch.zeros(n, clubs, C, dtype=T)
    return Sessions(
        number=torch.randint(5, 8, (n,), generator=g).to(T),
        spec=torch.randn(n, F, generator=g, dtype=T), known=torch.rand(n, F, generator=g) < 0.7,
        change=torch.where(known, change, 0.0), change_known=known, same_head=same,
        shots=(shots * has).to(T), mean=none, log_sd=none.clone(),
        state=torch.randint(1, 3, (n, C), generator=g),
        true_mean=torch.zeros(n, c, 4, dtype=T), true_log_sd=torch.zeros(n, c, 4, dtype=T),
    )  # fmt: skip


def scales(channels: list[str]) -> Scales:
    q, k = len({*channels} - {"carry", "lateral"}) + 4, len(channels)
    corr = torch.eye(k, dtype=T)
    if k > 2:
        corr = 0.4 * corr + 0.6
    one = torch.ones(F, dtype=T)
    return Scales(
        numbers=torch.tensor([5.0, 6.0, 7.0], dtype=T), centre=torch.zeros(3, F, dtype=T),
        spec=one, change=one, level=torch.zeros(3, q, dtype=T), unit=torch.ones(q, dtype=T),
        log_sd=torch.full((3, q), -1.0, dtype=T), corr=torch.eye(4, dtype=T), query_shots=SHOTS,
        read_corr=corr,
    )  # fmt: skip


def true_model(g: torch.Generator, channels: list[str], rank: int | None) -> Hierarchical:
    m = Hierarchical(scales(channels), 8.0, channels, rank).requires_grad_(False)
    m.fixed += 0.3 * torch.randn(m.fixed.shape, generator=g, dtype=T)
    m.golfer_log[:] = torch.tensor(0.15).log()
    m.golfer_log[: m.d] = torch.tensor([0.0] * m.q + [-1.5] * m.q, dtype=T)
    m.golfer_low += 0.05 * torch.randn(m.golfer_low.shape, generator=g, dtype=T)
    m.golfer_low[: m.q, 0] += 0.7  # golfers' averages go together
    m.club_log[:] = torch.tensor(0.15).log()
    m.offset_log[:] = torch.tensor(0.1).log()
    return m


def simulate(m: Hierarchical, s: Sessions, g: torch.Generator) -> tuple[Sessions, torch.Tensor]:
    """Golfers drawn from the model, then real normal shots, not the model's own approximation.
    Returns the sessions and the candidates' true outcomes, averages then log sds."""
    n, clubs = s.same_head.shape
    mean, cov = m.prior(s, torch.arange(clubs * m.d))
    eye = 1e-10 * torch.eye(mean.shape[1], dtype=T)
    e = torch.randn(*mean.shape, 1, generator=g, dtype=T)
    theta = (mean + (torch.linalg.cholesky(cov + eye) @ e)[..., 0]).reshape(n, clubs, m.d)
    centre, logs = theta[..., : m.q], theta[..., m.q :] - 1.0
    c = s.true_mean.shape[1]
    y = torch.randn(n, c, SHOTS, 4, generator=g, dtype=T)
    y = centre[:, :c, None, :4] + logs[:, :c, None, :4].exp() * y
    e = torch.randn(n, clubs, 15, len(m.at), generator=g, dtype=T)
    e = e @ torch.linalg.cholesky(m.scales.read_corr).T
    x = centre[:, :, None, m.reads] + logs[:, :, None, m.reads].exp() * e
    shots = s.shots[..., m.at]
    on = (torch.arange(15)[:, None] < shots[:, :, None]).to(T)
    avg = (x * on).sum(2) / shots.clamp(min=1)
    var = (on * (x - avg[:, :, None]) ** 2).sum(2) / (shots - 1).clamp(min=1)
    offset = 0.1 * torch.randn(n, 1, 2 * len(m.at), generator=g, dtype=T)
    there, k = (shots > 0).to(T), len(m.at)
    read = s.mean.clone(), s.log_sd.clone()
    read[0][..., m.at] = (avg + offset[..., :k]) * there
    read[1][..., m.at] = (0.5 * var.clamp(min=1e-12).log() + offset[..., k:]) * there
    s = dataclasses.replace(s, mean=read[0], log_sd=read[1], true_mean=y.mean(2),
                            true_log_sd=0.5 * y.var(2).log())  # fmt: skip
    return s, torch.cat([centre[:, :c, :4], logs[:, :c, :4]], -1)


def test_log_sd_moments_match_simulated_shots():
    g = make_generator(1)
    x = torch.randn(200_000, 5, generator=g, dtype=T).std(1).log()
    bias, var = log_sd_moments(torch.tensor(5.0))
    assert float(x.mean()) == pytest.approx(float(bias), abs=0.005)
    assert float(x.var()) == pytest.approx(float(var), rel=0.02)


@both
def test_posterior_and_likelihood_match_the_textbook_formulas(channels, rank):
    """One session at a time, all clubs at once, by conditioning the joint normal directly."""
    g = make_generator(2)
    m = true_model(g, channels, rank)
    s, _ = simulate(m, fake_sessions(8, g), g)
    post, cov = m.posterior(s)
    every = [0, 1, 2, 3]
    w = 3 * 8
    mean0, cov0 = m.prior(s, torch.cat([m._labels(3), m._seen(every)]))
    value, there, noise = m.readings(s, every)
    for i in range(8):
        on = there[i]
        k = cov0[i][:w, w:][:, on]
        gain = k @ torch.linalg.inv(cov0[i][w:, w:][on][:, on] + noise[i][on][:, on])
        want = (mean0[i][:w] + gain @ (value[i] - mean0[i][w:])[on]).reshape(3, 8)
        want[:, 4:] -= 1.0  # the typical log sd, back in SI
        torch.testing.assert_close(post[i], want, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(cov[i], cov0[i][:w, :w] - gain @ k.T, atol=1e-8, rtol=1e-8)
    # A session's likelihood does not depend on the numbers stored where nothing was read, or on
    # which other sessions it is computed with.
    junk = dataclasses.replace(s, mean=torch.where(s.shots > 0, s.mean, 99.0))
    together = m.log_likelihood(s)
    torch.testing.assert_close(together, m.log_likelihood(junk))
    alone = torch.cat([m.log_likelihood(s[torch.tensor([i])]) for i in range(8)])
    torch.testing.assert_close(together, alone)


@both
def test_golfer_covariance_matches_its_factor(channels, rank):
    g = make_generator(10)
    m = true_model(g, channels, rank)
    s = fake_sessions(5, g)
    s.same_head[:], s.change_known[:] = True, True
    _, cov = m.prior(s, torch.arange(4 * m.d))
    z = torch.cat([torch.ones(5, 4, 1, dtype=T), s.change], -1)
    a = torch.einsum("njf,fdr->njdr", z, m.golfer_factor().reshape(1 + F, m.d, -1))
    a = a.reshape(5, 4 * m.d, -1)
    torch.testing.assert_close(cov, a @ a.mT)


@both
def test_an_outcome_and_its_reading_are_one_quantity(channels, rank):
    """A candidate's carry is asked for as a label and seen as a reading: the prior over both lists
    must be the prior over the clubs' whole thetas, picked twice."""
    g = make_generator(13)
    m = true_model(g, channels, rank)
    s = fake_sessions(20, g)
    at = torch.cat([m._labels(3), m._seen([0, 1, 2, 3])])
    mean, cov = m.prior(s, torch.arange(4 * m.d))
    listed = m.prior(s, at)
    assert len(at.unique()) < len(at)
    torch.testing.assert_close(listed[0], mean[:, at])
    torch.testing.assert_close(listed[1], cov[:, at][:, :, at])


@both
def test_a_candidate_identical_to_club_a_gets_the_same_posterior(channels, rank):
    g = make_generator(3)
    m = true_model(g, channels, rank)
    s = fake_sessions(50, g)
    s.change[:, 1], s.change_known[:, 1], s.same_head[:, 1] = 0.0, True, True
    s, _ = simulate(m, s, g)
    post, _ = m.posterior(s)
    torch.testing.assert_close(post[:, 0], post[:, 1])


@both
def test_known_population_gives_honest_intervals(channels, rank):
    g = make_generator(4)
    m = true_model(g, channels, rank)
    s, truth = simulate(m, fake_sessions(4000, g), g)
    post, cov = m.posterior(s)
    sd = cov.diagonal(dim1=1, dim2=2).reshape(post.shape).sqrt()
    inside = ((truth - post).abs() < 1.2816 * sd).double().mean((0, 1))
    assert (inside > 0.77).all() and (inside < 0.83).all(), inside


def test_other_readings_inform_a_missing_carry():
    g = make_generator(11)
    m = true_model(g, SIX, 24)
    m.golfer_low[: m.q, 0] += 1.3  # strongly, as carry and ball speed do
    s, truth = simulate(m, fake_sessions(3000, g), g)
    s.shots[..., CHANNELS.index("carry")] = 0.0
    error = (m.posterior(s)[0] - truth)[:, 0, 0].std()
    s.shots[:] = 0.0
    alone = (m.posterior(s)[0] - truth)[:, 0, 0].std()
    assert error < 0.85 * alone


@both
def test_fit_recovers_the_population(channels, rank):
    g = make_generator(5)
    m = true_model(g, channels, rank)
    s, _ = simulate(m, fake_sessions(12_000, g), g)
    found = Hierarchical(scales(channels), 8.0, channels, rank)
    if rank:
        found.start_from(s, g)
    fit(found, s, {"steps": 250, "batch": 256, "learning_rate": 0.05}, make_generator(6),
        log=lambda _: None)  # fmt: skip
    changes = slice(3 + 2 * F, 3 + 3 * F)  # the effect of each spec change
    torch.testing.assert_close(
        found.effects()[changes, :4], m.effects()[changes, :4], atol=0.08, rtol=0
    )
    want, got = ((x.golfer_factor() @ x.golfer_factor().T)[:4, :4] for x in (m, found))
    want, got = want.diagonal().sqrt(), got.diagonal().sqrt()
    torch.testing.assert_close(got, want, atol=0.12, rtol=0)


def test_reading_correlation_recovers_a_known_one():
    g = make_generator(12)
    want = torch.tensor([[1.0, 0.8, -0.3], [0.8, 1.0, 0.0], [-0.3, 0.0, 1.0]], dtype=T)
    x = torch.randn(4000, 20, 3, generator=g, dtype=T) @ torch.linalg.cholesky(want).T
    club = (torch.arange(20) // 10).expand(4000, 20).clone()
    x = x * torch.tensor([2.0, 0.1, 30.0]) + 5.0 * club[..., None]
    there = torch.rand(4000, 20, 3, generator=g) < 0.9
    got = reading_correlation(x, there, club, torch.zeros(3, dtype=T))
    # A little low where shots lack one of the two: each average is over different shots.
    torch.testing.assert_close(got, want, atol=0.05, rtol=0)


def test_noise_correlation_is_the_shots_own():
    g = make_generator(22)
    want = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=T)
    x = torch.randn(20_000, 16, 2, generator=g, dtype=T) @ torch.linalg.cholesky(want).T
    x = x * torch.tensor([2.0, 0.1]) + 9.0 * torch.randn(20_000, 1, 2, generator=g, dtype=T)
    there, club = torch.ones_like(x, dtype=torch.bool), torch.zeros(20_000, 16)
    got = noise_correlation(x, there, club, torch.zeros(2, dtype=T))
    block = torch.block_diag(want, want**2)  # normal shots: averages and log sds are independent
    torch.testing.assert_close(got, block, atol=0.04, rtol=0)

    # Fat shots, now and then 3 sds short: the average and the scatter err together, by as much as
    # they do over many golfers who are all alike, seen for a half's 8 shots each.
    def fat(x: torch.Tensor) -> torch.Tensor:
        miss = torch.rand(*x.shape[:2], 1, generator=g) < 0.1
        return x - miss * torch.tensor([6.0, 0.0])

    alike = fat(torch.randn(100_000, 8, 2, generator=g, dtype=T) * 2.0)[..., 0]
    true = torch.corrcoef(torch.stack([alike.mean(1), alike.std(1).log()]))[0, 1]
    got = noise_correlation(fat(x), there, club, torch.zeros(2, dtype=T))
    assert true < -0.3
    assert float(got[0, 2]) == pytest.approx(float(true), abs=0.08)
    assert abs(float(got[1, 3])) < 0.04  # the other reading has no fat shots


def test_standardized_shots_keep_unit_scatter():
    g = make_generator(7)
    y = 100 + 7 * torch.randn(3000, 4, SHOTS, 4, generator=g, dtype=T)
    z = standardized_shots(y, 1.0)
    assert z.std(0).numpy() == pytest.approx([1.0] * 4, abs=0.03)


def two_types(g: torch.Generator, channels: list[str], rank: int | None) -> Types:
    m = Types([true_model(g, channels, rank) for _ in range(2)]).requires_grad_(False)
    m.parts[1].fixed[:3, : m.parts[1].q] += 2.0  # the second type hits everything farther
    m.weight_log[:] = torch.tensor([0.7, 0.3], dtype=T).log()
    return m


def of_two_types(m: Types, n: int, g: torch.Generator) -> tuple[Sessions, torch.Tensor]:
    """Sessions of the first type's golfers, then 3 of the second's for every 7."""
    first = round(0.7 * n)
    a, b = (
        simulate(p, fake_sessions(k, g), g)
        for p, k in zip(m.parts, (first, n - first), strict=True)
    )
    return Sessions.cat([a[0], b[0]]), torch.cat([a[1], b[1]])


@both
def test_one_type_is_the_model_it_was_split_from(channels, rank):
    g = make_generator(14)
    m = true_model(g, channels, rank)
    s, _ = simulate(m, fake_sessions(20, g), g)
    twins = Types([m, m])
    torch.testing.assert_close(twins.log_likelihood(s), m.log_likelihood(s))
    mean, cov, weight = twins.posterior(s)
    torch.testing.assert_close(mean[1], m.posterior(s)[0])
    torch.testing.assert_close(cov[0], m.posterior(s)[1])
    torch.testing.assert_close(weight, torch.full((20, 2), 0.5, dtype=T))
    apart = Types.split(m, 3, g)
    assert not torch.allclose(apart.parts[0].fixed, apart.parts[2].fixed)
    assert not torch.allclose(apart.parts[0].golfer_low, m.golfer_low)


@both
def test_types_weigh_a_golfer_by_the_readings_alone(channels, rank):
    """The evidence is the readings' density: with no labels to see, Bayes' rule over the types."""
    g = make_generator(15)
    m = two_types(g, channels, rank)
    s, _ = of_two_types(m, 10, g)
    _, _, weight = m.posterior(s)
    every, w = [0, 1, 2, 3], 3 * 8
    for i in range(10):
        logs = []
        for p in m.parts:
            mean, cov = p.prior(s, torch.cat([p._labels(3), p._seen(every)]))
            value, there, noise = p.readings(s, every)
            on = there[i]
            normal = torch.distributions.MultivariateNormal(
                mean[i, w:][on], cov[i, w:, w:][on][:, on] + noise[i][on][:, on]
            )
            logs.append(normal.log_prob(value[i][on]))
        want = (torch.stack(logs) + m.weight_log.log_softmax(0)).softmax(0)
        torch.testing.assert_close(weight[i], want, atol=1e-8, rtol=1e-8)


@both
def test_known_types_give_honest_intervals(channels, rank):
    g = make_generator(16)
    m = two_types(g, channels, rank)
    s, truth = of_two_types(m, 4000, g)
    mean, cov, weight = m.posterior(s)
    sd = cov.diagonal(dim1=2, dim2=3).reshape(mean.shape).sqrt()
    below = (weight.T[..., None, None] * torch.special.ndtr((truth - mean) / sd)).sum(0)
    inside = ((below > 0.1) & (below < 0.9)).double().mean((0, 1))
    assert (inside > 0.77).all() and (inside < 0.83).all(), inside


def test_own_noise_starts_as_the_model_without_it():
    g = make_generator(17)
    m = true_model(g, TWO, None)
    s, _ = simulate(m, fake_sessions(20, g), g)
    normal = torch.eye(8, dtype=T), torch.eye(4, dtype=T)  # independent errors, as assumed there
    known = dataclasses.replace(scales(TWO), label_noise=normal[0], read_noise=normal[1])
    own = Hierarchical(known, 8.0, TWO, None, own_noise=True)
    own.load_state_dict(m.state_dict(), strict=False)
    torch.testing.assert_close(own.log_likelihood(s), m.log_likelihood(s))
    with torch.no_grad():
        own.few_log += 1.0
    # More noise for many shots, less for few, than normal shots would have; 11 shots are the pivot.
    _, _, noise = own.readings(s, [0])
    _, _, normal = m.readings(s, [0])
    ratio = (noise / normal)[:, 2, 2]
    free = s.shots[:, 0, CHANNELS.index("carry")] - 1
    assert (ratio[free > 10] > 1).all() and (ratio[free < 10] < 1).all()


def test_fit_finds_two_types():
    g = make_generator(18)
    m = two_types(g, TWO, None)
    s, _ = of_two_types(m, 12_000, g)
    st = {"steps": 250, "batch": 256, "learning_rate": 0.05}
    one = Hierarchical(scales(TWO), 8.0, TWO, None)
    fit(one, s, st, make_generator(19), log=lambda _: None)
    found = Types.split(one, 2, make_generator(20))
    fit(found, s, st, make_generator(21), log=lambda _: None)
    fresh, _ = of_two_types(m, 3000, g)
    with torch.no_grad():
        best, got, single = (float(x.log_likelihood(fresh).mean()) for x in (m, found, one))
    assert best - got < 0.4 * (best - single)
