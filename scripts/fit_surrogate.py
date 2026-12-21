"""Fit the flight emulator to the ODE and report its error on held-out launches.

    uv run python scripts/fit_surrogate.py    # fit, report, save artifacts/flight_surrogate.pt

Training launches are uniform over the domain. The error bound is reported twice: on uniform
held-out launches, and on launches the population actually produces (inside the domain).
Rerun whenever configs/physics/{aero,ball,environment,ground}.yaml change; loading checks this.
"""

import argparse
import time
from pathlib import Path

import torch

from golfpfn.rng import make_generator
from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Launch
from golfpfn.sim.pipeline import Simulator
from golfpfn.sim.surrogate import (
    OUTPUTS,
    WEIGHTS,
    FlightNet,
    FlightSurrogate,
    launch_features,
    physics_hash,
    sample_domain,
)
from golfpfn.units import YARD


def targets(launch: Launch, params: FlightParams) -> torch.Tensor:
    f = fly(launch, params)
    sign = torch.where(launch.spin_axis < 0, -1.0, 1.0)
    return torch.stack([f.carry, sign * f.lateral, f.total, sign * f.total_lateral], dim=-1)


def errors(surrogate: FlightSurrogate, launch: Launch, params: FlightParams) -> torch.Tensor:
    """|emulator - ODE| in yards, columns carry, lateral, total, total lateral."""
    f = fly(launch, params)
    p = surrogate.predict(launch)
    names = ("carry", "lateral", "total", "total_lateral")
    return torch.stack([(p[k] - getattr(f, k)).abs() / YARD for k in names], dim=-1)


def report(label: str, e: torch.Tensor) -> None:
    q = torch.tensor([0.5, 0.99, 1.0], dtype=e.dtype)
    print(f"  {label} ({len(e)} launches): median / 99% / max error, yd")
    for i, name in enumerate(("carry", "lateral", "total", "total lateral")):
        a, b, c = torch.quantile(e[:, i], q).tolist() if len(e) < 2**24 else (0, 0, 0)
        print(f"    {name:14s}{a:6.2f}{b:7.2f}{c:7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=400_000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--out", default=str(WEIGHTS))
    args = parser.parse_args()

    params = FlightParams.load()
    t0 = time.perf_counter()
    train = sample_domain(args.n, make_generator(0, 1))
    x = launch_features(train)[0].float()
    y = targets(train, params).float()
    print(f"ODE on {args.n} launches: {time.perf_counter() - t0:.0f} s")

    g = make_generator(0, 2)
    shape = {"width": args.width, "depth": args.depth}
    net = FlightNet(**shape)
    net.init_(g)
    net.scale.copy_(y.abs().amax(0).clamp(min=1.0))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    steps_per_epoch = args.n // 2048
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, total_steps=args.epochs * steps_per_epoch
    )
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        order = torch.randperm(args.n, generator=g)
        total = 0.0
        for k in range(steps_per_epoch):
            i = order[k * 2048 : (k + 1) * 2048]
            loss = (((net(x[i]) - y[i]) / net.scale) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % 10 == 9 or epoch == args.epochs - 1:
            rms = (total / steps_per_epoch) ** 0.5
            print(f"  epoch {epoch + 1}: rms {rms:.2e} of scale, {time.perf_counter() - t0:.0f} s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "shape": shape,
        "state": net.state_dict(),
        "physics": physics_hash(),
        "outputs": OUTPUTS,
    }
    torch.save(blob, out)
    surrogate = FlightSurrogate.load(out)

    print("held-out error")
    report(
        "uniform over the domain",
        errors(surrogate, sample_domain(50_000, make_generator(0, 3)), params),
    )
    sim = Simulator.load()
    launches = []
    for slot in ("driver", "4i", "7i", "9i"):
        gen = make_generator(0, 4, len(launches))
        golfers = sim.population.sample(5_000, gen)
        launches.append(sim.swing(golfers, slot, 4, gen).launch)
    flat = [
        Launch(**{k: getattr(lnch, k).reshape(-1, *getattr(lnch, k).shape[2:]) for k in vars(lnch)})
        for lnch in launches
    ]
    joined = Launch(**{k: torch.cat([getattr(f, k) for f in flat]) for k in vars(flat[0])})
    inside = surrogate.inside(joined)
    print(f"  population launches inside the domain: {inside.double().mean():.2%}")
    sub = Launch(**{k: getattr(joined, k)[inside] for k in vars(joined)})
    report("population, inside the domain", errors(surrogate, sub, params))
    n = len(sub.ball_speed)
    t0 = time.perf_counter()
    surrogate.predict(sub)
    fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    fly(sub, params)
    slow = time.perf_counter() - t0
    print(f"  speed: emulator {n / fast:,.0f} launches/s, ODE {n / slow:,.0f}")


if __name__ == "__main__":
    main()
