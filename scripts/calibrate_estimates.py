"""Fit how a device would estimate readings it does not measure, by least squares in our simulator.

    uv run python scripts/calibrate_estimates.py            # print
    uv run python scripts/calibrate_estimates.py --write    # also write the config

`*_club` versions are for devices that read attack angle and path. A-112. Rerun after
calibrate_population.py, calibrate_physics.py and calibrate_outcomes.py.
"""

import argparse

import torch

from golfpfn.config import CONFIG_DIR
from golfpfn.rng import make_generator
from golfpfn.sim.pipeline import Simulator
from golfpfn.units import DEG

PATH = CONFIG_DIR / "monitors" / "estimates.yaml"
SLOTS = {"driver": ["driver"], "iron": ["4i", "5i", "6i", "7i", "8i", "9i"]}


def fit(y: torch.Tensor, **x: torch.Tensor) -> tuple[dict[str, float], float]:
    a = torch.stack([torch.ones_like(y), *x.values()], 1)
    b = torch.linalg.lstsq(a, y[:, None]).solution[:, 0]
    return dict(zip(("const", *x), b.tolist(), strict=True)), float((y - a @ b).std())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    sim = Simulator.load(fast=True)
    text = "".join(
        line for line in PATH.read_text().splitlines(keepends=True) if line.startswith("#")
    )
    for kind, slots in SLOTS.items():
        parts = []
        for i, slot in enumerate(slots):
            g = make_generator(9, i)
            s = sim.swing(sim.population.sample(4000, g), slot, 2, g)
            d, b = s.delivery, s.launch
            loft = torch.full_like(b.ball_speed, float(sim.catalogue[slot].loft))
            columns = (b.ball_speed.log(), b.launch_angle, b.azimuth, b.spin_rate.log(),
                       b.spin_axis, d.club_speed.log(), d.attack_angle, d.path, b.contact_face,
                       b.contact_loft, loft)  # fmt: skip
            parts.append(torch.stack([c.reshape(-1) for c in columns]))
        v = torch.cat(parts, 1)
        # Topped shots are misreads to a device, and would dominate the fit; so would spin axes
        # near 90 deg, where the ball hardly spins.
        v = v[:, (v[1] > 3 * DEG) & v.isfinite().all(0) & (v[4].abs() < 45 * DEG)]
        ball, launch, side, spin, axis, speed, attack, path, face, dynamic, loft = v
        fits = {
            "dynamic_loft": fit(dynamic, launch=launch, loft=loft),
            "dynamic_loft_club": fit(dynamic, launch=launch, loft=loft, attack=attack),
            "face_angle": fit(face, side=side),
            "face_angle_club": fit(face, side=side, path=path),
            "spin_rate": fit(spin, launch=launch, loft=loft, ball=ball),
            "spin_rate_club": fit(spin, launch=launch, loft=loft, ball=ball, attack=attack),
            "spin_axis": fit(axis, side=side),
            "spin_axis_club": fit(axis, side=side, path=path),
            "smash": fit(ball - speed, loft=loft),
        }
        for name, (c, sd) in fits.items():
            values = ", ".join(f"{k}: {x:.4f}" for k, x in c.items())
            print(f"{kind} {name:18s} residual sd {sd:.4f}  {values}")
            text += (f'{kind}_{name}: {{unit: "1", source_id: own-judgment, confidence: guess, '
                     f"values: {{{values}}}}}\n")  # fmt: skip
    if args.write:
        PATH.write_text(text)
        print(f"written to {PATH}")


if __name__ == "__main__":
    main()
