"""Print the Phase 1 gate: simulated against published launch numbers, and the guesses.

    uv run python scripts/phase1_gate.py

"fit" rows informed a calibrated constant; "holdout" rows did not.
"""

from collections import Counter

import numpy as np
from calibrate_physics import IMPACT, R22_HANDICAP, ImpactFit, launch_from_table

from golfpfn.config import CONFIG_DIR, load_tables
from golfpfn.provenance import assumption_rows
from golfpfn.rng import make_generator
from golfpfn.sim.flight import fly
from golfpfn.sim.pipeline import Simulator
from golfpfn.units import DEG, MPH, RPM, YARD


def table(name: str) -> dict[str, dict[str, float]]:
    return {k: t.si for k, t in load_tables(CONFIG_DIR / "benchmarks" / f"{name}.yaml").items()}


def main() -> None:
    sim, tour = Simulator.load(), table("trackman_tour_2023")

    print("FLIGHT  published launch in, trajectory out (simulated / published)")
    print(f"  {'':22s}{'carry yd':>14s}{'apex yd':>14s}{'landing deg':>14s}")
    rows = ["pga_driver", "pga_7i", "lpga_driver", "lpga_7i"]
    f = fly(launch_from_table(tour, rows), sim.flight_params)
    for i, r in enumerate(rows):
        cells = [
            f"{getattr(f, c)[i] / u:.0f} / {tour[c][r] / u:.0f}"
            for c, u in (("carry", YARD), ("apex", YARD), ("landing_angle", DEG))
        ]
        role = "fit" if r.startswith("pga") else "holdout"
        print(f"  {r:13s}{role:9s}" + "".join(f"{c:>14s}" for c in cells))

    print("\nIMPACT  published delivery in, launch out (simulated / published)")
    print("  Spin is matched by choosing strike height, so it is not a test, except for lpga 6i.")
    print(f"  {'':22s}{'ball mph':>14s}{'launch deg':>14s}{'spin rpm':>14s}")
    fit = ImpactFit()
    theta = np.array([getattr(sim.impact_params, name) for name in IMPACT])
    heights = sim.population.anchors["driver_strike_high"]
    iron = fit.strike_for_spin("m_tour", "6i", theta)
    cases = [(g, "driver", heights[g] * 1e3) for g in heights]
    for group, slot, high in [*cases, ("m_tour", "6i", iron), ("f_tour", "6i", iron)]:
        p, t = fit.predict(group, slot, theta, high), fit.target(group, slot)
        role = "fit" if group.startswith("m_") else "holdout"
        cells = [f"{p[0]:.0f} / {t[0]:.0f}", f"{p[1]:.1f} / {t[1]:.1f}", f"{p[2]:.0f} / {t[2]:.0f}"]
        print(f"  {group + ' ' + slot:17s}{role:5s}" + "".join(f"{c:>14s}" for c in cells))

    print("\nPOPULATION  golfers drawn from the prior, reference clubs, group means")
    print(
        f"  {'':14s}{'club mph':>10s}{'ball mph':>10s}{'launch':>8s}{'spin':>7s}{'carry':>7s}"
        f"{'total':>7s}{'carry sd':>10s}{'lateral sd':>12s}"
    )
    for label, handicap, female in (
        ("men 0", 0, False),
        ("men 10", 10, False),
        ("men 20", 20, False),
        ("women 15", 15, True),
    ):
        for slot in ("driver", "7i"):
            g = make_generator(0)
            golfers = sim.population.sample(1000, g, handicap=handicap, female=female)
            s = sim.swing(golfers, slot, 15, g)
            print(
                f"  {label:9s}{slot:7s}"
                f"{s.delivery.club_speed.mean() / MPH:8.0f}"
                f"{s.launch.ball_speed.mean() / MPH:10.0f}"
                f"{s.launch.launch_angle.mean() / DEG:8.1f}"
                f"{s.launch.spin_rate.mean() / RPM:7.0f}"
                f"{s.flight.carry.mean() / YARD:7.0f}"
                f"{s.flight.total.mean() / YARD:7.0f}"
                f"{s.flight.carry.std(1).mean() / YARD:10.1f}"
                f"{s.flight.lateral.std(1).mean() / YARD:12.1f}"
            )

    study = sim.population.of_source("r22")  # golfers at the report's own club speeds, A-108
    r22 = {"driver": table("r22_01_driver"), "6i": table("r22_01_6iron")}
    print("\n  R22-01, handicap categories 1-4, every shot (simulated / published)")
    print(
        f"  {'':14s}{'club mph':>11s}{'smash':>14s}{'carry yd':>12s}{'carry sd':>10s}"
        f"{'lateral sd':>12s}{'run yd':>11s}{'<40 yd':>8s}"
    )
    for slot, published in r22.items():
        for sex in ("m", "f"):
            for i, handicap in enumerate(R22_HANDICAP[1:], start=1):
                g, row = make_generator(1), f"{sex}_{i}"
                golfers = study.sample(1000, g, handicap=handicap, female=sex == "f")
                s = sim.swing(golfers, slot, 10, g)
                smash = (s.launch.ball_speed / s.delivery.club_speed).mean()
                pairs = (
                    (s.delivery.club_speed.mean(), "club_speed", MPH, 11, 0),
                    (smash, "smash_factor", 1.0, 14, 2),
                    (s.flight.carry.mean(), "carry", YARD, 12, 0),
                    (s.flight.carry.std(), "carry_sd", YARD, 10, 0),
                    (s.flight.lateral.std(), "lateral_sd", YARD, 12, 0),
                )
                cells = "".join(
                    f"{f'{x / u:.{d}f} / {published[c][row] / u:.{d}f}':>{w}s}"
                    for x, c, u, w, d in pairs
                )
                run = (s.flight.total - s.flight.carry).mean() / YARD
                published_run = (published["total"][row] - published["carry"][row]) / YARD
                short = 100 * (s.flight.carry < 40 * YARD).double().mean()
                cells += f"{f'{run:.0f} / {published_run:.0f}':>11s}{short:>7.1f}%"
                print(f"  {slot + ' ' + row:14s}{cells}")

    print("\n  Men with a 20 handicap, driver, thirds by club speed")
    g = make_generator(3)
    golfers = sim.population.sample(3000, g, handicap=20, female=False)
    s = sim.swing(golfers, "driver", 20, g)
    thirds = s.delivery.club_speed.mean(1).argsort().chunk(3)
    for label, i in zip(("slow", "middle", "fast"), thirds, strict=True):
        print(
            f"    {label:7s}{s.delivery.club_speed[i].mean() / MPH:.0f} mph, face scatter "
            f"{s.delivery.face_angle[i].std(1).mean() / DEG:.1f} deg, strike scatter "
            f"{s.delivery.strike_toe[i].std(1).mean() * 1e3:.0f} mm, lateral scatter "
            f"{s.flight.lateral[i].std(1).mean() / YARD:.0f} yd"
        )
    print("  What makes a handicap: effect of one sd of each trait, in sds of handicap level")
    for sex in ("male", "female"):
        w = sim.population.skills.weights(sex)
        print(f"    {sex:7s}" + "  ".join(f"{k} {v:+.2f}" for k, v in w.items()))

    yang = table("yang_2024_7iron")
    arccos = table("arccos_2026_drives")
    print("  7-iron, longest 2 of 5 shots, Yang et al. 2024 (never fitted)")
    for key, handicap in (("lh", 4.3), ("hh", 29.1)):
        g = make_generator(1)
        golfers = sim.population.sample(2000, g, handicap=handicap, female=False)
        s = sim.swing(golfers, "7i", 5, g)
        best = s.flight.carry.topk(2, dim=1).indices
        parts = (s.delivery.club_speed, s.launch.ball_speed, s.launch.launch_angle, s.flight.carry)
        club, ball, launch, carry = (x.gather(1, best).mean().item() for x in parts)
        print(
            f"    handicap {handicap:4.1f}: smash {ball / club:.2f} / "
            f"{yang['ball_speed'][key] / yang['club_speed'][key]:.2f}, launch "
            f"{launch / DEG:.1f} / {yang['launch_angle'][key] / DEG:.1f} deg, carry "
            f"{carry / YARD:.0f} / {yang['carry'][key] / YARD:.0f} yd"
        )
    print("  Driving distance, Arccos on-course totals (never fitted)")
    for key, value in arccos["total"].items():
        g = make_generator(2)
        golfers = sim.population.sample(
            800, g, handicap=float(key[2:]), female=key.startswith("f_")
        )
        total = sim.swing(golfers, "driver", 15, g).flight.total.mean() / YARD
        print(f"    {key:7s} {total:.0f} / {value / YARD:.0f} yd")

    rows = assumption_rows(CONFIG_DIR.parent / "docs" / "assumptions.md")
    print("\nASSUMPTIONS ", dict(Counter(str(r["confidence"]) for r in rows)))
    for r in rows:
        if r["confidence"] == "guess":
            print(f"  {r['id']}  {r['statement']}")


if __name__ == "__main__":
    main()
