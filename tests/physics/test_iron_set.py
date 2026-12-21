"""Through a set of irons: delivered loft from the across-set rule, then impact and flight.

Fitting changes loft, so the model must get the effect of loft right, not only one club. Delivery
here is the published PGA club speed and attack angle, with dynamic loft from the 6-iron's
published value plus iron_loft_per_static_loft times the difference in catalogue loft.

Source: TrackMan 2023 tour averages (`trackman-tour-averages`). The PGA rows were fitted (spin and
ball speed through impact, carry through aerodynamics), so these bands are a consistency check:
6 yd of carry per club and 8 yd on the 4-iron to 9-iron gap, about twice the flight model's rms
carry error. LPGA 6-iron to 9-iron are a holdout. The LPGA 4- and 5-iron rows are left out: their
carry does not follow from their own launch conditions (118 mph ball speed carries 175 yd, while
the LPGA hybrid's 125 mph carries 178), so they are not comparable with the rest of the table.
"""

import numpy as np
import pytest
import torch
from calibrate_physics import IMPACT, ImpactFit

from golfpfn.sim.flight import FlightParams, fly
from golfpfn.sim.impact import Launch, spin_vector
from golfpfn.units import DEG, MPH, RPM, YARD


@pytest.fixture(scope="module")
def chain():
    fit = ImpactFit()
    theta = np.array([getattr(fit.base, name) for name in IMPACT])
    per_static = fit.pop["iron_loft_per_static_loft"].si
    flight = FlightParams.load()

    def carry(tour: str, slot: str) -> tuple[float, float, float]:
        group = {"pga": "m_tour", "lpga": "f_tour"}[tour]
        high_mm = fit.anchors["iron_strike_high"][group] * 1e3
        static = fit.clubs[slot].loft - fit.clubs["6i"].loft
        loft = fit.combine["dynamic_loft"][f"{tour}_6i"] + per_static * float(static)
        ball, launch, spin = fit.predict(group, slot, theta, high_mm, loft)
        zero = torch.zeros(1, dtype=torch.float64)
        angle = zero + launch * DEG
        shot = Launch(
            zero + ball * MPH,
            angle,
            zero,
            spin_vector(zero + spin * RPM, zero, angle, zero),
            zero,
            zero,
        )
        published = fit.tour["carry"][f"{tour}_{slot}"] / YARD
        return fly(shot, flight).carry.item() / YARD, published, spin

    return carry, fit


@pytest.mark.parametrize("slot", ["4i", "5i", "6i", "7i", "8i", "9i"])
def test_pga_irons_carry(chain, slot):
    carry, fit = chain
    model, published, spin = carry("pga", slot)
    assert model == pytest.approx(published, abs=6.0)
    assert spin == pytest.approx(fit.tour["spin_rate"][f"pga_{slot}"] / RPM, rel=0.1)


def test_pga_gap_from_4_iron_to_9_iron(chain):
    carry, _ = chain
    (long, long_pub, _), (short, short_pub, _) = carry("pga", "4i"), carry("pga", "9i")
    assert long - short == pytest.approx(long_pub - short_pub, abs=8.0)


def test_lpga_gap_from_6_iron_to_9_iron(chain):
    """Holdout: slower swings, about amateur men's speed."""
    carry, _ = chain
    (long, long_pub, _), (short, short_pub, _) = carry("lpga", "6i"), carry("lpga", "9i")
    assert long - short == pytest.approx(long_pub - short_pub, abs=8.0)
