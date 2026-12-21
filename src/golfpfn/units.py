"""Unit conversions. The simulator works in SI (m, s, kg, rad, rad/s); convert at the edges.

Each constant is the SI value of one unit, so `x_si = x * MPH` and `x_mph = x_si / MPH`.
The length and speed factors are exact by definition.
"""

import math

INCH = 0.0254  # m
FOOT = 0.3048  # m
YARD = 0.9144  # m
MILE = 1609.344  # m
MPH = MILE / 3600.0  # m/s
GRAM = 1e-3  # kg
DEG = math.pi / 180.0  # rad
RPM = 2.0 * math.pi / 60.0  # rad/s

_SI = {
    "1": 1.0,
    "rad": 1.0,
    "deg": DEG,
    "m": 1.0,
    "mm": 1e-3,
    "in": INCH,
    "ft": FOOT,
    "yd": YARD,
    "kg": 1.0,
    "g": GRAM,
    "s": 1.0,
    "m/s": 1.0,
    "mph": MPH,
    "rad/s": 1.0,
    "rpm": RPM,
    "m/s^2": 1.0,
    "kg/m^3": 1.0,
    "m^2/s": 1.0,
    "g*cm^2": 1e-7,
    "flex": 1.0,  # shaft flex steps, see configs/prior/clubs.yaml
    "stroke": 1.0,  # handicap
}


def to_si(unit: str) -> float:
    """SI value of one `unit`. Accepts a known unit or a ratio of two, such as `mph/in`."""
    if unit in _SI:
        return _SI[unit]
    numerator, _, denominator = unit.partition("/")
    if numerator in _SI and denominator in _SI:
        return _SI[numerator] / _SI[denominator]
    raise ValueError(f"unknown unit: {unit!r}")
