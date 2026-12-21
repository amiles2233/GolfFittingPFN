"""Unit conversions. The simulator works in SI (m, s, kg, rad, rad/s); convert at the edges.

Each constant is the SI value of one unit, so `x_si = x * MPH` and `x_mph = x_si / MPH`.
The length and speed factors are exact by definition.
"""

import math

INCH = 0.0254  # m
YARD = 0.9144  # m
MILE = 1609.344  # m
MPH = MILE / 3600.0  # m/s
GRAM = 1e-3  # kg
DEG = math.pi / 180.0  # rad
RPM = 2.0 * math.pi / 60.0  # rad/s
