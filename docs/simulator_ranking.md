# Assumptions ranked by effect on true carry gaps

800 simulated golfers per club, 256 shots a club, seed 20281228; `scripts/rank_assumptions.py`. Each assumption moved from the low to the high end of its range, all else fixed.

| Assumption | Club | Section | Range | Confidence | Gap moves, mean yd | rms yd | Best club changes |
|---|---|---|---|---|---|---|---|
| driver_cor_by_era | driver | 2 | -0.05 to 0 1 | plausible | +6.65 | 6.84 | 36.4% |
| driver_moi_by_era | driver | 2 | -2565 to 1100 g*cm^2 | plausible | +4.87 | 5.87 | 78.4% |
| driver_face_falloff_by_head | driver | 2 | 0 to 1 1 | guess | -4.18 | 4.63 | 29.6% |
| iron_cor_by_head | 7i | 3 | -0.03 to 0.03 1 | guess | +4.43 | 4.54 | 28.1% |
| block_offset | driver | 6 | 0 to 0.014 1 | plausible | +3.71 | 3.79 | 19.6% |
| unexplained_loft | driver | 1 | 0 to 2 1 | guess | -0.26 | 2.99 | 13.8% |
| driver_cg_depth_by_head | driver | 2 | -13 to 7 mm | guess | +0.32 | 2.72 | 59.2% |
| block_offset | 7i | 6 | 0 to 0.014 1 | plausible | +2.48 | 2.51 | 16.5% |
| iron_sweet_spot_height | 7i | 3 | 0.5 to 2 1 | plausible | -0.49 | 2.11 | 16.6% |
| unexplained_speed | driver | 1 | 0 to 2 1 | guess | -0.01 | 1.90 | 9.1% |
| iron_sweet_spot_along_face | 7i | 3 | -5 to 5 mm | plausible | +0.93 | 1.87 | 15.1% |
| warm_up | driver | 6 | 0 to 0.006 1 | plausible | +1.59 | 1.63 | 12.2% |
| unexplained_speed | 7i | 1 | 0 to 2 1 | guess | +0.00 | 1.26 | 6.2% |
| unexplained_face | driver | 1 | 0 to 2 1 | guess | -0.14 | 1.09 | 11.9% |
| warm_up | 7i | 6 | 0 to 0.006 1 | plausible | +1.06 | 1.08 | 8.4% |
| speed_per_head_mass_mean | driver | 1 | -0.13 to -0.02 mph/g | plausible | -0.02 | 1.03 | 6.6% |
| unexplained_strike_toe | driver | 1 | 0 to 2 1 | guess | -0.15 | 1.01 | 8.6% |
| driver_moi_within_year | driver | 2 | -500 to 500 g*cm^2 | plausible | +0.84 | 0.99 | 25.0% |
| iron_moi_factor | 7i | 3 | 1 to 2.74 1 | plausible | +0.07 | 0.97 | 19.2% |
| speed_per_shaft_mass_mean | 7i | 1 | -0.045 to -0.015 mph/g | plausible | +0.02 | 0.93 | 4.0% |
| unexplained_loft | 7i | 1 | 0 to 2 1 | guess | -0.01 | 0.76 | 11.4% |
| strike_scatter | driver | 5 | 0.7 to 1.3 1 | plausible | +0.08 | 0.74 | 21.9% |
| speed_per_length_mean | driver | 1 | 0.6 to 1.1 mph/in | guess | -0.02 | 0.70 | 5.6% |
| driver_face_falloff | driver | 4 | 0 to 0.045 1 | guess | -0.04 | 0.69 | 17.0% |
| speed_per_head_mass_mean | 7i | 1 | -0.13 to -0.02 mph/g | plausible | -0.02 | 0.67 | 3.0% |
| iron_moi_by_head | 7i | 3 | -270 to 270 g*cm^2 | plausible | +0.58 | 0.65 | 10.2% |
| speed_per_length_spread | driver | 1 | 0.3 to 1 1 | guess | -0.01 | 0.63 | 4.6% |
| speed_per_shaft_mass_mean | driver | 1 | -0.045 to -0.015 mph/g | plausible | +0.01 | 0.57 | 4.9% |
| speed_per_length_mean | 7i | 1 | 0.6 to 1.1 mph/in | guess | -0.01 | 0.38 | 1.5% |
| face_per_head_mass_mean | driver | 1 | 0 to 0.06 deg/g | plausible | -0.02 | 0.33 | 5.5% |
| speed_per_length_spread | 7i | 1 | 0.3 to 1 1 | guess | -0.01 | 0.33 | 0.9% |
| unexplained_face | 7i | 1 | 0 to 2 1 | guess | -0.05 | 0.32 | 2.0% |
| unexplained_strike_toe | 7i | 1 | 0 to 2 1 | guess | -0.03 | 0.25 | 3.2% |
| strike_scatter | 7i | 5 | 0.7 to 1.3 1 | plausible | +0.01 | 0.21 | 8.4% |
| cor_falls_with_speed | driver | 4 | 0.6 to 1.25 1 | plausible | -0.01 | 0.10 | 10.6% |
| cor_falls_with_speed | 7i | 4 | 0.6 to 1.25 1 | plausible | -0.00 | 0.10 | 3.9% |
| face_per_head_mass_mean | 7i | 1 | 0 to 0.06 deg/g | plausible | -0.01 | 0.09 | 1.2% |
