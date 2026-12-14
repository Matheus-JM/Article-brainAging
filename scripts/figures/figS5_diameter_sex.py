"""Supplementary: network diameter, female vs. male."""
from brainaging.plotting import density_figure

density_figure("figS5_diameter_sex", {"diameter": ("Diameter", (1.5, 6))},
               by="sex", xlim=(0.1, 1.0))
