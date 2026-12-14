"""Supplementary: network diameter, Young Adult vs. Aging."""
from brainaging.plotting import density_figure

density_figure("figS2_diameter_age", {"diameter": ("Diameter", (1.5, 6))},
               xlim=(0.1, 1.0), randomized=True, height=3.5)
