"""Supplementary: average shortest path length, female vs. male."""
from brainaging.plotting import density_figure

density_figure("figS4_distance_sex", {"mean_distance": ("Average Distance", (0.9, 2.1))},
               by="sex", xlim=(0.1, 1.0), height=3.5)
