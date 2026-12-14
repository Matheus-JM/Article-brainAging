"""Supplementary: average shortest path length, Young Adult vs. Aging."""
from brainaging.plotting import density_figure

density_figure("figS3_distance_age", {"mean_distance": ("Average Distance", (0.9, 2.0))},
               xlim=(0.1, 1.0), randomized=True, height=3.5)
