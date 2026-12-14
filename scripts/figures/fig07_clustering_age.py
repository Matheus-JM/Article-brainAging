"""Fig. 7: clustering coefficient, Young Adult vs. Aging."""
from brainaging.plotting import density_figure

density_figure(
    "fig07_clustering_age",
    {"clustering": ("Clustering", (0.30, 0.90))},
    xlim=(0.1, 0.8), randomized=True,
)
