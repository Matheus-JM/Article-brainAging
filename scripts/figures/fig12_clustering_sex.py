"""Fig. 12: clustering coefficient, female vs. male."""
from brainaging.plotting import density_figure

density_figure(
    "fig12_clustering_sex",
    {"clustering": ("Clustering", (0.30, 1.0))},
    by="sex", xlim=(0.1, 1.0),
)
