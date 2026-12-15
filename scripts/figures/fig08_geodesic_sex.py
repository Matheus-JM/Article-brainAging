"""Fig. 8: geodesic entropy and its standard deviation, female vs. male."""
from brainaging.plotting import density_figure

density_figure(
    "fig08_geodesic_sex",
    {"geodesic_entropy": ("Geodesic Entropy", (0.0, 0.85)),
     "geodesic_entropy_sd": ("SD Geodesic Entropy", (0.0, 0.16))},
    by="sex", xlim=(0.1, 1.0), height=5.0,
)
