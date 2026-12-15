"""Fig. 3: geodesic entropy and its standard deviation, Young Adult vs. Aging."""
from brainaging.plotting import density_figure

density_figure(
    "fig03_geodesic_age",
    {"geodesic_entropy": ("Geodesic Entropy", (0.40, 0.85)),
     "geodesic_entropy_sd": ("SD Geodesic Entropy", (0.03, 0.13))},
    randomized=True, height=5.0,
)
