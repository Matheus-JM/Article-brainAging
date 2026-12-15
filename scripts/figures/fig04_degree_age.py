"""Fig. 4: degree-distribution entropy, Young Adult vs. Aging."""
from brainaging.plotting import density_figure

density_figure(
    "fig04_degree_age",
    {"degree_entropy": ("Degree-Distribution\nEntropy", (2.5, 5.5))},
    xlim=(0.1, 1.0), height=3.3,
)
