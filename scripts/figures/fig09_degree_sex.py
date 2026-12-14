"""Fig. 9: degree-distribution entropy, female vs. male."""
from brainaging.plotting import density_figure

density_figure(
    "fig09_degree_sex",
    {"degree_entropy": ("Degree-Distribution\nEntropy", (2.5, 5.5))},
    by="sex", xlim=(0.1, 1.0), height=3.3,
)
