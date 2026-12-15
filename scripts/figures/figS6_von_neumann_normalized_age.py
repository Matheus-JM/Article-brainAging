"""Supplementary: normalized Von Neumann entropy, S / ln(N), Young Adult vs. Aging."""
from brainaging.plotting import von_neumann_age_figure

von_neumann_age_figure("figS6_von_neumann_normalized_age", "von_neumann_entropy_normalized",
                       "Normalized\nVon Neumann Entropy", (0.5, 1.1))
