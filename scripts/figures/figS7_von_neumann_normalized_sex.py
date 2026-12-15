"""Supplementary: normalized Von Neumann entropy, S / ln(N), by sex and age group."""
from brainaging.plotting import von_neumann_sex_figure

von_neumann_sex_figure("figS7_von_neumann_normalized_sex", "von_neumann_entropy_normalized",
                       "Normalized\nVon Neumann Entropy", (0.43, 1.16), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], scale=0.14)
