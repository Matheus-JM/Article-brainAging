"""Fig. 10: Von Neumann entropy by sex and age group. Text under the boxes: mean ± SD."""
from brainaging.plotting import von_neumann_sex_figure

von_neumann_sex_figure("fig10_von_neumann_sex", "von_neumann_entropy", "Von Neumann Entropy",
                       (2.4, 7.1), range(3, 7))
