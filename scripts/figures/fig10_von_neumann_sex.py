"""Fig. 10: Von Neumann entropy by sex and age group. Text under the boxes: mean ± SD."""
import matplotlib.pyplot as plt
import pandas as pd

from brainaging import io
from brainaging.config import ATLAS_LABELS, ATLASES, RESULTS
from brainaging.plotting import SEX_STYLE, boxes, bracket, clean_axes, mean_sd_text, save

tests = pd.read_csv(RESULTS / "tables" / "von_neumann_comparisons.csv")
tests = tests[tests["measure"] == "von_neumann_entropy"].set_index(["comparison", "atlas"])
# (comparison, first box, second box, bracket level)
BRACKETS = [("sex_young_adult", 0, 1, 0), ("sex_aging", 2, 3, 0), ("age_female", 0, 2, 1), ("age_male", 1, 3, 2)]

fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True, sharey=True)
for letter, ax, atlas in zip("abc", axes, ATLASES):
    df = {group: io.load_with_demographics("von_neumann", atlas, group) for group in ("young_adult", "aging")}
    data = [df[group].loc[df[group]["sex"] == sex, "von_neumann_entropy"] for group, sex in SEX_STYLE]
    bottoms, tops = boxes(ax, data, range(4), [style["color"] for style in SEX_STYLE.values()])
    for x, (values, bottom) in enumerate(zip(data, bottoms)):
        ax.text(x, bottom - 0.08, mean_sd_text(values), ha="center", va="top", fontsize=8)
    for comparison, first, second, level in BRACKETS:
        bracket(ax, first, second, max(tops) + 0.15 + 0.5 * level, tests.loc[(comparison, atlas), "stars"], 0.08)
    clean_axes(ax)
    ax.set_title(f"({letter}) {ATLAS_LABELS[atlas]}", fontsize=11, weight="bold", loc="left")
    ax.set_ylabel("Von Neumann Entropy", fontsize=9, weight="bold")

axes[0].set_ylim(2.4, 7.1)
axes[0].set_yticks(range(3, 7))
axes[-1].set_xticks(range(4), ["Female\nYoung Adult", "Male\nYoung Adult", "Female\nAging", "Male\nAging"], fontsize=9)
fig.tight_layout()
save(fig, "fig10_von_neumann_sex")
