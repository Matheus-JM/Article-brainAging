"""Fig. 5: Von Neumann entropy, Young Adult vs. Aging. Text under the boxes: mean ± SD."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from brainaging import io
from brainaging.config import ATLAS_LABELS, ATLASES, RESULTS
from brainaging.plotting import AGE_STYLE, boxes, bracket, clean_axes, mean_sd_text, save

tests = pd.read_csv(RESULTS / "tables" / "von_neumann_comparisons.csv").set_index(["comparison", "atlas"])
colors = [style["color"] for style in AGE_STYLE.values()]

fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, atlas in enumerate(ATLASES):
    data = [io.load_results("von_neumann", atlas, group)["von_neumann_entropy"] for group in AGE_STYLE]
    positions = [i - 0.22, i + 0.22]
    bottoms, tops = boxes(ax, data, positions, colors, width=0.34)
    for x, values, bottom in zip(positions, data, bottoms):
        ax.text(x, bottom - 0.06, mean_sd_text(values), ha="center", va="top", fontsize=7)
    bracket(ax, *positions, max(tops) + 0.1, tests.loc[("age", atlas), "stars"], 0.06)

clean_axes(ax)
ax.set_xticks([x for i in range(3) for x in (i - 0.22, i, i + 0.22)],
              [text for label in ATLAS_LABELS.values() for text in ("YA", f"\n{label}", "A")], fontsize=9)
ax.tick_params(axis="x", length=0)
ax.set_ylim(2.8, 6)
ax.set_ylabel("Von Neumann Entropy", fontsize=11, weight="bold")
ax.set_xlabel("Atlas", fontsize=11, weight="bold")
ax.legend(handles=[Patch(facecolor=s["color"], edgecolor="#333333", label=s["label"]) for s in AGE_STYLE.values()],
          fontsize=8, loc="upper left")
save(fig, "fig05_von_neumann_age")
