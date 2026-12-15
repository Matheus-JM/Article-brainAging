"""Supplementary: density limits used in the figures (Young Adult, Brainnetome).

Lower limit: mean degree <k> = 2 ln(N). Upper limit: density from which the clustering
of the real and of the randomized networks is no longer different (p > 0.05).
"""
import matplotlib.pyplot as plt
import numpy as np

from brainaging import io
from brainaging.harmonization import cortical_mask
from brainaging.plotting import clean_axes, plot_curve, save
from brainaging.stats import compare_densities

ATLAS, GROUP = "brainnetome", "young_adult"
real = io.load_results("network_measures", ATLAS, GROUP)
random = io.load_results("random_networks", ATLAS, GROUP)

n = cortical_mask(ATLAS).sum()
lower = 2 * np.log(n) / (n - 1)
tests = compare_densities(real, random, "clustering")
upper = tests.loc[(tests["p_mwu"] <= 0.05) | (tests["p_ttest"] <= 0.05), "density"].max() + 0.01
print(f"lower limit {lower:.3f}, upper limit {upper:.2f}")

fig, ax = plt.subplots(figsize=(5, 4))
handles = [plot_curve(ax, real, "clustering", "firebrick", "^", "Real network"),
           plot_curve(ax, random, "clustering", "dimgrey", "v", "Randomized network", "--")]
arrow = dict(arrowstyle="<|-|>", color="black", linewidth=1)
for limit in (lower, upper):
    ax.axvline(limit, color="green", linewidth=1)
ax.annotate("", xy=(0, 0.85), xytext=(lower, 0.85), arrowprops=arrow)
ax.text(lower + 0.02, 0.85, r"$\langle k \rangle < 2\,\ln N$", va="center", fontsize=10)
ax.annotate("", xy=(upper, 0.70), xytext=(1, 0.70), arrowprops=arrow)
ax.text((1 + upper) / 2, 0.68, "p > 0.05", ha="center", va="top", fontsize=10)
clean_axes(ax)
ax.set(xlim=(0, 1), ylim=(0.5, 1))
ax.set_xlabel("Density", fontsize=12, weight="bold")
ax.set_ylabel("Clustering", fontsize=12, weight="bold")
ax.legend(handles=handles, fontsize=9, loc="upper center")
save(fig, "figS1_limits")
