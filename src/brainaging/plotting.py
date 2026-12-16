"""Shared look of the article figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import io
from .config import ATLAS_LABELS, ATLASES, FIGURES, RESULTS
from .stats import significant_intervals

AGE_STYLE = {
    "young_adult": dict(color="darkorchid", marker="^", label="Young Adult"),
    "aging": dict(color="forestgreen", marker="v", label="Aging"),
}
RANDOM_STYLE = {
    "young_adult": dict(color="dimgrey", marker="^", linestyle="--", label="Young Adult - randomized"),
    "aging": dict(color="darkgrey", marker="v", linestyle="--", label="Aging - randomized"),
}
SEX_STYLE = {
    ("young_adult", "F"): dict(color="royalblue", marker="^", label="Female - Young Adult"),
    ("young_adult", "M"): dict(color="firebrick", marker="^", label="Male - Young Adult"),
    ("aging", "F"): dict(color="cornflowerblue", marker="v", label="Female - Aging"),
    ("aging", "M"): dict(color="lightcoral", marker="v", label="Male - Aging"),
}
# bars of the significant density intervals: comparison -> style
AGE_BARS = {"age": dict(color="black", text="black", label="Young Adult vs. Aging, p ≤ 0.01")}
SEX_BARS = {
    "sex_young_adult": dict(color="black", text="black", label="Female vs. Male, Young Adult, p ≤ 0.01"),
    "sex_aging": dict(color="darkgrey", text="dimgrey", label="Female vs. Male, Aging, p ≤ 0.01"),
}
BAR_Y, BAR_SPACING = 0.04, 0.075  # in axes fraction


def clean_axes(ax):
    ax.tick_params(direction="in", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_curve(ax, df, measure, color, marker, label, linestyle="-"):
    """Mean over the subjects at each density, with a band of +/- 1 standard deviation."""
    by_density = df.groupby("density")[measure]
    mean, sd = by_density.mean(), by_density.std()
    ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.2, linewidth=0.5)
    ax.plot(mean.index, mean, color=color, linestyle=linestyle, linewidth=1.2)
    tens = mean[np.isclose(mean.index * 10 % 1, 0) | np.isclose(mean.index * 10 % 1, 1)]
    ax.plot(tens.index, tens, linestyle="", marker=marker, markersize=6,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.8)
    return Line2D([], [], color=color, linestyle=linestyle, linewidth=1.2, marker=marker,
                  markersize=6, markeredgecolor="white", label=label)


def plot_significance(ax, tests, measure, atlas, bars):
    """Thin horizontal bars, just above the x axis, over the significant densities.

    Returns the legend handles and, for ``label_intervals``, the bars of each row.
    """
    handles, rows = [], []
    for i, (comparison, style) in enumerate(bars.items()):
        table = tests.query("measure == @measure and comparison == @comparison and atlas == @atlas")
        y = BAR_Y + BAR_SPACING * (len(bars) - 1 - i)
        intervals = significant_intervals(table)
        for start, end in intervals:
            # half a density step on each side, so a single density is still visible
            ax.plot([start - 0.005, end + 0.005], [y, y], transform=ax.get_xaxis_transform(),
                    color=style["color"], linewidth=2.2, solid_capstyle="butt")
        handles.append(Line2D([], [], color=style["color"], linewidth=2.2, label=style["label"]))
        rows.append((ax, y, style["text"], intervals))
    return handles, rows


def interval_text(start, end):
    return f"{start:.2f}" if start == end else f"{start:.2f}–{end:.2f}"


def label_intervals(fig, ax, y, color, intervals, fontsize=6, gap=8):
    """Write the density range over each bar, inside the axes.

    Labels that would overlap are merged into one ("0.42–0.44, 0.46–0.48"). Call it after
    the final layout, because the room available depends on the size of the axes.
    """
    xmin, xmax = ax.get_xlim()
    # visible part of each bar, as [first, last, texts]
    groups = [[max(a - 0.005, xmin), min(b + 0.005, xmax), [interval_text(a, b)]]
              for a, b in intervals if a - 0.005 < xmax and b + 0.005 > xmin]
    renderer = fig.canvas.get_renderer()
    left_edge, right_edge = ax.get_window_extent(renderer).x0, ax.get_window_extent(renderer).x1
    to_display, to_data = ax.transData.transform, ax.transData.inverted().transform

    while True:
        texts, spans = [], []
        for first, last, parts in groups:
            text = ax.text(0, y + 0.012, ", ".join(parts), transform=ax.get_xaxis_transform(),
                           fontsize=fontsize, color=color, ha="left", va="bottom", zorder=5,
                           path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])
            width = text.get_window_extent(renderer).width
            center = to_display(((first + last) / 2, 0))[0]
            left = min(max(center - width / 2, left_edge), right_edge - width)
            text.set_x(to_data((left, 0))[0])
            texts.append(text)
            spans.append((left, left + width))
        clash = next((i for i in range(len(spans) - 1) if spans[i][1] + gap > spans[i + 1][0]), None)
        if clash is None:
            return
        for text in texts:
            text.remove()
        first, _, parts = groups[clash]
        _, last, more = groups.pop(clash + 1)
        groups[clash] = [first, last, parts + more]


def density_figure(filename, measures, by="age", xlim=(0.1, 0.7), randomized=False, height=4.0):
    """One column per atlas and one row per measure.

    measures: {column: (axis label, (ymin, ymax))};  by: "age" or "sex".
    """
    tests = pd.read_csv(RESULTS / "tables" / "density_comparisons.csv")
    significance_rows = []
    fig, axes = plt.subplots(len(measures), len(ATLASES), figsize=(7.5, height),
                             sharex=True, sharey="row", squeeze=False)
    for column, atlas in enumerate(ATLASES):
        curves = []  # (data, style)
        for group in AGE_STYLE:
            if by == "age":
                curves.append((io.load_results("network_measures", atlas, group), AGE_STYLE[group]))
                if randomized:
                    curves.append((io.load_results("random_networks", atlas, group), RANDOM_STYLE[group]))
            else:
                df = io.load_with_demographics("network_measures", atlas, group)
                curves += [(df[df["sex"] == sex], SEX_STYLE[group, sex]) for sex in ("F", "M")]

        for row, (measure, (label, ylim)) in enumerate(measures.items()):
            ax = axes[row, column]
            handles = [plot_curve(ax, df, measure, **style) for df, style in curves]
            bar_handles, rows = plot_significance(ax, tests, measure, atlas, AGE_BARS if by == "age" else SEX_BARS)
            handles += bar_handles
            significance_rows += rows
            ax.set_ylim(ylim)
            clean_axes(ax)
            if column == 0:
                ax.set_ylabel(label, fontsize=11, weight="bold")
        axes[0, column].set_title(ATLAS_LABELS[atlas], fontsize=12, weight="bold")
        axes[-1, column].set_xlabel("Density", fontsize=12, weight="bold")
    axes[0, 0].set_xlim(xlim)
    axes[0, 0].set_xticks(np.arange(0.2, xlim[1] + 0.01, 0.2))

    for letter, ax in zip("abcdef", axes.flat):
        ax.text(0.03, 1.0, f"({letter})", transform=ax.transAxes, weight="bold", fontsize=9, va="top")
    fig.tight_layout()
    for row in significance_rows:
        label_intervals(fig, *row)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.03),
               ncol=2 if by == "sex" else 3, fontsize=8, frameon=False)
    save(fig, filename)


def write_means(ax, data, positions, fontsize=8):
    """Mean of each box in a row near the bottom of the axes (the white diamonds mark them)."""
    for x, values in zip(positions, data):
        ax.text(x, 0.035, f"{values.mean():.3f}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fontsize)


def box_legend(fig, styles, top):
    """Legend of the box colors, centered above the figure."""
    fig.legend(handles=[Patch(facecolor=s["color"], edgecolor="#333333", label=s["label"]) for s in styles],
               loc="lower center", bbox_to_anchor=(0.5, top), ncol=2, fontsize=9, frameon=False)


def von_neumann_age_figure(filename, measure, ylabel, ylim):
    """Boxes of Young Adult and Aging for each atlas, with the Mann-Whitney stars."""
    tests = pd.read_csv(RESULTS / "tables" / "von_neumann_comparisons.csv")
    tests = tests[tests["measure"] == measure].set_index(["comparison", "atlas"])
    colors = [style["color"] for style in AGE_STYLE.values()]
    step = (ylim[1] - ylim[0]) / 32  # spacing of the brackets, relative to the axis

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, atlas in enumerate(ATLASES):
        data = [io.load_results("von_neumann", atlas, group)[measure] for group in AGE_STYLE]
        positions = [i - 0.22, i + 0.22]
        _, tops = boxes(ax, data, positions, colors, width=0.34)
        write_means(ax, data, positions)
        bracket(ax, *positions, max(tops) + step, tests.loc[("age", atlas), "stars"], 0.6 * step)

    clean_axes(ax)
    ax.set_xticks([x for i in range(3) for x in (i - 0.22, i, i + 0.22)],
                  [text for label in ATLAS_LABELS.values() for text in ("YA", f"\n{label}", "A")], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(ylim)
    ax.set_ylabel(ylabel, fontsize=11, weight="bold")
    ax.set_xlabel("Atlas", fontsize=11, weight="bold")
    fig.tight_layout()
    box_legend(fig, AGE_STYLE.values(), top=0.98)
    save(fig, filename)


def von_neumann_sex_figure(filename, measure, ylabel, ylim, yticks, scale=1.0):
    """Boxes of female and male in each age group, one panel per atlas, with Mann-Whitney stars.

    ``scale`` shrinks the spacing of the brackets for axes with a smaller range.
    """
    tests = pd.read_csv(RESULTS / "tables" / "von_neumann_comparisons.csv")
    tests = tests[tests["measure"] == measure].set_index(["comparison", "atlas"])
    # (comparison, first box, second box, bracket level)
    brackets = [("sex_young_adult", 0, 1, 0), ("sex_aging", 2, 3, 0), ("age_female", 0, 2, 1), ("age_male", 1, 3, 2)]

    fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True, sharey=True)
    sizes = set()
    for letter, ax, atlas in zip("abc", axes, ATLASES):
        df = {group: io.load_with_demographics("von_neumann", atlas, group) for group in ("young_adult", "aging")}
        data = [df[group].loc[df[group]["sex"] == sex, measure] for group, sex in SEX_STYLE]
        sizes.add(tuple(len(values) for values in data))
        _, tops = boxes(ax, data, range(4), [style["color"] for style in SEX_STYLE.values()])
        write_means(ax, data, range(4))
        for comparison, first, second, level in brackets:
            bracket(ax, first, second, max(tops) + (0.15 + 0.5 * level) * scale,
                    tests.loc[(comparison, atlas), "stars"], 0.08 * scale)
        clean_axes(ax)
        ax.set_title(f"({letter}) {ATLAS_LABELS[atlas]}", fontsize=11, weight="bold", loc="left")
        ax.set_ylabel(ylabel, fontsize=9, weight="bold")

    (n,) = sizes  # one label serves the three panels, so the groups must be the same in every atlas
    axes[0].set_ylim(ylim)
    axes[0].set_yticks(yticks)
    axes[-1].set_xticks(range(4), [f"{name}\nn = {size}" for name, size in
                                   zip(("F - YA", "M - YA", "F - Aging", "M - Aging"), n)], fontsize=9)
    fig.tight_layout()
    box_legend(fig, SEX_STYLE.values(), top=0.99)
    save(fig, filename)


def bracket(ax, x1, x2, y, text, height):
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y], color="#333333", linewidth=1.2)
    ax.text((x1 + x2) / 2, y + height, text, ha="center", va="bottom", fontsize=9)


def boxes(ax, data, positions, colors, width=0.5):
    """Box = quartiles and median; white diamond = mean; whiskers = 1.5 IQR; outliers are not drawn."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.8)
    drawn = ax.boxplot(data, positions=positions, widths=width, showfliers=False, patch_artist=True,
                       medianprops=dict(color="#333333", linewidth=1.5), boxprops=dict(linewidth=1.2),
                       whiskerprops=dict(color="#333333", linewidth=1.2),
                       capprops=dict(color="#333333", linewidth=1.2), showmeans=True,
                       meanprops=dict(marker="D", markersize=4.5, markerfacecolor="white",
                                      markeredgecolor="#333333", markeredgewidth=0.9))
    for patch, color in zip(drawn["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#333333")
    tops = [line.get_ydata().max() for line in drawn["caps"][1::2]]
    bottoms = [line.get_ydata().min() for line in drawn["caps"][0::2]]
    return bottoms, tops


def save(fig, filename):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{filename}.png", bbox_inches="tight", dpi=450)
    # no date in the file, so running the script again does not change it
    fig.savefig(FIGURES / f"{filename}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"saved figures/{filename}.png and .pdf")
