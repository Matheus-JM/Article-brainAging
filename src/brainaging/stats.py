"""Statistical comparisons used in the article.

A density is significant when the Mann-Whitney U test AND the independent-samples
t-test both give p <= 0.01. The tables also carry Benjamini-Hochberg q-values and
an effect size, which are not used by the figures.
"""
import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.01


def compare_densities(a: pd.DataFrame, b: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Compare ``measure`` between two sets of subjects at each density they share.

    ``effect_size`` is the rank-biserial correlation: positive when ``a`` tends to
    be larger than ``b``, from -1 to 1.
    """
    values_a = dict(list(a.groupby("density")[measure]))
    values_b = dict(list(b.groupby("density")[measure]))
    rows = []
    for density in sorted(values_a.keys() & values_b.keys()):
        x, y = values_a[density].to_numpy(), values_b[density].to_numpy()
        # Tests need at least 2 subjects per side and real variation: close to density 1 some
        # measures are the same for everyone and differ only by floating-point noise.
        if min(len(x), len(y)) < 2 or np.ptp(np.concatenate([x, y])) < 1e-9:
            continue
        u, p_mwu = stats.mannwhitneyu(x, y)
        _, p_ttest = stats.ttest_ind(x, y)
        rows.append({
            "density": density, "n_a": len(x), "n_b": len(y),
            "mean_difference": x.mean() - y.mean(),
            "effect_size": 2 * u / (len(x) * len(y)) - 1,
            "p_mwu": p_mwu, "p_ttest": p_ttest,
        })
    table = pd.DataFrame(rows)
    table["significant"] = (table["p_mwu"] <= ALPHA) & (table["p_ttest"] <= ALPHA)
    return table


def add_fdr(table: pd.DataFrame) -> pd.DataFrame:
    """Add Benjamini-Hochberg q-values of the Mann-Whitney test over all rows of ``table``."""
    table = table.copy()
    table["q_mwu"] = stats.false_discovery_control(table["p_mwu"])
    return table


def significant_intervals(table: pd.DataFrame, column: str = "significant") -> list[tuple[float, float]]:
    """Runs of consecutive significant densities, as (first, last) pairs."""
    intervals = []
    for density in table.loc[table[column], "density"]:
        if intervals and round(density - intervals[-1][1], 2) <= 0.01:
            intervals[-1][1] = density
        else:
            intervals.append([density, density])
    return [(float(a), float(b)) for a, b in intervals]


def stars(p: float) -> str:
    return "**" if p <= 0.01 else "*" if p <= 0.05 else "ns"
