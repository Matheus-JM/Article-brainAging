"""Every statistical comparison of the article, saved to results/tables/.

    density_comparisons.csv      one row per measure, comparison, atlas and density
    significant_intervals.csv    the same results summarized as density ranges
    von_neumann_comparisons.csv  Von Neumann entropy comparisons (raw and normalized)

Comparisons: "age" is Young Adult vs. Aging; "sex_young_adult" and "sex_aging" are
female vs. male. Needs the restricted HCP Aging table (data/restricted/README.md).
"""
import pandas as pd
from scipy.stats import mannwhitneyu

from brainaging import io
from brainaging.config import ATLASES, RESULTS
from brainaging.stats import compare_densities, significant_intervals, stars

MEASURES = ["geodesic_entropy", "geodesic_entropy_sd", "degree_entropy",
            "clustering", "mean_distance", "diameter"]


def by_sex(df):
    return df[df["sex"] == "F"], df[df["sex"] == "M"]


def density_tables():
    tables = []
    for atlas in ATLASES:
        young = io.load_with_demographics("network_measures", atlas, "young_adult")
        aging = io.load_with_demographics("network_measures", atlas, "aging")
        pairs = {"age": (young, aging), "sex_young_adult": by_sex(young), "sex_aging": by_sex(aging)}
        for comparison, (a, b) in pairs.items():
            for measure in MEASURES:
                table = compare_densities(a, b, measure)
                table.insert(0, "atlas", atlas)
                table.insert(0, "comparison", comparison)
                table.insert(0, "measure", measure)
                tables.append(table)
    return pd.concat(tables)


def interval_table(densities):
    rows = []
    for (measure, comparison, atlas), t in densities.groupby(["measure", "comparison", "atlas"], sort=False):
        intervals = "; ".join(f"{a:.2f}-{b:.2f}" for a, b in significant_intervals(t)) or "none"
        rows.append({"measure": measure, "comparison": comparison, "atlas": atlas,
                     "significant_densities": intervals})
    return pd.DataFrame(rows)


def von_neumann_table():
    rows = []
    for atlas in ATLASES:
        young = io.load_with_demographics("von_neumann", atlas, "young_adult")
        aging = io.load_with_demographics("von_neumann", atlas, "aging")
        (young_f, young_m), (aging_f, aging_m) = by_sex(young), by_sex(aging)
        pairs = {"age": (young, aging), "sex_young_adult": (young_f, young_m), "sex_aging": (aging_f, aging_m),
                 "age_female": (young_f, aging_f), "age_male": (young_m, aging_m)}
        for measure in ("von_neumann_entropy", "von_neumann_entropy_normalized"):
            for comparison, (a, b) in pairs.items():
                x, y = a[measure], b[measure]
                u, p = mannwhitneyu(x, y)
                rows.append({"measure": measure, "atlas": atlas, "comparison": comparison, "n_a": len(x), "n_b": len(y),
                             "mean_a": x.mean(), "sd_a": x.std(), "mean_b": y.mean(), "sd_b": y.std(),
                             "effect_size": 2 * u / (len(x) * len(y)) - 1, "p_mwu": p, "stars": stars(p)})
    return pd.DataFrame(rows)


def main():
    folder = RESULTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    densities = density_tables()
    densities.to_csv(folder / "density_comparisons.csv", index=False, float_format="%.6g")
    interval_table(densities).to_csv(folder / "significant_intervals.csv", index=False)
    von_neumann_table().to_csv(folder / "von_neumann_comparisons.csv", index=False, float_format="%.6g")
    print(f"saved 3 tables in {folder}")


if __name__ == "__main__":
    main()
