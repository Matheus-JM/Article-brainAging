# Characterizing Functional Brain Networks Through Entropy-Based Measures

Code and results of the article, which compares functional brain networks of the Human
Connectome Project (HCP) Young Adult (n = 1084) and Aging (n = 724) cohorts with geodesic,
degree-distribution, Von Neumann and persistent entropy, in three brain atlases
(Brainnetome, Gordon and Glasser).

## Structure

| Folder | Content |
|---|---|
| `src/brainaging/` | Functions shared by every script: harmonization, network construction, entropies, statistics, plots |
| `scripts/` | Calculation scripts, in the order they are used |
| `scripts/figures/` | One script per figure of the article |
| `analysis/` | Notebooks with the statistical analysis |
| `results/` | Measures of every subject, and `results/tables/` with the statistical tests |
| `figures/` | Final figures (PNG and PDF) |
| `data/` | Atlas region labels and demographics |
| `persistent_entropy/` | Persistent-entropy code and results, not cleaned yet |

## Installation

Python 3.12 or newer:

    pip install -r requirements.txt
    pip install -e .

## Data

- **Connectivity matrices:** https://doi.org/10.5281/zenodo.6770120. Only needed to recalculate
  the measures. Expected layout: `<raw-dir>/HCPYoungAdult/<subject>/rfMRI_REST1/<atlas>/` and
  `<raw-dir>/HCPAging/<subject>/V1/rfMRI_REST1/<atlas>/`.
- **Young Adult demographics** (`data/demographics/young_adult.csv`): sex and age range, from the
  HCP open-access data, subject to the HCP Open Access Data Use Terms.
- **Aging demographics:** restricted, see [`data/restricted/README.md`](data/restricted/README.md).

## Reproducing the results

The results are already in `results/`, so steps 1 and 2 are optional. They write to `output/`
and never overwrite the published tables.

    # 1. Network measures (add --random for the randomized networks, which are much slower)
    python scripts/01_network_measures.py --raw-dir "/path/to/data" --atlas gordon --group aging --limit 2

    # 2. Von Neumann entropy
    python scripts/02_von_neumann.py --raw-dir "/path/to/data" --atlas gordon --group aging --limit 2

    # 3. Statistical tests -> results/tables/     (needs the restricted demographics)
    python scripts/03_statistics.py

    # 4. Figures -> figures/
    python scripts/figures/fig03_geodesic_age.py

| Figure | Script | Needs restricted data |
|---|---|---|
| 3 Geodesic entropy, age | `fig03_geodesic_age.py` | no |
| 4 Degree-distribution entropy, age | `fig04_degree_age.py` | no |
| 5 Von Neumann entropy, age | `fig05_von_neumann_age.py` | no |
| 7 Clustering, age | `fig07_clustering_age.py` | no |
| 8 Geodesic entropy, sex | `fig08_geodesic_sex.py` | yes |
| 9 Degree-distribution entropy, sex | `fig09_degree_sex.py` | yes |
| 10 Von Neumann entropy, sex | `fig10_von_neumann_sex.py` | yes |
| 12 Clustering, sex | `fig12_clustering_sex.py` | yes |
| Supplementary: density limits | `figS1_limits.py` | no |
| Supplementary: diameter and distance, age | `figS2_diameter_age.py`, `figS3_distance_age.py` | no |
| Supplementary: distance and diameter, sex | `figS4_distance_sex.py`, `figS5_diameter_sex.py` | yes |
| Supplementary: normalized Von Neumann entropy, age | `figS6_von_neumann_normalized_age.py` | no |
| Supplementary: normalized Von Neumann entropy, sex | `figS7_von_neumann_normalized_sex.py` | yes |

Figures 6 and 11 (persistent entropy) are not generated here: their code and data are in
`persistent_entropy/`, not cleaned yet.

## Methods in short

- **Harmonization:** the subcortical regions are removed, because they were processed
  differently in the two cohorts. Regions analysed: 207 (Brainnetome), 333 (Gordon), 360 (Glasser).
- **Networks:** the strongest *absolute* correlations are kept to reach each density, from 1.00
  down in steps of 0.01, until the network disconnects. Each subject therefore stops at a
  different density, and low densities have few subjects (`n_a` and `n_b` in
  `results/tables/density_comparisons.csv`).
- **Randomized networks:** degree-preserving rewiring that keeps the network connected. The
  published ones were generated without a fixed seed, so a new run gives slightly different values.
- **Significance:** a density is significant when the Mann-Whitney U and the t-test both give
  p ≤ 0.01 (bars at the bottom of the figures, with the density range written above
  each bar). No correction for multiple comparisons is
  applied. The tables also have effect sizes (rank-biserial correlation).

## Columns of `results/`

`subject`, `density`, `degree_entropy`, `geodesic_entropy` (mean over the nodes),
`geodesic_entropy_sd` (standard deviation over the nodes), `mean_degree`, `clustering`,
`mean_distance`, `diameter`; and, in `results/von_neumann/`, `von_neumann_entropy` and
`von_neumann_entropy_normalized` (S / ln N, between 0 and 1, comparable across atlases;
see `analysis/03_von_neumann_normalization.ipynb`).

The first version of these tables included the distance of each node to itself in the
geodesic entropy, which added the constant ln(N-1)/(N-1) to every value (0.0259 Brainnetome,
0.0175 Gordon, 0.0164 Glasser). It was removed from the code and from the tables; differences
between groups and standard deviations are not affected.
