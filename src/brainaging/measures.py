"""Network construction, entropy measures and classical network measures.

Networks are binary adjacency matrices (numpy arrays of 0/1 without self loops).
"""
import numpy as np
from scipy.sparse.csgraph import shortest_path

from .config import DENSITY_STEP


def threshold_to_density(weights: np.ndarray, density: float) -> np.ndarray:
    """Keep the strongest connections so the network has (about) the given density.

    ``weights`` must be symmetric and non-negative, with a zero diagonal.
    """
    n = len(weights)
    ranked = np.sort(weights, axis=None)[::-1]
    cutoff = ranked[int(np.ceil(density * (n * (n - 1))))]
    return (weights > cutoff).astype(int)


def distance_matrix(adjacency: np.ndarray) -> np.ndarray:
    """Shortest-path length between all nodes (inf when there is no path)."""
    return shortest_path(adjacency, directed=False, unweighted=True)


def shannon(probabilities: np.ndarray) -> float:
    p = probabilities[probabilities > 0]
    return float(-np.sum(p * np.log(p)))


def degree_entropy(adjacency: np.ndarray) -> float:
    """Shannon entropy of the degree distribution."""
    return shannon(np.bincount(adjacency.sum(axis=0)) / len(adjacency))


def geodesic_entropy(distances: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation, over the nodes, of the geodesic entropy.

    For each node i, p_i(r) is the fraction of the *other* N-1 nodes at distance
    r. The distance of the node to itself (r = 0) is not part of the distribution.
    """
    n = len(distances)
    d = distances.astype(int)
    entropy = [shannon(np.bincount(row)[1:] / (n - 1)) for row in d]
    return float(np.mean(entropy)), float(np.std(entropy))


def clustering(adjacency: np.ndarray) -> float:
    """Average clustering coefficient (nodes with fewer than 2 neighbours count as 0)."""
    a = adjacency.astype(float)
    k = a.sum(axis=0)
    triangles = np.einsum("ij,ji->i", a @ a, a)  # twice the triangles of each node
    possible = k * (k - 1)
    return float(np.mean(np.divide(triangles, possible, out=np.zeros_like(k), where=possible > 0)))


def network_measures(adjacency: np.ndarray, distances: np.ndarray | None = None) -> dict:
    """All density-dependent measures of one connected network."""
    if distances is None:
        distances = distance_matrix(adjacency)
    n = len(adjacency)
    geo_mean, geo_sd = geodesic_entropy(distances)
    return {
        "degree_entropy": degree_entropy(adjacency),
        "geodesic_entropy": geo_mean,
        "geodesic_entropy_sd": geo_sd,
        "mean_degree": float(adjacency.sum() / n),
        "clustering": clustering(adjacency),
        "mean_distance": float(distances.sum() / (n * (n - 1))),
        "diameter": int(distances.max()),
    }


def density_sweep(matrix: np.ndarray, randomize=None, step: float = DENSITY_STEP) -> list[dict]:
    """Measures from density 1 down to the last density where the network is connected.

    Absolute correlation values are used, so strong negative correlations are
    also connections. ``randomize`` is an optional function applied to each
    thresholded network (see ``null_models.py``).
    """
    weights = np.abs(matrix)
    np.fill_diagonal(weights, 0)

    rows = []
    density = 1.0
    while density > 0:
        adjacency = threshold_to_density(weights, density)
        distances = distance_matrix(adjacency)
        if np.isinf(distances).any():
            break
        if randomize is not None and rows:  # the complete graph cannot be rewired
            adjacency = randomize(adjacency)
            distances = None
        rows.append({"density": round(density, 2), **network_measures(adjacency, distances)})
        # Accumulated subtraction (not a fixed grid) on purpose: it is what generated the
        # published results, and the rounding can move the cutoff by one connection.
        density -= step
    return rows
