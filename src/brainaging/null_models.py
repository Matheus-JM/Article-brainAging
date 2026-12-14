"""Randomized networks used as the null model."""
import bct
import numpy as np


def degree_preserving(adjacency: np.ndarray, seed=None) -> np.ndarray:
    """Rewire a network keeping the degree of every node and the network connected."""
    randomized, _ = bct.randmio_und_connected(adjacency.astype(float), 1, seed=seed)
    return randomized.astype(int)
