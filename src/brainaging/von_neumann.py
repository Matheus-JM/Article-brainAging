"""Von Neumann entropy of a correlation matrix (Felippe et al., arXiv:2106.05379)."""
import numpy as np


def von_neumann_entropy(correlation: np.ndarray, norm: bool = False) -> float:
    """S = -sum(eta * ln(eta)), eta being the eigenvalues of rho = C / N.

    With ``norm=True`` it returns S / ln(N), between 0 and 1: ln(N) is the largest
    possible value, reached when all N regions are uncorrelated. This makes atlases
    with different numbers of regions comparable.
    """
    n = len(correlation)
    eigenvalues = np.linalg.eigvalsh(correlation / n)
    eigenvalues = eigenvalues[eigenvalues > 0]
    entropy = float(-np.sum(eigenvalues * np.log(eigenvalues)))
    return entropy / np.log(n) if norm else entropy
