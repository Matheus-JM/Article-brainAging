"""Von Neumann entropy of a correlation matrix (Felippe et al., arXiv:2106.05379)."""
import numpy as np


def von_neumann_entropy(correlation: np.ndarray) -> float:
    """S = -sum(eta * ln(eta)), eta being the eigenvalues of rho = C / N."""
    eigenvalues = np.linalg.eigvalsh(correlation / len(correlation))
    eigenvalues = eigenvalues[eigenvalues > 0]
    return float(-np.sum(eigenvalues * np.log(eigenvalues)))
