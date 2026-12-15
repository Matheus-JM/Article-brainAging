"""Harmonization between the two HCP cohorts.

The subcortical areas were smoothed differently in the HCP Young Adult and HCP
Aging pipelines, so they are removed from every matrix and only the cortical
regions are compared. (This is not a statistical site correction like ComBat.)

Regions kept: Brainnetome 207, Gordon 333, Glasser 360. The Brainnetome label
file also marks three cortical parcels (165, 177 and 178) as "SC", so 207 of its
210 cortical regions are analysed.
"""
import numpy as np

from .config import ATLAS_REGIONS

SUBCORTICAL = "SC"


def cortical_mask(atlas: str) -> np.ndarray:
    """Boolean mask, in matrix order, of the regions not labelled as subcortical."""
    labels = [
        line.split()[0]
        for line in (ATLAS_REGIONS / f"{atlas}.txt").read_text().splitlines()
        if line.strip()
    ]
    return np.array([label != SUBCORTICAL for label in labels])


def harmonize(matrix: np.ndarray, atlas: str) -> np.ndarray:
    """Drop the rows and columns of the subcortical regions."""
    mask = cortical_mask(atlas)
    if matrix.shape != (mask.size, mask.size):
        raise ValueError(f"{atlas} expects a {mask.size}x{mask.size} matrix, got {matrix.shape}")
    return matrix[np.ix_(mask, mask)]
