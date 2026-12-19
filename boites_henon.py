"""Comptage sur une seule orbite, grille fixe ; pas de preuve de dimension."""
import numpy as np
from henon import orbit

def occupied(points, epsilon, origin=None):
    points = np.asarray(points, float)
    if epsilon <= 0 or len(points) == 0:
        raise ValueError("Ensemble non vide et epsilon > 0 requis")
    if origin is None:
        origin = points.min(axis=0)
    indices = np.floor((points-origin)/epsilon).astype(np.int64)
    return len(np.unique(indices, axis=0))

def estimate(points, epsilons, fit_mask):
    eps = np.asarray(epsilons, float)
    origin = points.min(axis=0)
    counts = np.array([occupied(points, e, origin) for e in eps])
    x, y = np.log(1/eps), np.log(counts)
    mask = np.asarray(fit_mask, bool)
    if mask.sum() < 3:
        raise ValueError("Au moins trois echelles pour la regression")
    slope, intercept = np.polyfit(x[mask], y[mask], 1)
    return counts, slope, intercept

if __name__ == "__main__":
    points = orbit(1.4, 0.3)
    eps = 2.**(-np.arange(2, 11, dtype=float))
    mask = (eps <= 1/16) & (eps >= 1/256)
    counts, slope, _ = estimate(points, eps, mask)
    print("Echelles :", eps)
    print("Boites :", counts)
    print("Pente indicative :", slope)
