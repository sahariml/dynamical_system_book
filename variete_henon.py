"""Branches instables du point-col positif : propagation de segments locaux."""
import numpy as np
from henon import henon, saddle

def manifold(a=1.4, b=0.3, epsilon=1e-5, n=1000, m=9,
             bound=1e3):
    p, lam, v = saddle(a, b)
    v = v/np.linalg.norm(v)
    q = 2 if lam < -1 else 1
    radii = epsilon*np.geomspace(1., abs(lam)**q, n)
    segments = [p-radii[:, None]*v, p+radii[:, None]*v]
    curves = [seg.copy() for seg in segments]
    for _ in range(m):
        new = []
        for seg in segments:
            with np.errstate(over="ignore", invalid="ignore"):
                for _ in range(q):
                    seg = np.array([henon(z, a, b) for z in seg])
            valid = (np.isfinite(seg).all(axis=1)
                     & (np.abs(seg).max(axis=1) <= bound))
            seg[~valid] = np.nan  # pas de raccord au travers des trous
            new.append(seg)
            curves.append(seg.copy())
        segments = new
    return p, lam, q, curves

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    p, lam, q, curves = manifold()
    for seg in curves:
        plt.plot(seg[:, 0], seg[:, 1], color="tab:blue", lw=.6)
    plt.scatter(*p, c="black")
    plt.axis("equal")
    plt.xlim(-1.5, 1.5)
    plt.ylim(-.5, .5)
    plt.show()
