"""Application de Henon et orbites ; convention (x,y)->(1-a*x*x+y,b*x)."""
import numpy as np

def henon(z, a, b):
    x, y = z
    return np.array([1-a*x*x+y, b*x])

def jacobian(z, a, b):
    return np.array([[-2*a*z[0], 1.], [b, 0.]])

def step(z, a, b, bound=1e6):
    with np.errstate(over="ignore", invalid="ignore"):
        z = henon(z, a, b)
    if not np.all(np.isfinite(z)) or np.max(np.abs(z)) > bound:
        raise ValueError("Seuil d'echappement numerique depasse")
    return z

def orbit(a, b, x0=(0., 0.), transient=5000, n=100000):
    z = np.asarray(x0, dtype=float)
    for _ in range(transient):
        z = step(z, a, b)
    points = np.empty((n, 2))
    for k in range(n):
        points[k] = z
        z = step(z, a, b)
    return points

def saddle(a, b):
    if b == 0:
        raise ValueError("Application non inversible")
    for root in np.roots([a, 1-b, -1]):
        if abs(root.imag) > 1e-12:
            continue
        p = np.array([root.real, b*root.real])
        vals, vecs = np.linalg.eig(jacobian(p, a, b))
        stable = np.flatnonzero(np.abs(vals) < 1)
        unstable = np.flatnonzero(np.abs(vals) > 1)
        if len(stable) == len(unstable) == 1:
            i = unstable[0]
            if abs(vals[i].imag) < 1e-12 and p[0] > 0:
                return p, vals[i].real, vecs[:, i].real
    raise ValueError("Aucun point-col positif identifie")
