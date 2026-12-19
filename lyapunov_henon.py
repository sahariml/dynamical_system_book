"""Spectre de Lyapunov : methode QR, logarithmes naturels, par iteration."""
import numpy as np
from henon import henon, jacobian, step

def lyapunov(a=1.4, b=0.3, x0=(0., 0.), transient=5000, n=20000):
    if b == 0:
        raise ValueError("Le spectre fini suppose b != 0")
    if n < 1 or transient < 0:
        raise ValueError("Durees non valides")
    z = np.asarray(x0, dtype=float)
    Q = np.eye(2)
    sums = np.zeros(2)
    history = np.empty((n, 2))
    for k in range(transient+n):
        Q, R = np.linalg.qr(jacobian(z, a, b) @ Q)
        d = np.abs(np.diag(R))
        if np.any(d <= 0) or not np.all(np.isfinite(d)):
            raise ValueError("Facteur QR singulier ou non fini")
        z = step(z, a, b)
        if k >= transient:
            sums += np.log(d)
            history[k-transient] = sums/(k-transient+1)
    return history[-1], history

if __name__ == "__main__":
    values, _ = lyapunov()
    print("Exposants :", values)
    print("Somme - log|b| :", values.sum()-np.log(0.3))
