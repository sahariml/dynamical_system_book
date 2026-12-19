"""Regeneration des deux figures numeriques R9."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from henon import orbit
from lyapunov_henon import lyapunov
from boites_henon import estimate
from variete_henon import manifold

out = Path(__file__).resolve().parents[1]/"figures_R9"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"pdf.fonttype":42})
points = orbit(1.4, .3, n=200000)
val, hist = lyapunov()
eps = 2.**(-np.arange(2, 11, dtype=float))
mask = (eps <= 1/16) & (eps >= 1/256)
counts, slope, intercept = estimate(points, eps, mask)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
ax = axes[0]
k = np.arange(1, len(hist)+1)
ax.plot(k[99:], hist[99:,0], label=r"$\lambda_1$")
ax.plot(k[99:], hist[99:,1], label=r"$\lambda_2$")
ax.axhline(0, color=".65", lw=.7)
ax.set(xlabel="Nombre d'itérations", ylabel="Moyenne cumulée")
ax.set_xticks([0,5000,10000,15000,20000])
ax.legend(); ax.grid(alpha=.2)
ax = axes[1]
x, y = np.log(1/eps), np.log(counts)
ax.plot(x,y,"o-", color=".5", label="Comptage")
ax.plot(x[mask], y[mask], "o", color="#24558a", label="Échelles retenues")
ax.plot(x[mask], slope*x[mask]+intercept, color="#af4434",
        label=f"Pente : {slope:.3f}")
ax.set(xlabel=r"$\log(1/\varepsilon)$", ylabel=r"$\log N(\varepsilon)$")
ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.savefig(out/"lyapunov_boites.pdf");plt.close(fig)
p, lam, q, curves = manifold()
fig, ax = plt.subplots(figsize=(6.6,4), layout="constrained")
for seg in curves:
    ax.plot(seg[:,0],seg[:,1], color="#24558a", lw=.65)
ax.scatter(*p, s=25, color="#b13f38", zorder=3, label="Point-col")
ax.set(xlabel="$x$", ylabel="$y$", xlim=(-1.5,1.5), ylim=(-.5,.5), aspect="equal")
ax.legend();ax.grid(alpha=.2)
fig.savefig(out/"variete_instable.pdf");plt.close(fig)
print("Lyapunov:", val, "somme:", val.sum(), "log|b|:", np.log(.3))
print("Boites:", counts.tolist(), "pente:", slope)
print("Point-col:",p, "lambda_u:",lam, "q:",q)
