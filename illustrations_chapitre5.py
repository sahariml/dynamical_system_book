"""Illustrations reproductibles : NumPy et Matplotlib. Exécuter depuis tout dossier."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'figures_R7'; OUT.mkdir(exist_ok=True)
def grid(bounds,n=650):
    a,b,c,d=bounds; return np.linspace(a,b,n)[None,:]+1j*np.linspace(c,d,n)[:,None]
def escape(z,c,r,n=150):
    z=z.copy(); active=np.ones(z.shape,bool); t=np.zeros(z.shape,int)
    for k in range(1,n+1):
        z[active]=z[active]**2+(c[active] if isinstance(c,np.ndarray) else c)
        hit=active & (abs(z)>r); t[hit]=k; active[hit]=False
    return t
def panel(ax,t,bounds,title,cmap='viridis'):
    im=ax.imshow(t,extent=bounds,origin='lower',cmap=cmap,interpolation='nearest'); ax.set(title=title,xlabel='Re',ylabel='Im',aspect='equal'); return im
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),dpi=200,bbox_inches='tight'); plt.close(fig)
b=(-1.6,1.6,-1.6,1.6); z=grid(b); fig,axs=plt.subplots(1,2,figsize=(8,4),layout='constrained')
for ax,c in zip(axs,[-.123+.745j,.4+.6j]):
    im=panel(ax,escape(z,c,max(2,abs(c))),b,f'c = {c.real:g} + {c.imag:g}i'); im.set_norm(matplotlib.colors.PowerNorm(gamma=.35,vmin=0,vmax=150))
fig.colorbar(im,ax=axs,shrink=.75,label='Temps d’échappement')
save(fig,'julia_remplis')
b=(-2.1,.8,-1.35,1.35); c=grid(b); fig,ax=plt.subplots(figsize=(6,5)); im=panel(ax,escape(np.zeros_like(c),c,2),b,'Mandelbrot : temps d’échappement'); im.set_norm(matplotlib.colors.PowerNorm(gamma=.35,vmin=0,vmax=150)); fig.colorbar(im,ax=ax,shrink=.8,label='Itérations'); save(fig,'mandelbrot')
b=(-1.7,1.7,-1.7,1.7); z=grid(b); roots=np.exp(2j*np.pi*np.arange(3)/3); cls=np.zeros(z.shape,int); active=np.ones(z.shape,bool)
for k in range(60):
    good=active & (abs(z)>1e-10) & (abs(z)<1e10); active &= good
    z[good]=(2*z[good]+1/z[good]**2)/3
    for j,r in enumerate(roots):
        hit=active & (abs(z-r)<1e-7); cls[hit]=j+1; active[hit]=False
fig,ax=plt.subplots(figsize=(5,5)); from matplotlib.colors import ListedColormap
im=panel(ax,cls,b,'Bassins numériques de Newton',ListedColormap(['#222222','#0072B2','#E69F00','#009E73'])); im.set_clim(-.5,3.5); ax.scatter(roots.real,roots.imag,c='white',marker='x'); save(fig,'newton_bassins')
# Arbre complet des antécédents de 0 pour N_{z^3-1}: 2w^3-3zw^2+1=0.
z=np.array([0j]); pts=[]
for k in range(1,10):
    z=np.concatenate([np.roots([2,-3*v,0,1]) for v in z]); pts.append(z)
fig,ax=plt.subplots(figsize=(5,5)); p=np.concatenate(pts); ax.scatter(p.real,p.imag,s=.15,rasterized=True); ax.set(xlim=(-3,3),ylim=(-3,3),aspect='equal',xlabel='Re',ylabel='Im',title='Antécédents de 0 : profondeurs 1 à 9'); save(fig,'newton_inverse')
