#!/usr/bin/env python3
"""Illustrations du chapitre 1. Python 3, NumPy et Matplotlib.
Exécution : python illustrations_chapitre1.py [--show]
Les figures PDF et PNG sont enregistrées à côté du script.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

DEST = Path(__file__).resolve().parent / 'figures_R2'
DEST.mkdir(exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(DEST / f'{name}.{ext}', dpi=220, bbox_inches='tight')

def cobweb(f, x0, n, bounds, ax, title):
    x = np.linspace(*bounds, 600)
    ax.plot(x, f(x), label='$f(x)$')
    ax.plot(x, x, '--', label='$y=x$')
    u = float(x0)
    for i in range(n):
        v = float(f(u))
        if not np.isfinite(v) or not bounds[0] <= v <= bounds[1]:
            break
        ax.plot([u,u,v], [u,v,v], color='0.35', lw=.85, alpha=.7)
        u = v
    ax.set(xlim=bounds, ylim=bounds, xlabel='$x_n$', ylabel='$x_{n+1}$', title=title)
    ax.set_aspect('equal'); ax.legend(loc='best')

def nonhyperbolic():
    for name, f, x0, title in [
        ('stable_plus1', lambda x:x-x**3, .32, r'$f(x)=x-x^3$, $x_0=0.32$'),
        ('semistable_plus1', lambda x:x+x**2, -.32, r'$f(x)=x+x^2$, $x_0=-0.32$'),
        ('stable_moins1', lambda x:-x+x**2, .32, r'$f(x)=-x+x^2$, $x_0=0.32$')]:
        fig, ax = plt.subplots(figsize=(5.2,5.2))
        cobweb(f, x0, 30, (-.48,.48), ax, title)
        save(fig,name)

def branch(ax, par, x, stable, label=None):
    # NaN prevents connecting disjoint stability intervals.
    ax.plot(par, np.where(stable,x,np.nan), '-', color='tab:blue', label=label or 'Hyperbolique attractif')
    ax.plot(par, np.where(~stable,x,np.nan), '--', color='tab:orange', label='Répulsif')

def bifurcations():
    # Pli : paramétrisation exacte d=log(x)-x.
    x=np.linspace(.08,3.6,1600); d=np.log(x)-x
    fig,ax=plt.subplots(figsize=(6.4,4.2)); branch(ax,d,x,x<1)
    ax.plot(-1,1,'ko',ms=4); ax.set(xlabel='$d$',ylabel='$x^*$',title='Pli : application exponentielle',xlim=(-3,-.9)); ax.legend(); save(fig,'pli_exponentielle')
    # Fourche : paramétrisation exacte k=x/arctan(x).
    x=np.linspace(.0001,1.8,800); k=x/np.arctan(x)
    fig,ax=plt.subplots(figsize=(6.4,4.2)); t=np.linspace(.6,1.6,1001)
    branch(ax,t,np.zeros_like(t),t<1)
    for sign in (-1,1):ax.plot(k,sign*x,color='tab:blue')
    ax.plot(1,0,'ko',ms=4);ax.set(xlabel='$k$',ylabel='$x^*$',title='Fourche supercritique : arctangente',xlim=(.6,1.6));ax.legend();save(fig,'fourche_arctangente')
    # Logistique : branches exactes, sans confondre stabilité critique et hyperbolique.
    r=np.linspace(2,4,3001); p=(r-1)/r
    fig,ax=plt.subplots(figsize=(7,4.5));branch(ax,r,p,r<3)
    r2=np.linspace(3+1e-8,4,2000); q=np.sqrt((r2-3)*(r2+1)); stable=r2<1+np.sqrt(6)
    for sign in (-1,1):
        v=(r2+1+sign*q)/(2*r2)
        ax.plot(r2,np.where(stable,v,np.nan),color='tab:blue')
        ax.plot(r2,np.where(~stable,v,np.nan),'--',color='tab:orange')
    ax.axvline(3,color='.45',ls=':');ax.axvline(1+np.sqrt(6),color='.45',ls=':')
    ax.set(xlabel='$r$',ylabel='Points fixes et périodiques',title='Logistique : branches analytiques');ax.legend();save(fig,'logistique_branches')
    # Itérations vectorisées; x0 est fixé pour toute la grille.
    r=np.linspace(2.5,4,2500); x=np.full_like(r,.371)
    for _ in range(1500):x=r*x*(1-x)
    fig,ax=plt.subplots(figsize=(8,5))
    for _ in range(250):
        x=r*x*(1-x);ax.plot(r,x,',',color='k',alpha=.25)
    ax.set(xlabel='$r$',ylabel='$x_n$',title='Logistique : diagramme numérique de bifurcation',ylim=(0,1));save(fig,'logistique_bifurcation')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--show',action='store_true');args=p.parse_args()
    nonhyperbolic();bifurcations()
    if args.show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
