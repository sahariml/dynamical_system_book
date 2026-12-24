"""R20c — Quatre figures vectorielles, charte R20b.
Usage : python illustrations_identite_visuelle_complement.py
Dépendances : NumPy et Matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent / 'figures_R20c'
OUT.mkdir(exist_ok=True)
INK='#183946'; TEAL='#237D79'; BLUE='#365D87'; WARM='#AA5147'; GRAY='#6F7D80'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,
 'mathtext.fontset':'dejavuserif','axes.labelsize':11,'axes.titlesize':11,
 'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,
 'ytick.color':INK,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75})
fmt=FuncFormatter(lambda x,pos: f'{x:g}'.replace('.',',').replace('-','−'))
def style(ax,xlim,ylim):
    ax.set(xlim=xlim,ylim=ylim,xlabel='$x$',ylabel='$y$')
    ax.xaxis.set_major_formatter(fmt);ax.yaxis.set_major_formatter(fmt)
    ax.grid(color='#D9E1E1',lw=.5,alpha=.7);ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def legend(ax,ncol=3):
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,
              ncol=ncol,fontsize=9,columnspacing=1.2,handlelength=2.1)

mu=3.8
f=lambda x: mu*x*(1-x)
x=np.linspace(0,1,1201)
p=1-1/mu
# Fig. 4.3
fig,ax=plt.subplots(figsize=(5.9,3.6))
style(ax,(0,1),(0,1.035))
ax.set_xticks(np.linspace(0,1,6)); ax.set_yticks(np.linspace(0,1,6))
ax.plot(x,f(x),color=TEAL,lw=1.9,label=r'$y=f_\mu(x)$')
ax.plot(x,x,color=GRAY,ls='--',lw=1.15,label='$y=x$')
ax.scatter([0,p],[0,p],s=27,c=INK,zorder=5,label='Points fixes',clip_on=False)
ax.scatter([.5],[mu/4],s=26,c=TEAL,zorder=5)
ax.plot([.5,.5],[0,mu/4],color=TEAL,ls=':',lw=.8)
ax.annotate(r'$(1/2,\mu/4)$',(.5,mu/4),xytext=(.66,.99),
            arrowprops=dict(arrowstyle='-',color=INK,lw=.65),ha='center')
ax.annotate('$p_2$',(p,p),xytext=(.84,.63),
            arrowprops=dict(arrowstyle='-',color=INK,lw=.65))
legend(ax);save(fig,'graphe_logistique')

# Fig. 4.7: original curve corresponds to mu = 3.8.
disc=np.sqrt((mu+1)*(mu-3))
r=np.array([0,(mu+1-disc)/(2*mu),p,(mu+1+disc)/(2*mu)])
assert np.allclose(f(f(r)),r)
assert np.allclose(f(r[[1,3]]),r[[3,1]])
fig,ax=plt.subplots(figsize=(7.4,3.65))
style(ax,(0,1),(0,1.035))
ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6))
ax.plot(x,f(x),color=BLUE,lw=1.6,label=r'$y=f_\mu(x)$')
ax.plot(x,f(f(x)),color=TEAL,lw=1.9,label=r'$y=f_\mu^2(x)$')
ax.plot(x,x,color=GRAY,ls='--',lw=1.15,label='$y=x$')
ax.scatter(r[[0,2]],r[[0,2]],s=28,c=INK,zorder=6,clip_on=False)
ax.scatter(r[[1,3]],r[[1,3]],s=38,facecolors='white',edgecolors=WARM,
           lw=1.5,zorder=6)
for i,lab,pos in [(1,'$x_1$',(.28,.51)),(2,'$p_2$',(.65,.64)),(3,'$x_2$',(.91,.72))]:
    ax.annotate(lab,(r[i],r[i]),xytext=pos,ha='center',
                arrowprops=dict(arrowstyle='-',color=INK,lw=.65))
ax.annotate('$p_1$',(0,0),xytext=(.07,.02),color=INK)
legend(ax);save(fig,'points_fixes_logistique_iter2')

# Fig. 5.6: exact Newton map (do not join across pole).
N=lambda x:(2*x**3+1)/(3*x*x)
assert np.isclose(N(1),1)
fig,ax=plt.subplots(figsize=(7.4,3.8))
style(ax,(-10,10),(-10,10))
ax.set_xticks([-10,-5,0,5,10]);ax.set_yticks([-10,-5,0,5,10])
ax.axhline(0,color='#AAB5B7',lw=.75)
ax.axvline(0,color=WARM,ls=':',lw=1.1,label='Pôle $x=0$')
ax.plot([-10,10],[-10,10],color=GRAY,ls='--',lw=1.15,label='$y=x$')
for i,xx in enumerate([np.linspace(-10,-.025,3000),np.linspace(.025,10,3000)]):
    ax.plot(xx,N(xx),color=TEAL,lw=1.9,label=r'$y=N_p(x)$' if i==0 else None)
ax.scatter([1],[1],s=32,c=INK,zorder=6)
ax.annotate('$(1,1)$',(1,1),xytext=(3.0,-1.4),
            arrowprops=dict(arrowstyle='-',color=INK,lw=.7),ha='center')
legend(ax);save(fig,'newton_reel')

# Fig. 6.2: the three regimes bracketing the fold c=1/4.
fig,axs=plt.subplots(1,3,figsize=(7.4,3.2),sharex=True,sharey=True)
xx=np.linspace(-.025,1.08,1000)
for i,(ax,c) in enumerate(zip(axs,[.15,.25,.35])):
    style(ax,(-.025,1.08),(-.025,1.08));ax.set_aspect('equal',adjustable='box')
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1])
    ax.set_title(['(a) $c=0{,}15$','(b) $c=0{,}25$','(c) $c=0{,}35$'][i])
    ax.plot(xx,xx,color=GRAY,ls='--',lw=1.1)
    ax.plot(xx,xx**2+c,color=TEAL,lw=1.7)
    if i>0: ax.set_ylabel('')
    if c<=.25:
        roots=np.unique([(1-np.sqrt(1-4*c))/2,(1+np.sqrt(1-4*c))/2])
        assert np.allclose(roots**2+c,roots)
        ax.scatter(roots[:1],roots[:1],color=INK,s=25,zorder=5)
        if len(roots)>1:ax.scatter(roots[1:],roots[1:],s=28,facecolors='white',edgecolors=INK,zorder=5)
    u=0.; coords=[(u,0.)]
    for k in range(12):
        v=u*u+c; coords.extend([(u,v),(v,v)])
        u=v
        if u>1.08:break
    ax.plot(*np.array(coords).T,color=WARM,lw=1.05)
    ax.text(.04,.93,['Attraction','Semi-stabilité','Échappement'][i],fontsize=8.5,
            transform=ax.transAxes,va='top')
fig.legend(handles=[Line2D([],[],color=TEAL,label=r'$y=f_c(x)$'),
   Line2D([],[],color=GRAY,ls='--',label='$y=x$'),
   Line2D([],[],color=WARM,label=r'Orbite de $x_0=0$')],ncol=3,
   loc='lower center',bbox_to_anchor=(.5,-.015),frameon=False,fontsize=9)
fig.subplots_adjust(wspace=.14,bottom=.25)
save(fig,'dynamique_quadratique_fc')
