"""R20d — Graphes logistiques et illustrations complémentaires de x^2+c.
Python 3, NumPy, Matplotlib. Usage : python illustrations_identite_visuelle_R20d.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
OUT=Path(__file__).resolve().parent/'figures_R20d'; OUT.mkdir(exist_ok=True)
INK='#183946'; TEAL='#237D79'; BLUE='#365D87'; WARM='#AA5147'; GRAY='#6F7D80'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'mathtext.fontset':'dejavuserif',
 'axes.labelsize':11,'axes.titlesize':11,'axes.edgecolor':INK,'text.color':INK,
 'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':9,
 'ytick.labelsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.75})
fmt=FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',').replace('-','−'))
def style(ax,xlim,ylim,xlabel='$x$',ylabel='$y$'):
    ax.set(xlim=xlim,ylim=ylim,xlabel=xlabel,ylabel=ylabel)
    ax.xaxis.set_major_formatter(fmt);ax.yaxis.set_major_formatter(fmt)
    ax.grid(color='#D9E1E1',lw=.5,alpha=.7);ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.055);plt.close(fig)
def legend(ax,ncol=3):
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,ncol=ncol,
              fontsize=9,columnspacing=1.2,handlelength=2.2)
def logistic(mu,x):return mu*x*(1-x)

# 4.2 — exact iterates and their intersections with the diagonal.
mu=3.2; x=np.linspace(0,1,2501); p=1-1/mu; d=np.sqrt((mu+1)*(mu-3))
roots=np.array([0,(mu+1-d)/(2*mu),p,(mu+1+d)/(2*mu)])
assert np.allclose(logistic(mu,logistic(mu,roots)),roots)
fig,ax=plt.subplots(figsize=(7.4,3.65))
style(ax,(0,1),(0,1.02)); ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6))
y=x.copy()
for i in range(1,5):
    y=logistic(mu,y)
    if i in [1,2,4]:
        col,ls={1:(BLUE,'-'),2:(TEAL,'-'),4:(WARM,'-.')}[i]
        ax.plot(x,y,color=col,ls=ls,lw=1.65,label=r'$y=f_\mu'+('' if i==1 else '^{'+str(i)+'}')+'(x)$')
ax.plot(x,x,color=GRAY,ls='--',lw=1.15,label='$y=x$')
ax.scatter(roots[[0,2]],roots[[0,2]],s=26,c=INK,zorder=6,clip_on=False)
ax.scatter(roots[[1,3]],roots[[1,3]],s=35,facecolors='white',edgecolors=WARM,lw=1.3,zorder=6)
legend(ax,4);save(fig,'logistique_iteres')

# 4.4–4.6 — parameters reconstructed from original parabola heights.
for mu,u0,n,name in [(0.5,0.5,7,'logistique_escalier'),
                     (1.5,0.9,12,'logistique_convergence'),
                     (2.5,0.9,12,'logistique_escargot')]:
    fig,ax=plt.subplots(figsize=(7.4,3.5))
    style(ax,(0,1),(0,1.025));ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6))
    ax.plot(x,logistic(mu,x),color=TEAL,lw=1.9,label=r'$y=f_\mu(x)$')
    ax.plot(x,x,color=GRAY,ls='--',lw=1.15,label='$y=x$')
    u=u0; coords=[(u,0.)]
    for k in range(n):
        v=logistic(mu,u);coords.extend([(u,v),(v,v)]);u=v
    ax.plot(*np.asarray(coords).T,color=WARM,lw=1.2,label=r'Orbite de $u_0$')
    ax.scatter([u0],[0],color=WARM,s=24,zorder=5,clip_on=False)
    ax.annotate('$u_0$',(u0,0),xytext=(u0-.04,.077),color=WARM,ha='right')
    if mu<1:
        ax.scatter([0],[0],color=INK,s=25,zorder=6,clip_on=False)
        ax.annotate('$0$',(0,0),xytext=(.08,.025),color=INK)
        assert u<u0
    else:
        p=1-1/mu
        ax.scatter([p],[p],color=INK,s=25,zorder=6)
        ax.annotate('$p_2$',(p,p),xytext=(p+.08,p+.13),
                     arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
        assert abs(u-p)<abs(u0-p)
    # Inset: resolve the individual steps near the attracting fixed point.
    # It uses the same exact curve and the very same computed orbit.
    lim=(0,.15) if mu<1 else ((p-.09,p+.09) if mu<2 else (p-.048,p+.048))
    ia=ax.inset_axes([.075,.63,.30,.32])
    ia.set_facecolor('white')
    for spine in ia.spines.values(): spine.set_visible(True);spine.set_color('#AAB5B7')
    xx=np.linspace(*lim,400)
    ia.plot(xx,logistic(mu,xx),color=TEAL,lw=1.2)
    ia.plot(xx,xx,color=GRAY,ls='--',lw=.85)
    ia.plot(*np.asarray(coords).T,color=WARM,lw=.95)
    ia.set(xlim=lim,ylim=lim)
    ia.set_xticks([lim[0],lim[1]]);ia.set_yticks([])
    ia.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.2f}'.replace('.',',')))
    ia.tick_params(axis='x',labelsize=7,pad=1,length=2)
    ia.set_title('Détail près de $0$' if mu<1 else 'Détail près de $p_2$',fontsize=8,pad=2)
    legend(ax);save(fig,name)

# 6.2 — temporal evolution only, rather than another graph of f_c.
fig,ax=plt.subplots(figsize=(7.4,3.35))
style(ax,(0,20),(0,2.1),xlabel='$n$',ylabel='$x_n$')
ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
for c,col,marker in [(0.15,TEAL,'o'),(0.25,BLUE,'s'),(0.35,WARM,'^')]:
    vals=[0.]
    for n in range(20):
        v=vals[-1]**2+c
        if v>2.1:
            # Arrow towards the next point, clipped at chart upper limit.
            k=len(vals)-1
            fraction=(2.08-vals[-1])/(v-vals[-1])
            ax.annotate('',xy=(k+fraction,2.08),xytext=(k,vals[-1]),
                arrowprops=dict(arrowstyle='->',color=col,lw=1.6))
            ax.text(k+1.1,1.88,r'vers $+\infty$',color=col,fontsize=9)
            break
        vals.append(v)
    ax.plot(np.arange(len(vals)),vals,color=col,lw=1.6,marker=marker,ms=3.0,
            label='$c='+str(c).replace('.',r'{,}')+'$')
    if c<=.25:
        p=(1-np.sqrt(1-4*c))/2
        ax.axhline(p,color=col,ls=':',lw=.8)
        ax.text(20-.3,p+.035,'$p_-$' if c<.25 else '$1/2$',ha='right',color=col,fontsize=9)
legend(ax);save(fig,'quadratique_orbites')

# 6.3 — geometry on both sides of x=0, with same parameters.
for i,c in enumerate([.15,.25,.35],1):
    fig,ax=plt.subplots(figsize=(3.25,3.2))
    style(ax,(-1.05,1.05),(-1.05,1.48))
    ax.set_xticks([-1,-.5,0,.5,1]);ax.set_yticks([-1,-.5,0,.5,1])
    ax.axhline(0,color='#AAB5B7',lw=.75);ax.axvline(0,color='#AAB5B7',lw=.75)
    xx=np.linspace(-1.05,1.05,1200)
    ax.plot(xx,xx,color=GRAY,ls='--',lw=1.15,label='$y=x$')
    ax.plot(xx,xx**2+c,color=TEAL,lw=1.8,label=r'$y=f_c(x)$')
    if c<.25:
        pm,pp=(1-np.sqrt(1-4*c))/2,(1+np.sqrt(1-4*c))/2
        ax.scatter(pm,pm,color=INK,s=25,zorder=6)
        ax.scatter(pp,pp,s=32,facecolors='white',edgecolors=INK,zorder=6)
        ax.annotate('$p_-$',(pm,pm),xytext=(.02,-.12),ha='center',
                    arrowprops=dict(arrowstyle='-',color=INK,lw=.6))
        ax.annotate('$p_+$',(pp,pp),xytext=(.60,1.12),ha='center',
                    arrowprops=dict(arrowstyle='-',color=INK,lw=.6))
    elif c==.25:
        ax.scatter(.5,.5,color=INK,s=25,zorder=6)
        ax.annotate('$p$',(.5,.5),xytext=(.13,.18),
                    arrowprops=dict(arrowstyle='-',color=INK,lw=.6))
    save(fig,'quadratique_graphe_'+str(i))
