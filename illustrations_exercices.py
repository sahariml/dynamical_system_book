"""Figures R8 : branches de bifurcation et réseaux de Steiner."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = Path(__file__).resolve().parent / 'figures_R8'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
def zero(a,lo,hi,style):
    a.plot([lo,hi],[0,0],style,color='#24558a',lw=2)
zero(ax[0],-1.4,-1,'--');zero(ax[0],-1,-.6,'-')
r=np.linspace(-1,-.6,400)
for sign in [-1,1]:
    ax[0].plot(r,sign*np.sqrt(r+1),'--',color='#b13f38',lw=2)
ax[0].plot(-1,0,'ko',ms=4);ax[0].set_title('Flip sous-critique')
zero(ax[1],.6,1,'-');zero(ax[1],1,1.45,'--')
r=np.linspace(1,1.45,400)
for sign in [-1,1]:
    ax[1].plot(r,sign*np.sqrt(r-1),color='#24558a',lw=2)
ax[1].plot(1,0,'ko',ms=4);ax[1].set_title('Fourche supercritique')
for a in ax:
    a.set(xlabel='$r$',ylabel='$x$');a.grid(alpha=.2)
fig.legend(handles=[Line2D([0],[0],color='#24558a',lw=2,label='Point fixe attractif'),Line2D([0],[0],color='#24558a',lw=2,ls='--',label='Point fixe répulsif'),Line2D([0],[0],color='#b13f38',lw=2,ls='--',label='Cycle 2 répulsif')],loc='outside lower center',ncol=3,fontsize=9)
fig.savefig(out/'branches_cubique.pdf');plt.close(fig)
theta=np.linspace(0,2*np.pi,2401)
t=np.linspace(-20,20,4001)
for k,(inv,fix,lim) in enumerate([
    (lambda w:(1+w)/(1-w),[-1,1],(-3,3,-3,3)),
    (lambda w:w-1,[-1],(-4,3,-3.5,3.5)),
    (lambda w:w/(w-1),[0,1],(-2,3,-2.5,2.5))
],1):
    fig,a=plt.subplots(figsize=(5,4.5),constrained_layout=True)
    def curve(w,color):
        with np.errstate(divide='ignore',invalid='ignore'):
            z=np.asarray(inv(w),complex)
        z[~np.isfinite(z)|(np.abs(z)>30)]=np.nan
        jump=np.abs(np.diff(z))>2
        z[1:][jump]=np.nan
        a.plot(z.real,z.imag,color=color,lw=1)
    for rho in [.25,.5,.8,1,1.25,2,4]:
        curve(rho*np.exp(1j*theta),'#24558a')
    for phi in np.arange(0,np.pi,np.pi/6):
        curve(t*np.exp(1j*phi),'#b13f38')
    a.scatter(fix,[0]*len(fix),c='k',s=24,zorder=5)
    for x in fix:a.annotate(f'{x:g}',(x,0),xytext=(3,5),textcoords='offset points')
    a.set(xlim=lim[:2],ylim=lim[2:],xlabel='Re(z)',ylabel='Im(z)',aspect='equal')
    a.axhline(0,color='.8',lw=.5,zorder=0);a.axvline(0,color='.8',lw=.5,zorder=0)
    a.legend(handles=[Line2D([0],[0],color='#24558a',label=r'$|w|=\rho$'),Line2D([0],[0],color='#b13f38',label=r'$\arg w=\varphi\ (\mathrm{mod}\ \pi)$')],loc='upper center',fontsize=9)
    fig.savefig(out/f'steiner{k}.pdf');plt.close(fig)
