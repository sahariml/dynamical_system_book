from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent/'figures_R3'; out.mkdir(exist_ok=True)
def save(fig,name):
    fig.tight_layout(); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.7)); x=np.linspace(-1.2,1.2,500)
ax.plot(x,2*x*x/7,label=r'$W^u: y=2x^2/7$'); ax.plot([0,0],[-.8,.8],label=r'$W^s: x=0$'); ax.scatter([0],[0],c='k',s=20); ax.set(xlabel='$x$',ylabel='$y$',ylim=(-.8,.8)); ax.legend(); ax.grid(alpha=.2); save(fig,'varietes_selle')
fig,ax=plt.subplots(figsize=(6,3.7)); x=np.linspace(-1,1,400); ax.plot(x,x*x,label=r'$v=u^2$'); ax.axvline(0,ls='--',label='Point critique'); ax.axhline(.36,ls=':',label='Valeur régulière'); ax.scatter([-.6,.6],[.36,.36]); ax.set(xlabel='$u$',ylabel='$v$'); ax.legend(); ax.grid(alpha=.2); save(fig,'application_non_inversible')
fig,ax=plt.subplots(figsize=(6,3.7)); x=np.linspace(-1,1.7,1000); mu=x*x+x/2; stable=(x>-.25)&(x<1.25); ax.plot(np.where(stable,mu,np.nan),np.where(stable,x,np.nan),label='Attractif hyperbolique'); ax.plot(np.where(~stable,mu,np.nan),np.where(~stable,x,np.nan),'--',label='Instable hors seuils'); ax.scatter([-1/16,35/16],[-.25,1.25],c='k',s=20); ax.annotate('Fold',(-1/16,-.25),xytext=(.2,-.6),arrowprops={'arrowstyle':'->'}); ax.annotate('Multiplicateur -1',(35/16,1.25),xytext=(.9,1.55),arrowprops={'arrowstyle':'->'}); ax.set(xlabel=r'$\mu$',ylabel='$x^*$',xlim=(-.15,3)); ax.legend(fontsize=8); ax.grid(alpha=.2); save(fig,'fold_plan')
fig,ax=plt.subplots(figsize=(5,4)); mu=.08; theta=2*np.pi*(np.sqrt(5)-1)/2; z=.08+0j; orbit=[]
for n in range(800):
    z=np.exp(1j*theta)*(1+mu-abs(z)**2)*z; orbit.append(z)
t=np.linspace(0,2*np.pi,500); ax.plot(np.sqrt(mu)*np.cos(t),np.sqrt(mu)*np.sin(t),label='Cercle invariant exact'); a=np.array(orbit[:80]); ax.scatter(a.real,a.imag,s=8,label='Transitoire'); a=np.array(orbit[-300:]); ax.scatter(a.real,a.imag,s=5,label='Après transitoire'); ax.set(xlabel='$x$',ylabel='$y$',aspect='equal'); ax.legend(fontsize=8); save(fig,'neimark_sacker_cercle')
