from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent/'figures_R5'; out.mkdir(exist_ok=True)
def save(name):
 plt.tight_layout(); plt.savefig(out/(name+'.pdf')); plt.close()
x=np.linspace(0,1,2001); y=x.copy(); plt.figure(figsize=(6,3.6)); plt.plot(x,x,'k--',label='$y=x$')
for n in range(1,5):
 y=3.2*y*(1-y)
 if n in (1,2,4): plt.plot(x,y,label=f'$f^{{{n}}}(x)$')
plt.xlabel('$x$'); plt.ylabel('Itérées'); plt.legend(); save('logistique_iteres')
r=np.linspace(2.5,4,4001); x=np.full_like(r,.314159); l=np.zeros_like(r)
with np.errstate(divide='ignore'):
 for n in range(4000):
  if n>=2000: l+=np.log(np.abs(r*(1-2*x)))
  x=r*x*(1-x)
plt.figure(figsize=(6,3)); plt.plot(r,l/2000,lw=.5); plt.axhline(0,color='k',lw=.6); plt.ylim(-2, .8); plt.xlabel('$\\mu$'); plt.ylabel('$\\Lambda$'); save('lyapunov_logistique')
a=np.linspace(.1,1.5,1200); b=.2; x=np.full_like(a,.1); y=np.full_like(a,.1); q=np.ones_like(a); t=np.zeros_like(a); l=np.zeros_like(a); active=np.ones_like(a,dtype=bool)
for n in range(6000):
 with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
  u=-2*a*x*q+t; v=b*q; norm=np.hypot(u,v); q=u/norm; t=v/norm
  if n>=2000: l+=np.log(norm)
  x,y=1-a*x*x+y,b*x; active &= np.isfinite(x)&(np.abs(x)<1e6); x=np.where(active,x,0); y=np.where(active,y,0)
l=np.where(active,l/4000,np.nan)
plt.figure(figsize=(6,3)); plt.plot(a,l,lw=.6,label='$\\lambda_1$'); plt.plot(a,np.log(b)-l,lw=.6,label='$\\lambda_2$'); plt.axhline(0,color='k',lw=.6); plt.xlabel('$a$ ($b=0.2$)'); plt.ylabel('Exposants (nats/itération)'); plt.legend(); save('lyapunov_henon')
