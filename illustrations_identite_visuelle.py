"""Recomposition vectorielle R20b. Les regions sont determinees par le spectre,
et les graphes des fonctions sont traces a partir de leur expression exacte.
Python 3, numpy, matplotlib. Usage: python illustrations_identite_visuelle.py.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent/'figures_R20b'
OUT.mkdir(exist_ok=True)
INK='#183946'; TEAL='#237D79'; BLUE='#365D87'; WARM='#AA5147'
PALE_TEAL='#B9DDD6'; PALE_BLUE='#CAD8E4'; PALE_RED='#EAC6BD'; PALE_SAND='#F0E2CD'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,
 'axes.labelsize':11,'axes.titlesize':11,'axes.edgecolor':INK,
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75})

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.055)
    plt.close(fig)

t=np.linspace(-4,4,1201); d=np.linspace(-4,4,1201)
T,D=np.meshgrid(t,d)
delta=T*T-4*D
real=delta>=0
l1=(T+np.sqrt(np.maximum(delta,0)))/2
l2=(T-np.sqrt(np.maximum(delta,0)))/2
stable=(D<1)&(D>T-1)&(D>-T-1)
away=(abs(D-1)>1e-9)&(abs(D-T+1)>1e-9)&(abs(D+T+1)>1e-9)
m=real & away
assert np.all(stable[m]==((abs(l1[m])<1)&(abs(l2[m])<1)))
assert np.all(stable[~real]==(D[~real]<1))

def setup(ax,zero=True):
    ax.set(xlim=(-4,4),ylim=(-4,4),xlabel=r'$T=\mathrm{tr}(A)$',ylabel=r'$D=\det(A)$',
           xticks=np.arange(-4,5),yticks=np.arange(-4,5,2))
    ax.axvline(0,color='#829095',lw=.55,zorder=2)
    if zero: ax.axhline(0,color='#829095',lw=.6,zorder=2)
    ax.plot(t,t*t/4,color=INK,ls='--',lw=1.15,zorder=3)
    ax.plot(t,t-1,color=BLUE,lw=1.05,zorder=3)
    ax.plot(t,-t-1,color=WARM,lw=1.05,zorder=3)
    ax.plot([-2,2],[1,1],color=TEAL,lw=1.65,zorder=4)
    ax.plot([-2,0,2],[1,-1,1],marker='o',ms=2.5,lw=0,color=INK,zorder=5)

def linelegend(ax):
    handles=[Line2D([],[],color=INK,ls='--',label=r'$\Delta=0$'),
             Line2D([],[],color=BLUE,label=r'$D=T-1$ ($\lambda=1$)'),
             Line2D([],[],color=WARM,label=r'$D=-T-1$ ($\lambda=-1$)'),
             Line2D([],[],color=TEAL,label=r'$D=1$ ($|\lambda|=1$)')]
    ax.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.18),
              frameon=False,fontsize=8.7,columnspacing=1,handlelength=1.6)
def fields(ax,z,colors):
    ax.contourf(T,D,z,levels=np.arange(len(colors)+1)-.5,colors=colors,antialiased=True)
def label(ax,x,y,s,**kw):
    ax.text(x,y,s,ha='center',va='center',fontsize=9,**kw)

# Fig. 2.6: stability and discriminant.
fig,ax=plt.subplots(figsize=(7.4,3.5))
z=np.where(stable,np.where(real,1,2),0)
fields(ax,z,['#F7F7F4',PALE_TEAL,PALE_BLUE]);setup(ax)
label(ax,0,2.7,'Hors du domaine de stabilité')
label(ax,0,.66,'Spectre complexe')
label(ax,0,-.26,'Spectre réel')
linelegend(ax);save(fig,'trace_stabilite')

# Fig. 2.7: the two ordered real eigenvalues belong to one of 4 intervals
# (-inf,-1),(-1,0),(0,1),(1,inf); or form a complex pair.
parts=[(-np.inf,-1),(-1,0),(0,1),(1,np.inf)]
pairs=[(i,j) for i in range(4) for j in range(i+1)]
zone=np.zeros_like(T,dtype=int)
for k,(i,j) in enumerate(pairs,1):
    zone[real & (l1>parts[i][0]) & (l1<parts[i][1]) &
         (l2>parts[j][0]) & (l2<parts[j][1])]=k
zone[~real & (D<1)]=11
zone[~real & (D>1)]=12
# Each code uses a deliberately verified interior position.
positions=[(-3.55,3.0),(-3.2,1.2),(-1.02,.17),(-2.1,-2.4),
           (0,-.5),(1.02,.17),(0,-2.9),(2.2,-2.4),(3.2,1.2),(3.55,3.0),(0,.7),(0,2.7)]
# The narrow same-sign stable sectors need points strictly inside.
positions[2]=(-.9,.17);positions[5]=(.9,.17)
# For readability in narrow regions choose a short callout outside the sector.
fig,ax=plt.subplots(figsize=(7.4,4.6))
colors=['#F7F7F4',PALE_RED,PALE_SAND,PALE_TEAL,'#E4D3B8','#A9D3CA','#D4E6E3',
        '#E5B3A8','#E8D9C1','#F0E2CD','#EAC6BD',PALE_BLUE,'#D7BCCA']
fields(ax,zone,colors);setup(ax)
callouts={3:(-1.65,.45),6:(1.65,.45)}
for k,(x,y) in enumerate(positions,1):
    it=np.argmin(abs(t-x)); id=np.argmin(abs(d-y))
    assert zone[id,it]==k,(k,x,y,int(zone[id,it]))
    if k in callouts:
        ax.annotate(str(k),(x,y),xytext=callouts[k],ha='center',va='center',fontsize=9,
          bbox=dict(boxstyle='round,pad=.17',fc='white',ec=INK,lw=.5),
          arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
    else:
        label(ax,x,y,str(k),bbox=dict(boxstyle='round,pad=.17',fc='white',ec=INK,lw=.5))
legend=[r'$\lambda_1,\lambda_2<-1$',r'$-1<\lambda_1<0,\ \lambda_2<-1$',
 r'$-1<\lambda_1,\lambda_2<0$',r'$0<\lambda_1<1,\ \lambda_2<-1$',
 r'$0<\lambda_1<1,\ -1<\lambda_2<0$',r'$0<\lambda_1,\lambda_2<1$',
 r'$\lambda_1>1,\ \lambda_2<-1$',r'$\lambda_1>1,\ -1<\lambda_2<0$',
 r'$\lambda_1>1,\ 0<\lambda_2<1$',r'$\lambda_1,\lambda_2>1$',
 r'$\Delta<0,\ |\lambda|<1$',r'$\Delta<0,\ |\lambda|>1$']
fig.subplots_adjust(bottom=.40,left=.085,right=.985,top=.98)
for idx,s in enumerate(legend):
    col,row=divmod(idx,4)
    fig.text(.075+col*.31,.225-row*.054,f'{idx+1}. '+s,fontsize=8.1,ha='left')
save(fig,'trace_spectres')

# Fig. 2.8: stability type on open regions.
z=np.where(real,np.where((abs(l1)<1)&(abs(l2)<1),1,
  np.where((abs(l1)>1)&(abs(l2)>1),3,2)),np.where(D<1,4,5))
fig,ax=plt.subplots(figsize=(7.4,3.5))
fields(ax,z,['#F7F7F4',PALE_TEAL,'#E4DED1',PALE_RED,PALE_BLUE,'#D8C4D3'])
setup(ax)
for x,y,s in [(0,-.26,'Nœud stable'),(-2.8,-.4,'Col'),(2.8,-.4,'Col'),
              (0,-2.7,'Nœud instable'),(0,.67,'Puits'),(0,2.7,'Source')]:
    label(ax,x,y,s)
for a in [-1,1]:
    ax.annotate('Nœud instable',(3.6*a,3),xytext=(2.6*a,3.55),ha='center',fontsize=8.2,
                arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
linelegend(ax);save(fig,'trace_dynamique')

# Fig. 3.3 and 3.5: exact functions and fixed points.
def comparison(name,pars,func,limits,ticks,roots,par,funlabel):
    fig,axs=plt.subplots(1,3,figsize=(7.4,2.75),sharex=True,sharey=True)
    x=np.linspace(*limits,800)
    for i,(ax,v) in enumerate(zip(axs,pars)):
        ax.axhline(0,color='#AAB5B7',lw=.55);ax.axvline(0,color='#AAB5B7',lw=.55)
        ax.plot(x,x,ls='--',lw=1.1,color='#6F7D80')
        ax.plot(x,func(v,x),color=TEAL,lw=1.5)
        r=np.array(roots(v));ax.scatter(r,r,color=INK,s=14,zorder=5)
        ax.set(xlim=limits,ylim=limits,xticks=ticks,yticks=ticks,xlabel='$x$',
               title=f'({chr(97+i)})  $'+par+'='+str(v).replace('.',r'{,}')+'$')
        ax.set_aspect('equal',adjustable='box')
    axs[0].set_ylabel('$y$')
    fig.legend(handles=[Line2D([],[],color=TEAL,label=funlabel),
                        Line2D([],[],color='#6F7D80',ls='--',label='$y=x$'),
                        Line2D([],[],color=INK,marker='o',lw=0,label='Point fixe')],ncol=3,
               loc='lower center',bbox_to_anchor=(.5,-.06),frameon=False,fontsize=9)
    fig.subplots_adjust(wspace=.13,bottom=.20)
    save(fig,name)
def arctan_roots(k):
    if k<=1:return [0]
    lo,hi=1e-5,2.
    for _ in range(70):
        m=(lo+hi)/2
        if k*np.arctan(m)>m:lo=m
        else:hi=m
    m=(lo+hi)/2;return [-m,0,m]
comparison('arctan_comparaison',[.8,1,1.2],lambda k,x:k*np.arctan(x),(-1.1,1.1),[-1,0,1],
           arctan_roots,'k',r'$y=k\arctan x$')
comparison('logistique_comparaison',[.78,1,1.3],lambda r,x:r*x*(1-x),(-.4,1.05),[0,.5,1],
           lambda r:[0] if r==1 else [0,1-1/r],'r',r'$y=rx(1-x)$')
