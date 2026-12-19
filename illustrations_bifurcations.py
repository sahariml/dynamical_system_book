from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent/'figures_R4'; out.mkdir(exist_ok=True)
a=np.linspace(0,3,500); b=2*(a/3)**1.5
fig,ax=plt.subplots(figsize=(6,4)); ax.fill_between(a,-b,b,alpha=.15); ax.plot(a,b,label='Plis'); ax.plot(a,-b,color=ax.lines[0].get_color()); ax.scatter([0],[0],s=25,zorder=3); ax.annotate('Cusp',(0,0),xytext=(-.8,.65),arrowprops={'arrowstyle':'->'}); ax.text(2.1,0,'3 racines',ha='center'); ax.text(-.55,-.9,'1 racine',ha='center'); ax.text(1.1,1.55,'1 racine',ha='center'); ax.set(xlabel='$a$',ylabel='$b$',xlim=(-1,3),ylim=(-2.2,2.2)); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'cusp.pdf'); plt.close(fig)
