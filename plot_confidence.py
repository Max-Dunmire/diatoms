import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot(root):
    m=json.loads((root/'results.json').read_text())
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    fig.suptitle('Grouped validation  /  '+m['run']+'  /  exploratory review',fontsize=17)
    ax=axes[0,0]
    ax.plot([0,1],[0,1],'--',color='0.7')
    for key,color in [('raw','#BA543B'),('scaled','#007568')]:
        a=m[key]
        keep=np.array(a['n'])>0
        ax.plot(np.array(a['confidence'])[keep],np.array(a['accuracy'])[keep],'o-',color=color,
                label=f"{key}  ECE {a['ece']:.3f}",markersize=4)
    ax.set(title='Reliability · 15 equal-width bins',xlabel='Confidence',ylabel='Accuracy')
    palette={'msp':'#007568','energy':'#BA543B','entropy':'#5759AA','distance':'#9E6800'}
    for j,(key,g) in enumerate(sorted(m['groups'].items())):
        title=('Known genus' if key=='known_genus' else 'Unfamiliar genus')+f" · {g['n']} unknowns"
        for measure,color in palette.items():
            d=pd.read_csv(root/f'{key}-{measure}.csv.gz')
            label='1 − max p' if measure=='msp' else measure
            axes[0,j+1].plot(d.fpr,d.tpr,color=color,label=f"{label}  {g[measure]['auroc']:.3f}")
            axes[1,j+1].plot(d.tpr,d.precision,color=color,label=f"{label}  {g[measure]['ap']:.3f}")
            if j==0:
                axes[1,0].plot(d.coverage,d.risk,color=color,label=label)
        axes[0,j+1].plot([0,1],[0,1],'--',color='0.7')
        axes[0,j+1].set(title=title,xlabel='Known rejection rate',ylabel='Unknown detection rate')
        axes[1,j+1].axhline(g['distance']['prevalence'],ls='--',color='0.7')
        axes[1,j+1].set(title='Unknown precision and recall',xlabel='Recall',ylabel='Precision')
    axes[1,0].set(title='Known-class selective risk',xlabel='Coverage',ylabel='Error among accepted predictions')
    for ax in axes.flat:
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.legend(frameon=False,fontsize=8)
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(root/'curves.png',dpi=115)

if __name__=='__main__':
    plot(Path(sys.argv[1]))
