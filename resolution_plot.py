"""Draw the grouped resolution comparison from the paired validation reports."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from pathlib import Path

OUT=Path('reports/P5-C')
scores=pd.read_csv(OUT/'scores.csv').set_index('px')
history=pd.read_csv(OUT/'history.csv')
paired=pd.read_csv(OUT/'paired.csv')
palette={96:'#486478',160:'#00796d',224:'#b24c26'}
fig,(a,b)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.1]})
fig.subplots_adjust(left=.07,right=.98,bottom=.22,top=.78,wspace=.49)
fig.text(.014,.92,'ConvNeXt-Tiny   /   Image resolution',fontsize=19,weight='bold',color='#123c42')
fig.text(.015,.855,'Grouped validation    •    10,755 crops    •    48 source groups    •    Seed 42',fontsize=11,color='#3e5661')
for px,g in history.groupby('size'):
    a.plot(g.epoch,g.f1,color=palette[px],label=f'{px} px',lw=2)
    a.scatter(scores.loc[px,'epoch'],scores.loc[px,'macro_f1'],s=60,color=palette[px],edgecolor='white',zorder=3)
a.set(xticks=[1,3,6,9,12],xlabel='Epoch',ylabel='Macro F1')
a.yaxis.set_major_formatter(PercentFormatter(1,0))
a.legend(frameon=False,loc='lower right')
a.grid(axis='y',alpha=.25)
keys=['macro_f1','top3','rare_top3','sellaphora_top3']
b.axvline(0,color='#75878c',lw=1,ls='--')
for i,key in enumerate(keys):
    for j,px in enumerate([160,224]):
        row=paired.query('control==96 and px==@px and metric==@key').iloc[0]
        y=3-i+.13-.26*j
        b.plot([row.low*100,row.high*100],[y,y],color=palette[px],lw=2)
        b.scatter(100*row.delta,y,s=48,color=palette[px],edgecolor='white',zorder=3)
b.set(yticks=[3,2,1,0],yticklabels=['Macro F1','Top three','Rare top three','Sellaphora*'],ylim=(-.6,3.6),
      xlabel='Change from 96 px (percentage points)')
b.grid(axis='x',alpha=.18)
for ax in (a,b):
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6)
fig.text(.015,.06,'Dots on learning curves mark the selected epochs. Intervals use 5,000 paired source resamples.   *Three rare species, top three.',fontsize=9,color='#3e5661')
fig.savefig(OUT/'comparison.png',dpi=155)
