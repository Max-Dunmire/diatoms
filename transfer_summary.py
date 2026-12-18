"""Close the 10% transfer screen using verified development artifacts only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transfer_check import ROOT, audit
from transfer_report import OUT, read, grouped_run, sha


def summarize():
    scores=pd.read_csv(OUT/'scores.csv')
    tune=scores.query("mode=='tune'").set_index('path')
    probes=scores.query("mode=='probe'").set_index('path')
    assert set(tune.index)==set('ABCDEF')|{'D-half'}
    assert set(probes.index)==set(tune.index)|{'C-half'}
    for probe in probes.run:
        audit(probe)
    exports=pd.read_json(OUT/'exports.jsonl',lines=True)
    verified={}
    for path in 'CDEF':
        key='SSL-'+path
        verified[key]=audit(key)
    rows=[]
    for tag,r in tune.iterrows():
        name=r.run
        folder=grouped_run(name) if tag=='B' else ROOT/'runs'/name
        if tag!='B':
            verified[name]=audit(name)
        else:
            for f,digest in read(folder/'SHA256').items():
                assert sha(folder/f)==digest
        h=read(folder/'history.json')
        assert len(h)==12 and all(x['batches']==17 for x in h)
        assert np.isclose(r.macro_f1,max(x['f1'] for x in h))
        epochs=0 if tag in ('A','B') else 6 if tag=='D-half' else 12
        ssl=read(ROOT/'runs'/('SSL-'+tag[0])/'history.json')[:epochs] if epochs else []
        draws=41352*epochs
        rows.append(dict(path=tag,run=name,ssl_epochs=epochs,ssl_draws=draws,ssl_views=2*draws,
                         ssl_steps=sum(x['steps'] for x in ssl),ssl_skips=sum(x['skipped'] for x in ssl),
                         ssl_seconds=sum(x['seconds'] for x in ssl),
                         ssl_peak_gib=max((x['peak_bytes'] for x in ssl),default=0)/2**30,
                         tune_gpu=read(folder/'environment.json')['gpu'],
                         tune_steps=sum(x['batches'] for x in h),tune_skips=sum(x['skipped'] for x in h),
                         tune_seconds=sum(x['seconds'] for x in h),tune_peak_gib=max(x['peak_bytes'] for x in h)/2**30,
                         best_sha=sha(folder/'best.pt')))
    for key,diag in verified.items():
        last=exports[exports.run==key].iloc[-1]
        assert last.epoch==12 and last.inventory==diag['inventory']
    pd.DataFrame(rows).to_csv(OUT/'compute.csv',index=False)
    return tune,probes


def plot(tune,probes):
    names=['A   Random','B   ImageNet','C   ImageNet + microscopy',
           'D   ImageNet + diatoms','E   ImageNet + both stages','F   Diatoms from random']
    order=list('ABCDEF')
    fig,ax=plt.subplots(figsize=(9,4.4))
    fig.subplots_adjust(left=.315,right=.95,bottom=.18,top=.79)
    yy=np.arange(6)
    a=100*probes.loc[order,'macro_f1'].to_numpy()
    b=100*tune.loc[order,'macro_f1'].to_numpy()
    ax.hlines(yy,a,b,lw=3,color='#cbd5df')
    ax.scatter(a,yy,s=60,color='#b75d22',label='Frozen linear probe',zorder=3)
    ax.scatter(b,yy,s=63,color='#066a68',label='Fine-tuned encoder',zorder=3)
    for i,(x,z) in enumerate(zip(a,b)):
        ax.text(x-.65,i,f'{x:.1f}',ha='right',va='center',color='#924416')
        ax.text(z+.65,i,f'{z:.1f}',va='center',color='#045d59',weight='bold')
    ax.set_yticks(yy,names)
    ax.set_xlim(0,31)
    ax.set_ylim(5.6,-.6)
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.23)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    ax.set_xlabel('Grouped validation macro F1 (%)',labelpad=9)
    fig.text(.045,.91,'ResNet-18 with 4,137 labeled diatom crops',fontsize=16,weight='bold')
    ax.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.02,1.0))
    fig.savefig(OUT/'transfer.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    plot(*summarize())
