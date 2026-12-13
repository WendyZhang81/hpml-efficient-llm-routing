"""Render three report figures from verified offline aggregate CSVs.

Usage: python plot_routing.py --data VERIFIED_DATA_DIRECTORY --output NEW_DIRECTORY
Only reads saved aggregates. Requires matplotlib, numpy; no project/model imports.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
        'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42})
    blue,gray,green,orange='#24648B','#AEB8C2','#17734F','#C65D30'
    def save(fig,name):
        fig.savefig(a.output/(name+'.png'),dpi=300)
        fig.savefig(a.output/(name+'.pdf'))
        plt.close(fig)
    rows=load(a.data/'routing_breakdown.csv')
    fig,ax=plt.subplots(figsize=(7.4,4.5),layout='constrained')
    y=np.arange(len(rows))
    small=np.array([int(r['learned_small']) for r in rows]);large=np.array([int(r['learned_large']) for r in rows])
    ax.barh(y,small,color=blue,label='Learned selects small')
    ax.barh(y,large,left=small,color=gray,label='Learned selects large')
    for i,(s,l) in enumerate(zip(small,large)):
        if s>10:
            ax.text(s/2,i,str(s),ha='center',va='center',fontsize=9,color='white')
        else:
            ax.annotate(str(s),(s/2,i),xytext=(12,-14),textcoords='offset points',fontsize=9,
                arrowprops={'arrowstyle':'-','color':'#555555','lw':.7})
        ax.text(s+l/2,i,str(l),ha='center',va='center',fontsize=10)
        ax.text(s+l+3,i,f'n={s+l}',va='center',fontsize=9)
    ax.set_yticks(y,[r['category'] for r in rows]);ax.invert_yaxis()
    ax.set(xlabel='Number of unique test questions',title='Learned Routing by Fixed-Model Correctness',xlim=(0,280))
    ax.legend(loc='lower right');ax.set_axisbelow(True);ax.grid(axis='x',alpha=.15)
    save(fig,'figure_5_routing_decision_breakdown')

    allrows={r['policy']:r for r in load(a.data/'final_test_metrics.csv')}
    names=['learned','random_seed_42','random_seed_43','random_seed_44']
    labels=['Learned (0.70)','Random seed 42','Random seed 43','Random seed 44']
    passrows=load(a.data/'per_pass_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(10.8,4.0),sharey=True,layout='constrained')
    y=np.arange(4)
    for i,name in enumerate(names):
        row=allrows[name];color=green if name=='learned' else blue
        acc=float(row['accuracy_mean'])*100;lat=float(row['latency_mean_ms_mean']);sd=float(row['latency_mean_ms_std']);fraction=float(row['small_fraction'])*100
        axes[0].scatter(acc,i,s=75,color=color,zorder=3);axes[0].annotate(f'{acc:.1f}%',(acc,i),xytext=(5,8),textcoords='offset points',fontsize=9)
        axes[1].errorbar(lat,i,xerr=sd,fmt='o',color=color,capsize=3,markersize=6)
        passes=[float(r['latency_mean_ms']) for r in passrows if r['split']=='test' and r['policy']==name]
        axes[1].scatter(passes,[i+.10]*3,s=15,color=color,alpha=.55)
        axes[2].barh(i,fraction,color=color,height=.45)
        axes[2].text(fraction+.25,i,f'{fraction:.1f}%',va='center',fontsize=9)
    axes[0].axvline(float(allrows['always_large']['accuracy_mean'])*100,color=gray,ls='--',label='Always-Large')
    axes[1].axvline(float(allrows['always_large']['latency_mean_ms_mean']),color=gray,ls='--')
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    axes[0].set(title='(a) Accuracy',xlabel='Test accuracy (%)',xlim=(65.6,67.3))
    axes[1].set(title='(b) Mean E2E latency',xlabel='Latency (ms); whiskers: pass SD',xlim=(99,119))
    axes[2].set(title='(c) Routing allocation',xlabel='Small-model fraction (%)',xlim=(0,13))
    axes[0].legend(loc='lower left',fontsize=8)
    for ax in axes:
        ax.set_ylim(3.7,-.6);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Learned Routing and Validation-Matched Random Controls',fontsize=14)
    save(fig,'figure_6_learned_vs_random')

    subjects=load(a.data/'subject_metrics.csv')
    selected=sorted([r for r in subjects if int(r['learned_small_count'])>0],key=lambda r:(-int(r['learned_small_count']),r['subject']))
    assert len(subjects)==57 and sum(int(r['learned_small_count']) for r in subjects)==41
    fig,axes=plt.subplots(1,2,figsize=(10.8,8.1),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
    y=np.arange(len(selected))
    frac=[float(r['learned_small_fraction']) for r in selected]
    delta=[(float(r['learned_accuracy'])-float(r['large_accuracy']))*100 for r in selected]
    axes[0].barh(y,frac,color=blue,height=.65)
    for i,r in enumerate(selected):axes[0].text(frac[i]+.015,i,f"{r['learned_small_count']}/{r['n']}",va='center',fontsize=8)
    axes[0].set_yticks(y,[r['subject'].replace('_',' ').title().replace(' Us ', ' US ') for r in selected],fontsize=9)
    axes[0].invert_yaxis();axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(xlabel='Small-model routing fraction',title='(a) Allocation; labels: small / total',xlim=(0,1.05))
    axes[1].scatter(delta,y,c=[green if d>0 else orange if d<0 else gray for d in delta],s=50)
    axes[1].axvline(0,color=gray,lw=1)
    for i,d in enumerate(delta):axes[1].annotate(f'{d:+.1f}',(d,i),xytext=(5,5),textcoords='offset points',fontsize=8)
    axes[1].set(xlabel='Learned minus Always-Large (pp)',title='(b) Descriptive accuracy difference',xlim=(-31,35))
    for ax in axes:
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.set_ylim(len(selected)-.3,-.7)
    fig.suptitle('Subjects with Small-Model Routing (19 of 57)',fontsize=14)
    save(fig,'figure_7_subject_routing')
    print('Generated three figures as 300-DPI PNG and vector PDF; previous validation figures not regenerated.')


if __name__=='__main__':
    main()
