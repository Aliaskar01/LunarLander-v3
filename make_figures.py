"""Regenerate all figures and learning-curve tables from saved CSV files."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiment import ROOT, TRAIN_SEEDS, write_csv


def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    out = ROOT/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False,
                         'axes.spines.right':False, 'figure.dpi':140})
    colors=['#2563a6','#d36a28','#21845c']
    histories=[read(ROOT/'runs'/f'seed_{s}'/'history.csv') for s in TRAIN_SEEDS]
    smooth=np.array([np.convolve([float(x['return']) for x in h],np.ones(100)/100,'valid') for h in histories])
    x=np.arange(100,100+smooth.shape[1])
    fig,ax=plt.subplots(figsize=(9,4.5))
    for seed,curve,c in zip(TRAIN_SEEDS,smooth,colors):
        ax.plot(x,curve,color=c,alpha=.65,lw=1,label=f'Seed {seed}')
    mean,std=smooth.mean(axis=0),smooth.std(axis=0,ddof=1)
    ax.plot(x,mean,color='#172a3a',lw=2.2,label='Mean across 3 runs')
    ax.fill_between(x,mean-std,mean+std,color='#68869d',alpha=.18,label='±1 SD across runs')
    ax.axhline(200,color='#777',ls='--',lw=1)
    ax.set(xlabel='Training episode',ylabel='Return, rolling mean over 100 episodes',title='DQN learning curves across independent seeds')
    ax.legend(fontsize=8,loc='lower right'); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(out/'learning_curves.png'); plt.close(fig)
    write_csv(ROOT/'results'/'learning_curve_summary.csv',[
        {'episode':int(e),'mean_rolling100':float(m),'std_across_runs':float(s)}
        for e,m,s in zip(x,mean,std)])
    fig,ax=plt.subplots(figsize=(9,4.5))
    for seed,c in zip(TRAIN_SEEDS,colors):
        v=read(ROOT/'runs'/f'seed_{seed}'/'validation.csv')
        ax.plot([int(a['episode']) for a in v],[float(a['mean_return']) for a in v],marker='o',ms=3,color=c,label=f'Seed {seed}')
    ax.axhline(200,color='#777',ls='--',lw=1)
    ax.set(xlabel='Training episode',ylabel='Mean return on 20 validation episodes',title='Validation performance and checkpoint selection')
    ax.legend(); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(out/'validation_curves.png'); plt.close(fig)
    comp=read(ROOT/'results'/'comparison.csv')
    labels=[f'DQN {s}' for s in TRAIN_SEEDS]+['Heuristic','Random']
    values=[float(r['mean_return']) for r in comp]
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.bar(labels,values,color=colors+['#64748b','#a2a9b1'])
    for i,v in enumerate(values):
        ax.text(i,v+(7 if v>=0 else -7),f'{v:.1f}',ha='center',va='bottom' if v>=0 else 'top')
    ax.axhline(0,color='#777',lw=.8)
    ax.set(ylabel='Mean test return (100 episodes each)',title='Held-out comparison on identical environment seeds')
    ax.margins(y=.18); ax.grid(axis='y',alpha=.15)
    fig.tight_layout(); fig.savefig(out/'test_comparison.png'); plt.close(fig)
    samples=[[float(x['return']) for x in read(ROOT/'runs'/f'seed_{s}'/'test_episodes.csv')] for s in TRAIN_SEEDS]
    samples += [[float(x['return']) for x in read(ROOT/'results'/f'{p}_episodes.csv')] for p in ['heuristic','random']]
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.boxplot(samples,tick_labels=labels,showmeans=True)
    ax.axhline(200,color='#777',ls='--',lw=1)
    ax.set(ylabel='Test episode return',title='Episode variability within each policy')
    ax.grid(axis='y',alpha=.15)
    fig.tight_layout(); fig.savefig(out/'test_distributions.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.6))
    h=histories[0]
    ax.plot([int(r['episode']) for r in h],[float(r['epsilon']) for r in h],color=colors[0])
    ax.set(xlabel='Training episode',ylabel='Exploration probability after episode',title='Shared epsilon schedule for all three runs')
    ax.grid(alpha=.15); fig.tight_layout(); fig.savefig(out/'epsilon_decay.png'); plt.close(fig)
    print('Generated five figures and learning_curve_summary.csv')


if __name__=='__main__':
    main()
