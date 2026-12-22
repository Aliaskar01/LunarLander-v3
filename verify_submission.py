"""Verify recorded experiment evidence and required submission artifacts."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from experiment import ROOT, TRAIN_SEEDS, TEST_SEEDS, VALIDATION_SEEDS, source_hashes, evaluate, load_agent, setup, write_json


def rows(path):
    with Path(path).open(encoding='utf-8') as f: return list(csv.DictReader(f))


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),(a,b)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun-sample',action='store_true',help='Re-evaluate first 3 test seeds for each DQN model')
    args=p.parse_args()
    setup(0)
    required=['README.md','CONTRIBUTIONS.md','DEFENSE_GUIDE.md','SUBMISSION_CHECKLIST.md',
              'requirements.txt','requirements-artifacts.txt','environment.lock.txt','project.json',
              'documents/report.pdf','documents/presentation.pdf','documents/presentation.html',
              'documents/speaker_notes.txt','documents/slides_source.json',
              'figures/learning_curves.png','figures/validation_curves.png',
              'figures/test_comparison.png','figures/test_distributions.png','figures/epsilon_decay.png',
              'demo/backup_demo.mp4','demo/backup_demo.json',
              'results/aggregate.json','results/comparison.csv',
              'results/final_checkpoint_comparison.csv','results/final_checkpoint_summary.json']
    for name in required:
        assert (ROOT/name).is_file() and (ROOT/name).stat().st_size>0,name
    means=[]
    details=[]
    comparison=rows(ROOT/'results/comparison.csv')
    assert len(comparison)==5
    for seed in TRAIN_SEEDS:
        folder=ROOT/'runs'/f'seed_{seed}'
        config=json.loads((folder/'config.json').read_text())
        assert config['source_sha256']==source_hashes(),'Training source changed after the recorded run'
        assert config['training_seed']==seed and config['episodes']==1500
        assert config['validation_seeds']==VALIDATION_SEEDS
        assert config['test_seeds']==TEST_SEEDS
        h=rows(folder/'history.csv')
        assert len(h)==1500
        assert [int(r['episode']) for r in h]==list(range(1,1501))
        assert [int(r['environment_seed']) for r in h]==list(range(seed*100000+1,seed*100000+1501))
        train=json.loads((folder/'training_summary.json').read_text())
        assert sum(int(x['length']) for x in h)==train['environment_steps']
        val=rows(folder/'validation.csv')
        assert [int(r['episode']) for r in val]==list(range(100,1501,100))
        best=max(val,key=lambda x:float(x['mean_return']))
        assert int(best['episode'])==train['best_episode']
        ck=torch.load(folder/'best_model.pth',map_location='cpu',weights_only=True)
        assert ck['metadata']['checkpoint_episode']==train['best_episode']
        assert ck['metadata']['training_seed']==seed
        assert (folder/'final_model.pth').is_file()
        final_ck=torch.load(folder/'final_model.pth',map_location='cpu',weights_only=True)
        assert final_ck['metadata']['checkpoint_episode']==1500
        assert final_ck['metadata']['training_seed']==seed
        test=rows(folder/'test_episodes.csv')
        assert [int(r['environment_seed']) for r in test]==TEST_SEEDS
        metric=json.loads((folder/'test_summary.json').read_text())
        rewards=np.array([float(r['return']) for r in test])
        close(rewards.mean(),metric['mean_return'])
        close(rewards.std(ddof=1),metric['std_return_across_episodes'])
        close(100*np.mean(rewards>=200),metric['return_ge_200_percent'])
        comparison_row=next(r for r in comparison if r['method']=='DQN' and int(r['training_seed'])==seed)
        for key in ['mean_return','std_return_across_episodes','return_ge_200_percent','settled_percent']:
            close(metric[key],comparison_row[key])
        if args.rerun_sample:
            agent,_=load_agent(folder/'best_model.pth')
            sample=evaluate(agent,TEST_SEEDS[:3])
            for actual,saved in zip(sample,test[:3]):
                close(actual['return'],saved['return'])
                assert actual['length']==int(saved['length'])
                assert actual['outcome']==saved['outcome']
        means.append(rewards.mean())
        details.append({'training_seed':seed,'training_episodes':len(h),'test_episodes':len(test),'checkpoint_episode':train['best_episode']})
    agg=json.loads((ROOT/'results/aggregate.json').read_text())
    close(np.mean(means),agg['mean_return_across_runs'])
    close(np.std(means,ddof=1),agg['std_of_run_mean_returns'])
    final_summary=json.loads((ROOT/'results/final_checkpoint_summary.json').read_text())
    final_means=[]
    for seed in TRAIN_SEEDS:
        final_rows=rows(ROOT/'runs'/f'seed_{seed}'/'final_test_episodes.csv')
        assert [int(r['environment_seed']) for r in final_rows]==TEST_SEEDS
        final_means.append(np.mean([float(r['return']) for r in final_rows]))
    close(np.mean(final_means),final_summary['mean_final_return'])
    close(np.std(final_means,ddof=1),final_summary['std_of_final_run_means'])
    for policy in ['heuristic','random']:
        test=rows(ROOT/'results'/f'{policy}_episodes.csv')
        assert [int(r['environment_seed']) for r in test]==TEST_SEEDS
        row=next(r for r in comparison if r['method']==policy)
        rewards=np.array([float(r['return']) for r in test])
        close(rewards.mean(),row['mean_return'])
        close(rewards.std(ddof=1),row['std_return_across_episodes'])
    demo=json.loads((ROOT/'demo/backup_demo.json').read_text())
    assert [r['environment_seed'] for r in demo['episodes']]==list(range(10_000_000,10_000_003))
    assert demo['model'].replace('\\','/')=='runs/seed_11/best_model.pth'
    assert len(json.loads((ROOT/'documents/slides_source.json').read_text()))==11
    result={'status':'passed','required_files_checked':len(required),'runs':details,
            'checks':['source hashes','1500 episodes per seed','disjoint protocol','validation checkpoint selection',
                      'saved model metadata','held-out seed lists','independent aggregate calculation','required artifacts'],
            'rerun_first_three_test_episodes_per_model':args.rerun_sample}
    write_json(ROOT/'results/verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
