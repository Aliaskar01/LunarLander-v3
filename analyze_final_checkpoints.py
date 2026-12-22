"""Secondary diagnostic: final checkpoints versus validation-selected checkpoints.

This analysis does not select a model or change the main experiment protocol.
"""
import json
import numpy as np
from experiment import ROOT, TRAIN_SEEDS, TEST_SEEDS, setup, load_agent, evaluate, summarize, write_csv, write_json


def main():
    setup(0)
    rows=[]
    for seed in TRAIN_SEEDS:
        folder=ROOT/'runs'/f'seed_{seed}'
        agent,_=load_agent(folder/'final_model.pth')
        episodes=evaluate(agent,TEST_SEEDS)
        write_csv(folder/'final_test_episodes.csv',episodes)
        final=summarize(episodes)
        selected=json.loads((folder/'test_summary.json').read_text())
        rows.append({'training_seed':seed,'final_mean_return':final['mean_return'],
                     'selected_mean_return':selected['mean_return'],
                     'final_minus_selected':final['mean_return']-selected['mean_return'],
                     'final_episode_sd':final['std_return_across_episodes'],
                     'final_return_ge_200_percent':final['return_ge_200_percent']})
    means=[r['final_mean_return'] for r in rows]
    summary={'role':'secondary diagnostic; no model selection or hyperparameter tuning',
             'test_seeds':TEST_SEEDS,'mean_final_return':float(np.mean(means)),
             'std_of_final_run_means':float(np.std(means,ddof=1)), 'runs':rows}
    write_csv(ROOT/'results/final_checkpoint_comparison.csv',rows)
    write_json(ROOT/'results/final_checkpoint_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
