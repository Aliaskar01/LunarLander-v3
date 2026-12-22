"""Run three independent trainings, then evaluate all methods and build figures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from experiment import TRAIN_SEEDS, ROOT


def run_seed(seed):
    log = ROOT/'logs'/f'train_seed_{seed}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-B', str(ROOT/'experiment.py'), 'train',
                        '--seed',str(seed)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print(f'Completed seed {seed}. Log: {log}', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1,choices=[1,2,3])
    p.add_argument('--evaluate-only',action='store_true')
    args=p.parse_args()
    if not args.evaluate_only:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_seed,TRAIN_SEEDS))
    subprocess.run([sys.executable,'-B',str(ROOT/'experiment.py'),'evaluate'],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-B',str(ROOT/'make_figures.py')],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-B',str(ROOT/'analyze_final_checkpoints.py')],check=True,cwd=ROOT)
