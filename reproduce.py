"""Reproduce training in a new directory without overwriting submitted evidence."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=[1,2,3],default=1)
    args=p.parse_args()
    source=Path(__file__).resolve().parent
    dest=args.output.resolve()
    if dest.exists():
        raise FileExistsError('Choose a new, nonexistent output directory.')
    dest.mkdir(parents=True)
    for pattern in ['*.py','requirements*.txt','project.json','README.md']:
        for file in source.glob(pattern):
            shutil.copy2(file,dest/file.name)
    subprocess.run([sys.executable,'-B',str(dest/'run_all.py'),'--workers',str(args.workers)],cwd=dest,check=True)
    print(f'Reproduction completed: {dest}')
