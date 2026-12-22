"""Create an integrity manifest and a ZIP of the complete checked package."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent


def main():
    verification=json.loads((ROOT/'results/verification.json').read_text())
    if verification['status']!='passed':
        raise RuntimeError('Run verify_submission.py successfully before packaging')
    ignored={'.venv','__pycache__','.git','smoke_test'}
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and
                 not any(part in ignored for part in p.relative_to(ROOT).parts) and
                 p.suffix not in {'.pyc','.zip'} and p.name!='MANIFEST.sha256')
    lines=[f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}' for p in files]
    manifest=ROOT/'MANIFEST.sha256'
    manifest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive=ROOT.parent/(ROOT.name+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[manifest]:
            z.write(p,arcname=(Path(ROOT.name)/p.relative_to(ROOT)).as_posix())
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'Corrupt archive member: {bad}')
    print(f'Packaged {len(files)+1} files: {archive}')


if __name__=='__main__':
    main()
