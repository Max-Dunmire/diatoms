"""Stage epoch exports on Colab and verify extracted files in the workspace."""
import argparse
import json
from pathlib import Path
import tarfile
from prepare import sha


def inventory(folder):
    return {str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*'))
            if f.suffix in ('.json','.pt','.npz')}


def bundle(folder, check):
    hashes = inventory(folder)
    if not hashes or 'smoke/smoke.json' not in hashes and 'last.pt' not in hashes:
        raise ValueError('No checkpoint or smoke result')
    if 'last.pt' in hashes:
        assert {'best.pt','config.json','environment.json','history.json'} <= hashes.keys()
    index = folder/'SHA256'
    if check:
        assert hashes == json.loads(index.read_text())
        print('Verified',len(hashes),'files')
        return
    index.write_text(json.dumps(hashes,indent=2))
    out = folder.with_suffix('.tar')
    tmp = out.with_suffix('.part')
    with tarfile.open(tmp,'w') as tar:
        for name in [*hashes,'SHA256']:
            tar.add(folder/name,arcname=folder.name+'/'+name)
    tmp.replace(out)
    print(out,sha(out))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    bundle(args.folder,args.check)
