from pathlib import Path
import subprocess
import json
import sys
import tempfile
import zipfile

import pandas as pd
from assistant import load_best,shortlist
from package_preview import verify

def check(root):
    verify(root)
    name=json.loads((root/'bundle.json').read_text())['model']
    run=Path('runs')/name
    net,best=load_best(run,'cpu')
    d=pd.read_csv('manifests/parent-train-v1.csv.gz').set_index('annotation_id')
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile('data/ude.zip') as archive:
        for i in (14924593,14870998,14206558):
            assert d.loc[i,'split']=='val'
            blob=archive.read(d.loc[i,'path'])
            image=Path(tmp)/'crop.png'
            image.write_bytes(blob)
            result=json.loads(subprocess.check_output([sys.executable,'-B','assistant.py',str(run),str(image)],cwd=root))
            assert result==shortlist(net,best,blob)
            print(i,result['candidates'][0])

if __name__=='__main__':
    check(Path(sys.argv[1]))
