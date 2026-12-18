"""Stream the candidate catalog. No external images or evaluation examples are read."""
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import csv,hashlib,io,json,re

ROOT=Path('data/microscopy')
OUT=Path('reports/transfer')
def audit():
    digests={}
    for f in ['metadata.download','sources.csv']:
        with (ROOT/f).open('rb') as stream:
            digests[f]=hashlib.file_digest(stream,'sha256').hexdigest()
    assert digests['sources.csv']=='2da1150614df7c7afdc8ce279be439c5ea69f34f9e65823cbb62ffc1820878aa'
    csv.field_size_limit(4000000)
    with (ROOT/'sources.csv').open() as f:
        origins={r['dir_name']:r['microscopy'] for r in csv.DictReader(f)}
    split,modalities,bright=Counter(),Counter(),Counter()
    by_source=defaultdict(Counter)
    idx=defaultdict(set)
    names=set()
    with ZipFile(ROOT/'metadata.download') as z, z.open('metadata.csv') as f:
        table=csv.DictReader(io.TextIOWrapper(f,encoding='utf8'))
        for r in table:
            mod=r['microscopy'].lower()
            split[r['dset']]+=1
            modalities[mod]+=1
            src=r['dir_name']
            names.add(src)
            if 'diatom' in (r['organism']+r['name']+r['label']).lower():bright['diatom_text_any_modality']+=1
            if 'brightfield' not in mod:continue
            c=by_source[src]
            c['total']+=1
            c['train']+=r['dset']=='train'
            c['crop']+=r['crop'].lower()=='true'
            c['pure_train']+=r['dset']=='train' and mod=='brightfield' and r['channels'].lower()=='brightfield'
            c['cell_type_train']+=r['dset']=='train' and r['category']=='cell_type'
            if r['dset']=='train':idx[src].add(r['idx'])
    rows=[dict(source=k,catalog=origins.get(k),train_idx=len(idx[k]),**c) for k,c in sorted(by_source.items())]
    result=dict(sha256=digests,rows=sum(split.values()),sources=len(names),split=split,modalities=modalities,
                diatom_text_any_modality=bright['diatom_text_any_modality'],brightfield=rows,columns=table.fieldnames)
    (OUT/'microscopy.json').write_text(json.dumps(result,indent=2))
    print(split,modalities,bright,rows)
if __name__=='__main__':audit()
