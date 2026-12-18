"""Verify exact species titles for optional outbound links. Never save page content."""
import html
import json
import re
import time
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError,URLError

def verify(label):
    slug=label.lower().replace(' ','_')
    if not re.fullmatch('[a-z]+_[a-z]+',slug):
        return None
    url='https://diatoms.org/species/'+slug
    request=Request(url,headers={'User-Agent':'DiatomProject/1.0 (species link verifier)'})
    with urlopen(request,timeout=10) as res:
        final=res.geturl()
        if not final.startswith('https://diatoms.org/species/'):
            return None
        title=re.search(r'<title>([^<]*)</title>',res.read(65536).decode(errors='replace'),re.I)
        if title and html.unescape(title[1]).split('|')[0].strip()==label:
            return final
    return None

if __name__=='__main__':
    labels=json.loads(Path('manifests/parent-train-v1.json').read_text())['labels']
    dest=Path('reports/guide-links.json')
    links=json.loads(dest.read_text()) if dest.exists() else {}
    for label in labels:
        if Path('overnight/STOP').exists():break
        if label in links:continue
        try:
            url=verify(label)
        except HTTPError as e:
            if e.code in (403,429):break
            url=None
        except (URLError,TimeoutError):
            url=None
        if url:
            links[label]=url
            dest.write_text(json.dumps(links,indent=2))
        time.sleep(1)
    print(len(links),'exact title matches')
