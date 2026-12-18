import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from prepare import TABLE, CACHE, META, sha

meta = json.loads(META.read_text())
assert sha(TABLE)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
df = pd.read_csv(TABLE,keep_default_na=False)
print(df.subset.value_counts(), df.groupby('split').image_id.nunique())
print('genus disagreements', (df.species.str.split().str[0]!=df.genus).sum())
df[df.species.str.split().str[0]!=df.genus].groupby(["species","genus","split"]).size().to_csv("reports/genus.csv")
assert (df.subset==df.split).all()
print('multiple types', (df.groupby('species').type.nunique()>1).sum())
train = df[df.split=='train'].copy()
train['count'] = train.species.map(train.species.value_counts())
train['aspect'] = train[['width','height']].max(axis=1)/train[['width','height']].min(axis=1)
selected = pd.concat([train[train['count']<100].nlargest(500,'aspect').drop_duplicates('species').head(4),
                      train.sample(4,random_state=42)])
pixels = np.load(CACHE,mmap_mode='r')
grid = Image.new('L',(960,320),255)
draw = ImageDraw.Draw(grid)
for j,(i,row) in enumerate(selected.iterrows()):
    x,y = j%4*240,j//4*160
    im = pixels[i]
    grid.paste(Image.fromarray(im),(x,y+42))
    grid.paste(Image.fromarray(np.rot90(im)),(x+110,y+42))
    draw.text((x,y),f'{row.species}\nn={row["count"]}   {row.width}x{row.height}   fit / 90 deg',fill=0)
grid.save('reports/grid.png')
