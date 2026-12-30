import json,re,sys
from net import *
o=[]
for p in ls('PHerc0139/segments/'):
    m=re.search(r'/(\d+)-w(\d+)_',p)
    if not m:continue
    a=m[1];sv=ls(p+'surface-volumes/');s=[q for q in sv if '9.362um' in q and '20250728140407.zarr' in q];s2=[q for q in sv if '2.399um' in q and '20260102150214.zarr' in q]
    d=p+f'mesh/{a}-on-20250728140407-9.362um.tifxyz/';mt=raw(d+'meta.json')
    r=dict(w=int(m[2]),p=p,mesh=d,meta=json.loads(mt) if mt else None,sv=s,sv2=s2)
    for k,q in(('z9',s),('z2',s2)):
        if q:
            r[k]={}
            for l in range(6):
                z=raw(q[0]+f'{l}/.zarray')
                if z:j=json.loads(z);r[k][l]=(j['shape'],j['chunks'],(j['compressor'] or {}).get('id'),j['dtype'])
    o.append(r);print(r['w'],r['meta'] and (r['meta'].get('scale'),r['meta'].get('bbox')),r.get('z9'),{k:v[0] for k,v in (r.get('z2') or {}).items()},flush=True)
json.dump(o,open('data/segs.json','w'))
