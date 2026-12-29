"""What is public for each Grand Prize scroll: scans, surface and fibre predictions, axis files, segments.
Lists the open-data bucket one level at a time (no bulk download).  python triage.py OUT.json"""
import json, sys, urllib.parse, urllib.request, xml.etree.ElementTree as ET
B = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
SCROLLS = 'PHerc0125 PHerc0191 PHerc0211 PHerc0257 PHerc0268 PHerc0358 PHerc0800 PHerc0813 PHerc0826 PHerc1203 PHerc1218 PHerc1447 PHerc1545 PHerc0139 PHercParis4'.split()


def ls(prefix, cap=400):
    """Folders and files directly under prefix."""
    dirs, files, token = [], [], None
    while True:
        q = {'list-type': '2', 'prefix': prefix, 'delimiter': '/', 'max-keys': '1000'}
        if token:
            q['continuation-token'] = token
        try:
            x = ET.fromstring(urllib.request.urlopen(B + '?' + urllib.parse.urlencode(q), timeout=60).read())
        except Exception as e:
            return [f'ERROR {e}'], []
        dirs += [p.find(NS + 'Prefix').text[len(prefix):].rstrip('/') for p in x.findall(NS + 'CommonPrefixes')]
        files += [(c.find(NS + 'Key').text[len(prefix):], int(c.find(NS + 'Size').text)) for c in x.findall(NS + 'Contents')]
        token = x.findtext(NS + 'NextContinuationToken')
        if not token or len(dirs) + len(files) >= cap:
            return dirs, files


def get(key):
    try:
        return json.loads(urllib.request.urlopen(B + key, timeout=60).read())
    except Exception:
        return None


def shape(z):  # shape of level 0 of a zarr, version 2 or 3
    for k in ('0/.zarray', '0/zarr.json', '.zarray', 'zarr.json'):
        a = get(z + '/' + k)
        if a and 'shape' in a:
            return a['shape'], a.get('chunks') or a.get('chunk_grid', {}).get('configuration', {}).get('chunk_shape')
    return None, None


out = {}
for s in SCROLLS:
    r = out[s] = {}
    top, files = ls(s + '/')
    r['top'], r['top_files'] = top, [f for f, _ in files][:20]
    r['volumes'] = {}
    for v in ls(s + '/volumes/')[0]:
        r['volumes'][v] = shape(f'{s}/volumes/{v}')
    for name, pre in (('representations', 'representations/'), ('predictions', 'representations/predictions/'), ('surfaces', 'representations/predictions/surfaces/'),
                      ('fibers', 'representations/predictions/fibers/'), ('ink', 'representations/predictions/ink/'), ('paths', 'paths/'), ('traces', 'traces/')):
        d, f = ls(f'{s}/{pre}')
        r[name] = dict(dirs=d[:60], n_dirs=len(d), files=[x for x, _ in f][:30])
    for name in ('photos', 'transforms', 'projections'):
        d, f = ls(f'{s}/{name}/')
        r[name] = dict(dirs=d[:40], n_dirs=len(d), files=[(x, n) for x, n in f][:40], n_files=len(f))
        for sub in d[:6]:
            dd, ff = ls(f'{s}/{name}/{sub}/')
            r[name][sub] = dict(dirs=dd[:20], files=[(x, n) for x, n in ff][:25], n_files=len(ff))
    seg = ls(f'{s}/segments/', cap=5000)[0]
    r['segments'] = dict(n=len(seg), first=seg[:5], last=seg[-5:])
    r['axis'] = []
    for pre in ('', 'representations/', 'paths/', 'representations/predictions/'):
        d, f = ls(f'{s}/{pre}')
        r['axis'] += [pre + x for x in d + [y for y, _ in f] if 'umbil' in x.lower() or 'axis' in x.lower()]
    for name in list(r['representations']['dirs']):
        if name not in ('predictions',):
            d, f = ls(f'{s}/representations/{name}/')
            r['rep_' + name] = dict(dirs=d[:40], n=len(d), files=[x for x, _ in f][:20])
    for d in r['surfaces']['dirs']:
        r.setdefault('surface_shapes', {})[d] = shape(f'{s}/representations/predictions/surfaces/{d}')
    print(s, json.dumps(r)[:3000], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print('\n| scroll | scans (slices) | surface predictions | fibre predictions | axis | segments |\n|---|---|---|---|---|---|')
for s, r in out.items():
    vol = '; '.join(f"{v.split('-')[1] if '-' in v else v} {sh[0][0] if sh and sh[0] else '?'}" for v, sh in r['volumes'].items())
    print(f"| {s} | {vol} | {len(r['surfaces']['dirs'])} | {len(r['fibers']['dirs']) + len(r['fibers']['files'])} | {len(r['axis'])} | {r['segments']['n']} |")
