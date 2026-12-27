import sys, re, os, time, urllib.request as U, urllib.parse as Q, concurrent.futures as cf
S = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; K = 'PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2'; s = [int(a) for a in sys.argv[1:]][::-1]; B = [(a - 640, a + 640) for a in s]; c = 192
def web(u):
    for a in range(9):
        try: return U.urlopen(u, timeout=60).read()
        except OSError as e: err = e; time.sleep(1.6 ** a)
    raise err
def ls(p):
    t = None
    while True:
        q = {'list-type': 2, 'max-keys': 1000, 'prefix': p}
        if t: q['continuation-token'] = t
        x = web(S + '?' + Q.urlencode(q)).decode(); yield from ((k, int(n)) for k, n in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x, re.S)); t = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not t: return
        t = t.group(1)
L = [(f'{K}.zarr/{n}', None, f'v.zarr/{n}') for n in ('.zattrs', '.zgroup')] + [(f'{K}.zarr/{l}/.zarray', None, f'v.zarr/{l}/.zarray') for l in range(6)] + [(K + '.normal-grids/metadata.json', None, 'g/metadata.json')]
for zc in range(B[0][0] // c, B[0][1] // c + 1): L += [(k, n, 'v.zarr/0/' + '/'.join(k.split('/')[-3:])) for k, n in ls(f'{K}.zarr/0/{zc}/') if all(int(i) * c <= b[1] and int(i) * c + c >= b[0] for i, b in zip(k.split('/')[-3:], B))]
for d, b in zip(('xy', 'xz', 'yz'), B): L += [(k, n, f'g/{d}/' + k.split('/')[-1]) for k, n in ls(f'{K}.normal-grids/{d}/') if b[0] <= int(k.split('/')[-1].split('.')[0]) <= b[1]]
def get(it):
    k, n, p = it
    if os.path.exists(p) and (n is None or os.path.getsize(p) == n): return
    os.makedirs(os.path.dirname(p), exist_ok=True); d = b'' if n == 0 else web(S + Q.quote(k)); open(p + '.part', 'wb').write(d); os.replace(p + '.part', p)
print(len(L), 'files, %.1f GB' % (sum(n or 0 for _, n, _ in L) / 1e9), flush=True)
with cf.ThreadPoolExecutor(32) as ex: list(ex.map(get, L))
