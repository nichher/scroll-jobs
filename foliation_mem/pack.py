"""Folder of written turns into tar files of whole turns, each about MB megabytes at most, with a list: python pack.py TURNS OUT MB"""
import hashlib, json, os, re, shutil, sys, tarfile

src, out, cap = sys.argv[1], sys.argv[2], float(sys.argv[3]) * 1e6
os.makedirs(out, exist_ok=True)
size = {}
for d in sorted(os.listdir(src)):
    m, p = re.match(r'w(\d+)_(\d+)$', d), os.path.join(src, d)
    if m and os.path.isdir(p):
        size.setdefault(int(m.group(1)), []).append((int(m.group(2)), d, sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))))
groups, cur, tot = [], [], 0
for t in sorted(size):
    s = sum(b for _, _, b in size[t])
    if cur and tot + s > cap:
        groups.append(cur)
        cur, tot = [], 0
    cur.append(t)
    tot += s
if cur:
    groups.append(cur)
rows = []
for g in groups:
    name = f'turns_w{g[0]:03d}-w{g[-1]:03d}.tar'
    with tarfile.open(os.path.join(out, name), 'w') as tar:
        for t in g:
            for _, d, _ in sorted(size[t]):
                tar.add(os.path.join(src, d), arcname=d)
    h = hashlib.sha256()
    with open(os.path.join(out, name), 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    rows.append((name, g[0], g[-1], sum(len(size[t]) for t in g), os.path.getsize(os.path.join(out, name)), h.hexdigest()))
if os.path.exists(os.path.join(src, 'turns.json')):
    shutil.copy(os.path.join(src, 'turns.json'), out)
with open(os.path.join(out, 'INDEX.md'), 'w') as f:
    f.write('| file | turn numbers | pieces | MB | sha256 |\n|---|---|---|---|---|\n')
    for name, a, b, n, s, h in rows:
        f.write(f'| [{name}]({name}) | {a} to {b} | {n} | {s / 1e6:.1f} | `{h}` |\n')
print(json.dumps(dict(files=len(rows), pieces=sum(r[3] for r in rows), turns=len(size), bytes=sum(r[4] for r in rows), largest=max(r[4] for r in rows))))
