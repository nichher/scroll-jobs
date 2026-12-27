"""Memory by stage for foliation-scroll. Peak RSS of this process per wrapped function (the kernel's own high-water mark, reset at
every function boundary) and the big numpy arrays alive when the peak of the solver is near. Changes no result."""
import functools, gc, json, os, sys, time
import numpy as np

LOG = open(os.environ.get('PROBE', 'probe.jsonl'), 'a', buffering=1)
T0 = time.time()
stack = []


def status():
    d = {}
    for l in open('/proc/self/status'):
        if l.startswith(('VmRSS', 'VmHWM')):
            d[l[2:5]] = int(l.split()[1]) / 1024
    return d['RSS'], d['HWM']


def fold():
    """Move the high-water mark since the last boundary into every open function, then reset it."""
    r, h = status()
    for s in stack:
        s['peak'] = max(s['peak'], h)
    try:
        open('/proc/self/clear_refs', 'w').write('5')
    except OSError:
        pass
    return r


def arrays(top=14, least=20e6):
    """Large arrays by owner: names from the frames of the call stack and from the attributes of the objects in them."""
    seen, out = set(), []

    def add(name, a, depth=0):
        if isinstance(a, np.ndarray):
            b = a
            while isinstance(b.base, np.ndarray):
                b = b.base
            if id(b) not in seen and b.nbytes >= least:
                seen.add(id(b))
                out.append((round(b.nbytes / 2**20), name, str(b.dtype), list(b.shape)))
        elif depth < 3:
            if isinstance(a, dict):
                for k, v in list(a.items())[:200]:
                    add(f'{name}[{k}]', v, depth + 1)
            elif isinstance(a, (list, tuple)) and len(a) < 200:
                for k, v in enumerate(a):
                    add(f'{name}[{k}]', v, depth + 1)
            elif type(a).__module__.startswith('foliation'):
                for k, v in vars(a).items():
                    add(f'{name}.{k}', v, depth + 1)

    f = sys._getframe(2)
    while f:
        if 'foliation' in f.f_code.co_filename and 'probe' not in f.f_code.co_filename:
            for k, v in list(f.f_locals.items()):
                add(f'{f.f_code.co_name}:{k}', v)
        f = f.f_back
    out.sort(reverse=True)
    return dict(total=sum(o[0] for o in out), top=out[:top])


def wrap(owner, name, label=None, dump=False):
    if not hasattr(owner, name):
        return
    f = getattr(owner, name)
    label = label or f'{getattr(owner, "__name__", owner)}.{name}'

    @functools.wraps(f)
    def g(*a, **k):
        r0 = fold()
        s = dict(peak=r0)
        stack.append(s)
        t = time.time()
        live = arrays() if dump else None
        try:
            return f(*a, **k)
        finally:
            r1 = fold()
            stack.pop()
            row = dict(at=round(t - T0, 1), s=round(time.time() - t, 2), depth=len(stack), f=label, before=round(r0), peak=round(s['peak']), after=round(r1))
            if live and live['top']:
                row['live'] = live
            if row['s'] > 0.5 or row['peak'] - row['before'] > 50:
                LOG.write(json.dumps(row) + '\n')

    setattr(owner, name, g)


def install():
    from foliation import field, fibres, graph, mesh, scroll, solve
    for n in ('extract', 'direction', 'relate', 'solve', 'surface', 'wrap'):
        wrap(scroll.Scroll, n)
    for n in ('__init__', 'problem', 'sheets', 'solve'):
        wrap(scroll.Joint, n, dump=n != '__init__')
    if hasattr(scroll, 'Block'):
        wrap(scroll.Block, '__init__')
    if hasattr(scroll, 'relate'):
        wrap(scroll.relate.Block, '__init__')
        for n in ('relations', 'aggregate', 'gap_edges', '_orient', '_signed_neighbours'):
            wrap(scroll.relate, n)
    wrap(scroll, 'merge')
    wrap(scroll, 'cascade')
    for n in ('contract', 'warm', 'best_move', 'solve'):
        wrap(solve.Problem, n, dump=True)
    wrap(solve, 'mincut', dump=True)
    if hasattr(solve, 'lean'):
        for n in ('best_move', 'contract', 'cascade'):
            wrap(solve.lean, n)
    for n in ('assemble', 'gap_edges', '_orient', '_agg'):
        if hasattr(graph, n):
            wrap(graph, n, dump=n in ('gap_edges', '_orient'))
    wrap(field.Field, '__init__', dump=True)
    wrap(field.Field, 'box', dump=False)
    wrap(mesh, 'supporter', dump=True)
