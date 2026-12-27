import os,tempfile
os.environ['NUMBA_CACHE_DIR']=tempfile.mkdtemp()  # compiled code remembers the module name; never leave it beside the program
import sys,types,importlib.util
d=sys.argv[1]
pk=types.ModuleType('q');pk.__path__=[d];sys.modules['q']=pk
import numpy as np, importlib
solve=importlib.import_module('q.solve')
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
S=20000
def ref(p,iters=12,x=None):
    m=p.m;x=np.zeros(m) if x is None else x.astype(float);i,j,d,lo,hi=(v.astype(np.int64) for v in (p.i,p.j,p.d,p.lo,p.hi))
    nc,c=connected_components(coo_matrix((np.ones(len(i)),(i,j)),(m,m)),directed=False);w=np.maximum(lo,hi)/S
    for it in range(iters):
        r=x[j]-x[i]-d
        if it: w=np.where(r<0,lo,hi)/S/np.maximum(np.abs(r),.05)+1e-6
        A=coo_matrix((np.r_[w,w],(np.r_[i,j],np.r_[j,i])),(m,m)).tocsr();dg=np.asarray(A.sum(1)).ravel()+1e-6
        rhs=np.bincount(j,w*d,m)-np.bincount(i,w*d,m);x,_=cg(diags(dg)-A,rhs,x0=x,rtol=1e-3,maxiter=300,M=diags(1/dg))
    x-=np.bincount(c,x,nc)[c]/np.maximum(np.bincount(c,minlength=nc)[c],1);return x
r=np.random.default_rng(3)
for s in range(80):
    m=int(r.integers(5,20000));n=5*m;i=r.integers(0,m,n);j=np.clip(i+r.integers(1,40,n),0,m-1);k=i<j;i,j=i[k],j[k];d=r.integers(-1,3,len(i))
    if s%2: u=np.unique(i*m+j);i,j=u//m,u%m;d=r.integers(-1,3,len(i))
    lo=r.integers(1,40000,len(i));hi=r.integers(1,40000,len(i))
    p=solve.Problem.raw(m,i,j,d,lo,hi);p=p.contract(np.arange(m),m);a,b=ref(p),p.warm()
    assert a.tobytes()==b.tobytes(),(s,np.abs(a-b).max())
print('warm start: same bytes as scipy, parallel relations too')
for s in range(150):  # problems made by hand: not sorted, any direction, parallel relations; every start must reach the same energy, certified
    m=int(r.integers(3,80));n=int(r.integers(1,5*m));z=lambda:r.integers(0,m,n);w=r.random(n)
    p=solve.Problem(m,z(),z(),w,r.integers(-1,2,n),z(),z(),r.random(n),a=1.0,b=0.05)
    E=set()
    for x in (None,np.zeros(m),r.integers(-9,9,m)): E.add(p.energy(p.solve(x)));assert p.optimal
    assert len(E)==1,E
print('problems made by hand: certified, one energy from every start')
