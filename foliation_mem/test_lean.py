import os,sys,tempfile; os.environ['NUMBA_CACHE_DIR']=tempfile.mkdtemp(); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'own','foliation'))
import numpy as np, lean, time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as cc, maximum_flow
cl=lambda n,i,j: cc(coo_matrix((np.ones(len(i),np.int8),(i,j)),(n,n)),directed=False)
def ref_contract(i,j,d,lo,hi,g,n):
    i,j=g[i].astype(np.int64),g[j].astype(np.int64);k=i!=j;i,j,d,lo,hi=i[k],j[k],d[k].astype(np.int64),lo[k],hi[k];f=i>j
    i,j,d,lo,hi=np.where(f,j,i),np.where(f,i,j),np.where(f,-d,d),np.where(f,hi,lo),np.where(f,lo,hi)
    u,v=np.unique((i*n+j)*8+d+3,return_inverse=True);ij=u//8
    return ij//n,ij%n,u%8-3,np.bincount(v,lo,len(u)).astype(np.int64),np.bincount(v,hi,len(u)).astype(np.int64)
def ref_cascade(C,ci,cj,cw,cd,si,sj,sizes,wmin=.3):
    m=len(C);g=np.arange(m);left=np.ones(m,bool);firm=(cw>wmin)&(cd==0);off=m
    for size in sizes:
        q=(C.astype(float)//size).astype(np.int64);k=firm&left[ci]&left[cj]&(q[ci]==q[cj]).all(1)
        n,h=cl(m,ci[k],cj[k]);bad=np.zeros(n,bool);t=h[si]==h[sj];bad[h[si[t]]]=True
        ok=left&~bad[h];g[ok]=off+h[ok];off+=n;left&=~ok
    return np.unique(g,return_inverse=True)[1]
def ref_move(m,i,j,d,lo,hi,x):
    t=x[j]-x[i];lo,hi=lo.astype(np.int64),hi.astype(np.int64)
    R=np.where(t>=d,hi,-lo);F=np.where(t<=d,lo,-hi)
    phi=np.clip(0,-F,R);un=(np.bincount(j,phi,m)-np.bincount(i,phi,m)).astype(np.int64);cf,cr=R-phi,F+phi
    p,q=np.nonzero(un>0)[0],np.nonzero(un<0)[0]
    G=coo_matrix((np.r_[cf,cr,un[p],-un[q]],(np.r_[i,j,np.full(len(p),m),q],np.r_[j,i,p,np.full(len(q),m+1)])),(m+2,m+2)).tocsr()
    G.sum_duplicates();G=G.astype(np.int32);fl=maximum_flow(G,m,m+1)
    val=fl.flow_value+un[q].sum()
    res=(G-fl.flow).tocsr();res.data[res.data<0]=0;res.eliminate_zeros()
    from scipy.sparse.csgraph import breadth_first_order
    S=np.zeros(m+2,bool);S[breadth_first_order(res.T.tocsr(),m+1,return_predecessors=False)]=True
    return S[:m],-val
r=np.random.default_rng(0);moves=0
for s in range(400):
    m=int(r.integers(3,300));n=int(r.integers(1,6*m));i=r.integers(0,m,n);j=r.integers(0,m,n);k=i!=j;i,j=i[k].astype(np.int32),j[k].astype(np.int32);n=len(i)
    d=r.integers(-2,3,n).astype(np.int8);w=r.random(n).astype(np.float32);w[r.random(n)<.2]=np.float32(.3)
    lo=r.integers(0,30000,n).astype(np.int32);hi=np.where(r.random(n)<.5,lo,lo//20).astype(np.int32)
    g=r.integers(0,max(2,m//3),m).astype(np.int32);N=int(g.max())+1
    assert all(np.array_equal(a,b) for a,b in zip(lean.contract(i,j,d,lo,hi,g,N),ref_contract(i,j,d,lo,hi,g,N)))
    C=(r.random((m,3))*300).astype(np.float32);cut=n//2;dd=(d*(r.random(n)<.3)).astype(np.int8)
    a=(C,i[:cut],j[:cut],w[:cut],dd[:cut],i[cut:],j[cut:])
    for z in ((96,48),(200,),(150,75,40,10)): assert np.array_equal(lean.cascade(*a,z),ref_cascade(*a,z))
    x=r.integers(-2,3,m);k=(x[j]-x[i]==d)&(w>.05);assert np.array_equal(lean.sheets(m,i,j,d,w,x,.05),cl(m,i[k],j[k])[1])
    phi=np.zeros(n,np.int32)
    for _ in range(60):
        E=lean.energy(i,j,d,lo,hi,x);S,g1=lean.best_move(m,i,j,d,lo,hi,x,phi);T,g2=ref_move(m,i,j,d,lo,hi,x)
        assert g1==g2,(s,g1,g2)
        if not g1: break
        assert np.array_equal(S,T);x=x+S;moves+=1;assert lean.energy(i,j,d,lo,hi,x)==E-g1
def ref_merge(n,i,j,d,w):
    k=i!=j;i,j,d,w=i[k].astype(np.int64),j[k].astype(np.int64),d[k].astype(np.int64),w[k];f=i>j
    u,inv=np.unique(((np.where(f,j,i)*n+np.where(f,i,j))*8+np.where(f,-d,d)+3)*2+~f,return_inverse=True);ij=u//16
    return (ij//n).astype(np.int32),(ij%n).astype(np.int32),((u//2)%8-3).astype(np.int8),(u%2).astype(bool),np.bincount(inv,w,len(u)).astype(np.float32)
for s in range(200):
    small=s%2; n=int(r.integers(2,60)) if small else 2_600_000   # large numbers: products above 2^31
    e=int(r.integers(1,20000)); base=0 if small else n-60
    i=(base+r.integers(0,min(n,60),e)).astype(np.int32);j=(base+r.integers(0,min(n,60),e)).astype(np.int32);d=r.integers(-2,3,e).astype(np.int8);w=r.random(e).astype(np.float32)
    for q in (w,w.astype(float)): assert all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(lean.merge(n,i,j,d,q),ref_merge(n,i,j,d,q)))
    g=np.arange(n,dtype=np.int32);lo=r.integers(0,9999,e).astype(np.int32)
    assert all(np.array_equal(a,b) for a,b in zip(lean.contract(i,j,d,lo,lo,g,n),ref_contract(i,j,d,lo,lo,g,n)))
print('all equal, moves',moves)
