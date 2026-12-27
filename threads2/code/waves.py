"""line waves of the published ink maps. waves(name,zlist,p) -> dict of arrays [len(zlist), ncol] at 1 mm stride"""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from geo import *
from scipy.ndimage import gaussian_filter as G, map_coordinates
PX=.0768;BIN=52;ST=13;GAP=13
def nblur(a,m,s):return G(a*m,s)/np.maximum(G(m,s),1e-3)
def load(n):
    I=np.load(D+'seg/'+n+'/ink.npy').astype('f4');x,y,z=seg(n);return prep(I,x,y,z)
def prep(I,x,y,z):
    ok=np.isfinite(x);t,_=angle(x,y,z)
    fr,fc=I.shape[0]/x.shape[0],I.shape[1]/x.shape[1]
    # continuous turn: unwrap along columns on a filled angle, then tie rows to the middle row
    s=np.exp(1j*np.where(ok,t,0))*ok
    s=G(s.real,(2,1))+1j*G(s.imag,(2,1));T=np.angle(s)
    T=np.unwrap(T,axis=1);r0=T.shape[0]//2;c=T.shape[1]//2
    k=np.unwrap(T[:,c]);T=(T-T[:,c:c+1]+k[:,None])/2/np.pi
    M=np.kron(ok,np.ones((3,3),bool))
    def up(a,o=1):
        R,C=np.mgrid[0:I.shape[0],0:I.shape[1]:4];return map_coordinates(a,[R/fr,C/fc],order=o,mode='nearest')
    zf=np.where(ok,z,np.nan);w=G(ok.astype('f4'),2);zf=G(np.where(ok,z,0),2)/np.maximum(w,1e-3);zf[w<.02]=np.nan
    R,C=np.mgrid[0:I.shape[0],0:I.shape[1]]
    V=(ok[np.minimum((R/fr).astype(int),ok.shape[0]-1),np.minimum((C/fc).astype(int),ok.shape[1]-1)]).astype('f4')
    del R,C
    a=nblur(I,V,.25/PX)-nblur(I,V,2.5/PX);a*=V;sd=np.sqrt(nblur(a*a,V,10/PX))
    return dict(L=np.where(V>0,a/np.maximum(sd,1e-3),0).astype('f4'),V=V,T=T,z=zf,fr=fr,fc=fc)
def wave(g,r0,c0,p,lo,hi,rng=None):
    """bins centred at columns c0, rows r0+lo..r0+hi (px), r0 per bin; returns complex coefficient and valid share"""
    n=hi-lo;L,V=g['L'],g['V'];H,W=L.shape;out=np.zeros(len(c0),complex);va=np.zeros(len(c0));P=p/PX
    e=np.exp(2j*np.pi*(np.arange(lo,hi)+.5)/P)
    for i,(r,c) in enumerate(zip(r0,c0)):
        if not np.isfinite(r):continue
        r=int(round(r));a,b=r+lo,r+hi;l,m=int(c)-BIN//2,int(c)+BIN//2
        if a<0 or b>H or l<0 or m>W:continue
        q=L[a:b,l:m];v=V[a:b,l:m];va[i]=v.mean();k=v.sum(1);s=np.where(k>0,q.sum(1)/np.maximum(k,1),0)
        if rng is not None:
            B=13;j=rng.permutation(n//B);s=np.concatenate([s[:n//B*B].reshape(-1,B)[j].ravel(),s[n//B*B:]])
        w=(k>BIN*.3).astype(float);
        if w.sum()<n*.5:continue
        s=(s-(s*w).sum()/w.sum())*w;d=np.sqrt((s*s).sum()*w.sum()/2)
        out[i]=(s*e).sum()/max(d,1e-6)
    return out,va
def rows_at(g,z0,c0):
    """row (ink px) at which the surface has height z0, for ink columns c0"""
    cc=np.clip((np.asarray(c0)/g['fc']).round().astype(int),0,g['z'].shape[1]-1);o=np.full(len(cc),np.nan)
    for i,c in enumerate(cc):
        q=g['z'][:,c];k=np.nonzero(np.isfinite(q))[0]
        if len(k)<10:continue
        s=q[k]-z0;j=np.nonzero(np.sign(s[:-1])!=np.sign(s[1:]))[0]
        if len(j):o[i]=(k[j[0]]+.5)*g['fr']
    return o
def turn_at(g,r,c):
    return map_coordinates(g['T'],[np.nan_to_num(r)/g['fr'],np.asarray(c)/g['fc']],order=1,mode='nearest')
