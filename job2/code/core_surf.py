"""core_surf.py OUT.tar Z0 Z1 [mode=core|ctl]   sheets inside the innermost mapped turn (or, mode=ctl, seeds on mapped turns with writing): every sheet met by rays towards the axis is a seed; followed with follow.py on the public m7 prediction. Frame: 9.6 um voxels, xyz."""
import sys,os,io,json,time,tarfile,urllib.request,urllib.error,threading,numpy as np,tifffile
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import geom
S3='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/'
def get(k):
    for t in range(8):
        try:return urllib.request.urlopen(S3+k,timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:pass
        time.sleep(1.5**t)
    raise RuntimeError(k)
class Mask:
    def __init__(s,key,n=120):
        s.k=key;z=json.loads(get(key+'/0/.zarray'));s.sh=np.array(z['shape']);s.c=z['chunks'][0];s.get=lru_cache(n)(s._g)
    def _g(s,k):
        import blosc2
        b=get(s.k+'/0/%d/%d/%d'%k)
        return None if b is None else np.packbits(np.frombuffer(blosc2.decompress(b),np.uint8).reshape(s.c,s.c,s.c)>0,axis=-1)
    def at(s,q):
        sh=q.shape[:-1];q=q.reshape(-1,3);ok=((q>=0)&(q<s.sh)).all(1);out=np.zeros(len(q),bool);i=np.nonzero(ok)[0];c=q[i]//s.c;key=c[:,0]*1000000+c[:,1]*1000+c[:,2]
        for k in np.unique(key):
            j=i[key==k];k=int(k);B=s.get((k//1000000,k//1000%1000,k%1000))
            if B is not None:r=q[j]%s.c;out[j]=(B[r[:,0],r[:,1],r[:,2]>>3]>>(7-(r[:,2]&7)))&1
        return out.reshape(sh)
def world():
    T=lambda p:np.vstack([json.loads(get(p))['transformation_matrix'],[0,0,0,1]])
    Ai=np.linalg.inv(T('transforms/20260411134726-to-20230205180739-r1/fit/transform.json'));B='segments/20260701183124-w010-027/mesh/20260701183124-on-20230205180739-7.91um.tifxyz/'
    X=np.stack([tifffile.imread(io.BytesIO(get(B+a+'.tif'))) for a in 'xyz'],-1).astype(float);bad=X[...,0]<=0;P=(X@Ai[:3,:3].T+Ai[:3,3])/4;P[bad]=np.nan
    c=json.loads(get('representations/umbilicus/20260411134726-umbilicus-20260524235033.json'))['control_points'];U=np.array(sorted([c_['z'],c_['y'],c_['x']] for c_ in c),float)/4
    return P,U
def loops(P,U,zs,turn,nt=64,over=16):
    """per level z the mesh turn number `turn` (0 = innermost) as a closed line with nt nodes, repeated by `over`"""
    out=np.full((len(zs),nt+over,2),np.nan)
    for a,z in enumerate(zs):
        u=np.array([np.interp(z,U[:,0],U[:,2]),np.interp(z,U[:,0],U[:,1])]);d=(P[:-1,:,2]-z)*(P[1:,:,2]-z)<=0;i,c=np.where(d)
        if len(i)<100:continue
        t=(z-P[i,c,2])/(P[i+1,c,2]-P[i,c,2]+1e-9);q=np.full((P.shape[1],2),np.nan);q[c]=P[i,c,:2]+t[:,None]*(P[i+1,c,:2]-P[i,c,:2]);v=np.where(~np.isnan(q[:,0]))[0];q=np.stack([np.interp(np.arange(v[0],v[-1]+1),v,q[v,k]) for k in(0,1)],-1)
        th=np.unwrap(np.arctan2(*(q-u).T[::-1]));w=abs(th-th[-1])/(2*np.pi);m=(w>=turn)&(w<turn+1)
        if m.sum()<10:continue
        L=q[m];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[L,L[:1]],axis=0),axis=1))];L=np.r_[L,L[:1]]
        a0=np.arctan2(*(L[:-1]-u).T[::-1]);k=int(abs(a0).argmin());s0=s[k]            # start at angle 0 so that levels agree
        g=np.sign(np.median(np.diff(np.unwrap(a0))));e=(s0+g*np.arange(nt)/nt*s[-1])%s[-1];R=np.stack([np.interp(e,s,L[:,k_]) for k_ in(0,1)],-1);out[a]=np.r_[R,R[:over]]
    ok=~np.isnan(out[:,0,0])
    for k in np.ndindex(out.shape[1:]):out[:,k[0],k[1]]=np.interp(zs,zs[ok],out[ok,k[0],k[1]])
    return nd.gaussian_filter1d(out,1.0,axis=0)
def main(out,z0,z1,mode='core',lim=1e9):
    P,U=world();M=Mask('representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr');z0,z1=float(z0),float(z1);t0=time.time();zs=np.arange(max(z0-1040,3030),min(z1+1040,17950),20.);u=np.stack([np.interp(zs,U[:,0],U[:,2]),np.interp(zs,U[:,0],U[:,1])],-1)
    turns=[0] if mode=='core' else [int(a) for a in mode.split(',')];T=tarfile.open(out,'w');rec=[];cov=[];n=0
    def add(name,b):i=tarfile.TarInfo(name);i.size=len(b);T.addfile(i,io.BytesIO(b))
    for tn in turns:
        B=loops(P,U,zs,tn);H=104
        for a in [int(np.argmin(abs(zs-zz))) for zz in np.arange(z0,z1,520.)]:                       # rays every 5 mm of height
            for t in range(0,64,8):
                d=u[a]-B[a,t];L=np.linalg.norm(d)
                if mode=='core':s=np.arange(6,L-4)           # from the mapped turn towards the axis
                else:s=np.arange(-4,5.)
                q=np.c_[B[a,t]+s[:,None]*d/max(L,1),np.full(len(s),zs[a])];h=M.at(np.rint(q[:,::-1]).astype(int));l,k=nd.label(h)
                for j in range(1,k+1):
                    w=s[l==j].mean();p=np.r_[B[a,t]+w*d/L,zs[a]];n+=1
                    if cov and min(c.query(p)[0] for c in cov)<7:continue
                    f=w/L;r0=int(np.clip(a-H//2,0,max(0,len(zs)-H)));sl=slice(r0,r0+H);X=np.concatenate([u[sl,None]*f+(1-f)*B[sl],np.repeat(zs[sl,None,None],B.shape[1],1)],-1);x=np.roll(X[:,:64],32-t,1);x=np.concatenate([x[:,-6:],x,x[:,:6]],1)
                    try:Q=geom.followed(M,x,np.ones(x.shape[:2],bool),p[::-1])
                    except Exception as e:print('fail',repr(e)[:100]);continue
                    c2=(8*9.6e-4)**2;G=Q['G'];g=float(G.sum()*c2)
                    C=Q['X'][:-1,:-1][G]
                    if g<.1:continue
                    cov.append(cKDTree(C));id=f'z{int(zs[a]):05d}_t{t:02d}_w{int(w):03d}_n{tn}';b=io.BytesIO();np.savez_compressed(b,X=Q['X'],v=Q['v'],S=Q['S'],G=G);add(id+'.npz',b.getvalue());rec.append(dict(id=id,raw=g,loose=g,strict=float(Q['S'].sum()*c2)))
            print('%5.0fs turn %d z %d seeds %d patches %d loose %.1f strict %.1f cm2'%(time.time()-t0,tn,zs[a],n,len(rec),sum(r['loose'] for r in rec),sum(r['strict'] for r in rec)),flush=True)
    add('rec.jsonl','\n'.join(map(json.dumps,rec)).encode());T.close();np.savez(os.path.dirname(os.path.abspath(__file__))+'/nb_s.npz',ax=U)
if __name__=='__main__':main(*sys.argv[1:])
