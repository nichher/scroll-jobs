"""f9.py : do papyrus threads in the ordinary 9.36 um scan of PHerc0139 pick the right sheet across real holes? Rules: ../RULES.md
f9.py prep W [W..]          mesh, flattened picture and support of the public prediction, per wrap -> data/w<W>.npz
f9.py find                  holes of all wraps -> data/holes.json
f9.py run dev|test FLIP OUT [NPROC] [CAP]
"""
import sys,os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ.setdefault(k,'1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,json,time,io,tifffile
from scipy.ndimage import label,binary_opening,binary_closing,find_objects
from scipy.spatial import cKDTree
from numcodecs import Blosc
from net import *
import skin,coh
from threads import mask,norm
cv2.setNumThreads(1)
D=os.environ.get('F9DATA') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/data/'
SEG=json.load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/segs.json'))
PRED='PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/'
PX=.03745;U=5;HW=560;DP=140;LAG=26;GMIN=1.5;GMAX=6.;TOL=4;NEAR=5      # sheets are only 12-14 voxels apart (median, w48-w50): 4 voxels = a third of that
DEVW=(48,49,50,51);TESTW=tuple(range(24,40))+(54,55,56,57,58)      # wrap of the hole; its two neighbours are read as well
def rec(w):return [s for s in SEG if s['w']==w and s.get('z9')][0]
def upm(a):
    h,w=a.shape;r=(np.arange(h*U)+.5)/U-.5;c=(np.arange(w*U)+.5)/U-.5;i=np.clip(np.floor(r).astype(int),0,h-2);j=np.clip(np.floor(c).astype(int),0,w-2);u,v=(r-i)[:,None],(c-j)[None]
    return (a[i][:,j]*(1-u)*(1-v)+a[i+1][:,j]*u*(1-v)+a[i][:,j+1]*(1-u)*v+a[i+1][:,j+1]*u*v).astype('f4')
def prep(w):
    f=D+'w%d.npz'%w
    if os.path.exists(f):return
    t=time.time();s=rec(w);X=np.stack([tifffile.imread(io.BytesIO(raw(s['mesh']+a+'.tif'))).astype('f4') for a in 'xyz']);X[:,~(X>0).all(0)]=np.nan
    sh,ch,_,_=s['z9']['2'];V=np.zeros(sh,'u1')
    def one(q):
        i,j=q;b=raw(s['sv'][0]+'2/0/%d/%d'%q)
        if b:
            A=np.frombuffer(b,'u1').reshape(ch);V[:,i*128:(i+1)*128,j*128:(j+1)*128]=A[:,:sh[1]-i*128,:sh[2]-j*128]
    with ThreadPoolExecutor(32) as ex:list(ex.map(one,[(i,j) for i in range(-(-sh[1]//128)) for j in range(-(-sh[2]//128))]))
    assert X.shape[1]*U==sh[1] and X.shape[2]*U==sh[2],(X.shape,sh)
    Y=np.stack([upm(a) for a in X]);S=support(Y);np.savez(f+'.p.npz',X=X,V=V,S=S);os.replace(f+'.p.npz',f);print('w%d'%w,sh,'no prediction %.3f'%((S==0).sum()/(S!=2).sum()),'%.0fs'%(time.time()-t),flush=True)
def support(X):
    """1 = prediction within TOL voxels of the traced sheet along its normal, 0 = none, 2 = no sheet"""
    dr=np.gradient(X,axis=1);dc=np.gradient(X,axis=2);N=np.cross(dr,dc,axis=0);N/=np.linalg.norm(N,axis=0)+1e-9;m=np.isfinite(X).all(0)&np.isfinite(N).all(0);P=X[:,m];n=N[:,m];hit=np.zeros(P.shape[1],bool)
    B=np.clip(np.rint(np.stack([P+n*d for d in range(-TOL,TOL+1)])).astype('i4'),0,None)      # 17 x 3 x N
    key=((B[:,2]//192).astype('i8')*10000+(B[:,1]//192)*100+B[:,0]//192).ravel();o=np.argsort(key,kind='stable');ks=key[o];cut=np.r_[0,np.nonzero(np.diff(ks))[0]+1,len(ks)];n_=P.shape[1]
    def f(i):
        k=int(ks[cut[i]]);b=raw(PRED+'%d/%d/%d'%(k//10000,k//100%100,k%100))
        if not b:return None
        w=o[cut[i]:cut[i+1]];A=np.frombuffer(Blosc().decode(b),'u1').reshape(192,192,192);d,p=w//n_,w%n_;return p[A[B[d,2,p]%192,B[d,1,p]%192,B[d,0,p]%192]>0]
    with ThreadPoolExecutor(32) as ex:
        for r in ex.map(f,range(len(cut)-1)):
            if r is not None:hit[r]=True
    q=np.full(m.shape,2,'u1');q[m]=hit;return q
W_={}
def wrap(w):
    if w not in W_:
        z=np.load(D+'w%d.npz'%w);X=z['X'].astype('f8');ok=np.isfinite(X).all(0);i,j=np.nonzero(ok);W_[w]=dict(X=X,V=z['V'],S=z['S'],I=np.c_[i,j],K=cKDTree(X[:,ok].T))
    return W_[w]
def find(w):
    G=wrap(w);S=G['S'];h=(S==0);h=binary_opening(binary_closing(h,np.ones((3,3))),np.ones((7,7)));lab,n=label(h);L=[];Z=upm(G['X'][2].astype('f4'))
    for i,sl in enumerate(find_objects(lab)):
        y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop;a,b=(y1-y0)*PX,(x1-x0)*PX
        if min(a,b)<.8 or max(a,b)<GMIN:continue
        g=[ax for ax,v in((0,a),(1,b)) if GMIN<=v<=GMAX]
        if not g:continue
        L.append(dict(w=w,y0=y0,y1=y1,x0=x0,x1=x1,area=int((lab[sl]==i+1).sum()),axes=g,z=float(np.nan_to_num(Z[(y0+y1)//2,(x0+x1)//2]))))
    return L
def xyz(X,r,c):
    """r,c in picture pixels -> scan voxels"""
    r=(np.asarray(r)+.5)/U-.5;c=(np.asarray(c)+.5)/U-.5;H,W=X.shape[1:];i=np.floor(r).astype(int);j=np.floor(c).astype(int);bad=(i<0)|(j<0)|(i>=H-1)|(j>=W-1);i=np.clip(i,0,H-2);j=np.clip(j,0,W-2);u,v=r-i,c-j
    P=X[:,i,j]*(1-u)*(1-v)+X[:,i+1,j]*u*(1-v)+X[:,i,j+1]*(1-u)*v+X[:,i+1,j+1]*u*v;P[:,bad]=np.nan;return P
def nearest(G,P):
    """foot of the perpendicular on wrap G: picture pixel r,c and distance; nan at the border of the trace"""
    X=G['X'];s=P.shape[1:];p=P.reshape(3,-1);ok=np.isfinite(p).all(0);r=np.full(p.shape[1],np.nan);c=r.copy();d=r.copy();q=G['K'].query(p[:,ok].T)[1];a,b=G['I'][q].T;H,W=X.shape[1:];a=np.clip(a,1,H-2);b=np.clip(b,1,W-2)
    e1=(X[:,a,b+1]-X[:,a,b-1])/2;e2=(X[:,a+1,b]-X[:,a-1,b])/2;v=p[:,ok]-X[:,a,b];A=(e2*e2).sum(0);B=(e1*e2).sum(0);C=(e1*e1).sum(0);x=(v*e2).sum(0);y=(v*e1).sum(0);D_=A*C-B*B;u=(C*x-B*y)/D_;t=(A*y-B*x)/D_;res=np.linalg.norm(v-u*e2-t*e1,axis=0);g=np.isfinite(u)&(abs(u)<1.5)&(abs(t)<1.5)
    k=np.nonzero(ok)[0][g];r[k]=(a[g]+u[g]+.5)*U-.5;c[k]=(b[g]+t[g]+.5)*U-.5;d[k]=res[g];return r.reshape(s),c.reshape(s),d.reshape(s)
def layers(V,flip):
    n=len(V);z=np.linspace(0,n-1,109);i=np.minimum(z.astype(int),n-2);u=(z-i).astype('f4')[:,None,None];Q=V[i]*(1-u)+V[i+1]*u           # 28 layers of 9.36 um -> 109 of 2.4 um, as in threads2
    if flip:Q=Q[::-1]
    Q=np.ascontiguousarray(Q);s,_=skin.skin(Q);R=s-cv2.GaussianBlur(s,(0,0),20);F=np.stack([np.clip(128+4*R,0,255)]+[np.clip(skin.rel(Q,s,a,b),0,255) for a,b in((-3,2),(-14,-4),(-26,-14),(-40,-26))]).astype('u1');F[:,V.max(0)==0]=0;return F
def strip(G,R,C,flip):
    """R,C: DP x 2HW picture positions, LAST row = the rim. Only these pixels are read; everything is computed on them alone (nothing from inside the hole)"""
    M=(np.nan_to_num(R,nan=-99).astype('f4'),np.nan_to_num(C,nan=-99).astype('f4'));V=np.stack([cv2.remap(v,M[1],M[0],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0) for v in G['V']])
    F=layers(V,flip);m=mask(F)
    if m[-78:].mean()<.5:return None
    w=np.stack([np.clip(np.rint(norm(q,m)*40),-120,120)*(m>0) for q in F]).astype('i1');return [np.nan_to_num(f(w)[0]) for f in(coh.f_persist,lambda q:coh.f_dir(q))]
def grid(h,ax,side,off=0.):
    """positions on the hole's own sheet, rows away from the rim (side -1: above/left, +1: below/right)"""
    q=3;t=np.arange(DP-1,-1,-1)[:,None]*float(side);x=np.arange(-HW,HW)[None]+.5+off
    if ax==0:e=h['y0']-q if side<0 else h['y1']+q;R=e+t+0*x;C=(h['x0']+h['x1'])/2+x+0*t
    else:e=h['x0']-q if side<0 else h['x1']+q;C=e+t+0*x;R=(h['y0']+h['y1'])/2+x+0*t
    return R,C
def onto(G,X,R,C):
    """the same places on a neighbour wrap: perpendicular foot at a coarse grid, then smooth in between"""
    i=np.unique(np.r_[np.arange(0,DP,20),DP-1]);j=np.unique(np.r_[np.arange(0,2*HW,20),2*HW-1]);r,c,d=nearest(G,xyz(X,R[np.ix_(i,j)],C[np.ix_(i,j)]));g=np.isfinite(r)
    m=d[-1,len(j)//4:-len(j)//4];
    if g.mean()<.6 or not np.isfinite(m).mean()>.6:return None,'neighbour does not reach'
    if np.nanmedian(m)<NEAR or np.nanmedian(m)>120:return None,'neighbour too near or too far'
    out=[]
    for a in(r,c):
        a=np.where(g,a,np.nan);b=cv2.resize(np.nan_to_num(a).astype('f4'),(1,1));y=np.interp(np.arange(DP),i,np.arange(len(i)));x=np.interp(np.arange(2*HW),j,np.arange(len(j)));Mx,My=np.meshgrid(x.astype('f4'),y.astype('f4'));out.append(cv2.remap(np.where(g,a,-9999).astype('f4'),Mx,My,cv2.INTER_LINEAR))
    bad=(out[0]<0)|(out[1]<0);out[0][bad]=out[1][bad]=np.nan;return out,'ok'
def broken(S,h,ax,sg):
    """columns of the window where the public prediction does NOT run through from rim to rim"""
    H,W=S.shape;q=3
    if ax==0:a,b,c=h['y0']-q,h['y1']+q,(h['x0']+h['x1'])/2;L=H,W;T=S
    else:a,b,c=h['x0']-q,h['x1']+q,(h['y0']+h['y1'])/2;T=S.T
    x=np.rint(c+np.arange(-HW,HW)+.5).astype(int);o=np.zeros(2*HW,'f4');k=(x>=0)&(x<T.shape[1]);a,b=max(a,0),min(b,T.shape[0]);o[k]=((T[a:b,x[k]]!=1).mean(0)>.25);return o
def curves(A,B,wb):
    r=[]
    for a,b in zip(A,B):r.append(np.stack([coh.ncc2(a,b,520,LAG),coh.ncc2(a,b,260,LAG),coh.ncc2(a,b,520,LAG,wa=wb+1e-6)]))
    return np.stack(r)
def scramble(A,rng):
    n=A[0].shape[1];p=np.exp(2j*np.pi*rng.random(n//2+1));p[0]=1;return [np.fft.irfft(np.fft.rfft(a,axis=1)*p,n,axis=1).astype('f4') for a in A]
q1=lambda a:np.clip(np.rint(np.nan_to_num(a)*127),-127,127).astype('i1')
def rim(S,h,ax):
    if ax==0:st=(S[max(h['y0']-29,0):max(h['y0']-3,1),h['x0']:h['x1']],S[h['y1']+3:h['y1']+29,h['x0']:h['x1']])
    else:st=(S[h['y0']:h['y1'],max(h['x0']-29,0):max(h['x0']-3,1)],S[h['y0']:h['y1'],h['x1']+3:h['x1']+29])
    return min((q==1).mean() if q.size else 0 for q in st)
def hole(h,flip):
    """all crossings of one hole: list of records + curves"""
    w=h['w'];G=wrap(w);X=G['X'];N={-1:wrap(w-1),1:wrap(w+1)};rows=[];cur={}
    for ax in h['axes']:
        gap=((h['y1']-h['y0']) if ax==0 else (h['x1']-h['x0']))*PX;base=dict(ax=ax,gap=round(gap,2),width=round(((h['x1']-h['x0']) if ax==0 else (h['y1']-h['y0']))*PX,2))
        if h['area']>0 and rim(G['S'],h,ax)<.5:rows.append(dict(base,sg=0,why='rim without prediction'));continue
        rng=np.random.default_rng([w,h['y0'],h['x0'],ax]);wb=broken(G['S'],h,ax,1);nb=float(wb[HW-520:HW+520].sum()*PX)
        for sg in(1,-1):
            r=dict(base,sg=sg,broken=round(nb,1));rows.append(r);R,C=grid(h,ax,-sg);A=strip(G,R,C,flip)
            if A is None:r['why']='near side empty';continue
            off=rng.uniform(-13,13);R,C=grid(h,ax,sg,off);B={};why='ok'
            for d in(-1,0,1):
                if d:
                    q,why=onto(N[d],X,R,C)
                    if q is None:break
                    s=strip(N[d],q[0],q[1],flip)
                else:s=strip(G,R,C,flip)
                if s is None:why='far side empty';break
                B[d]=s
            r['why']=why
            if why!='ok':continue
            # controls on the near side: mirrored; phases scrambled; taken from another place of the SAME sheet, 12-20 mm along the rim
            Z=dict(c=A,m=[f[:,::-1] for f in A],p=scramble(A,rng))
            for s in rng.permutation([-1,1]):
                R2,C2=grid(h,ax,-sg,s*rng.uniform(320,530));e=strip(G,R2,C2,flip)
                if e is not None:Z['e']=e;break
            for k,a in Z.items():cur[f'{k}{len(rows)-1}']=q1(np.stack([curves(a,B[d],wb if k in'cp' else (wb[::-1] if k=='m' else wb)) for d in(-1,0,1)]))
    return rows,cur
def _job(a):
    h,flip=a;t=time.time()
    try:r,c=hole(h,flip)
    except Exception as e:r,c=[dict(why='ERROR '+repr(e)[:200])],{}
    return h,r,c,time.time()-t
def places(ws,cap,ctl):
    H=json.load(open(D+'holes.json'));o=[]
    for w in ws:
        L=[h for h in H if h['w']==w];rng=np.random.default_rng(1000+w);L=[L[i] for i in rng.permutation(len(L))][:cap];S=wrap(w)['S'];o+=[dict(h,kind='hole') for h in L]
        for h in L[::ctl]:      # intact places with the box of a hole
            dy,dx=h['y1']-h['y0'],h['x1']-h['x0']
            for _ in range(200):
                y,x=int(rng.integers(30,S.shape[0]-dy-30)),int(rng.integers(30,S.shape[1]-dx-30))
                if (S[y-29:y+dy+29,x-29:x+dx+29]==1).mean()>.97:o.append(dict(h,kind='intact',y0=y,y1=y+dy,x0=x,x1=x+dx,area=0));break
    return o
def main():
    c=sys.argv[1]
    if c=='prep':[prep(int(w)) for w in sys.argv[2:]]
    if c=='find':
        o=[]
        for w in sorted(DEVW+TESTW):L=find(w);o+=L;print(w,len(L),flush=True);W_.clear()
        json.dump(o,open(D+'holes.json','w'))
    if c=='run':
        ws=DEVW if sys.argv[2]=='dev' else TESTW;flip=int(sys.argv[3]);out=sys.argv[4];n=int(sys.argv[5]) if len(sys.argv)>5 else 2;cap=int(sys.argv[6]) if len(sys.argv)>6 else 80
        import multiprocessing as mp
        for w in sorted({a+d for a in ws for d in(-1,0,1)}):wrap(w)
        J=places(ws,cap,4);print('places',len(J),flush=True);res=[];cur={};t=time.time()
        with mp.get_context('fork').Pool(n) as p:
            for i,(h,r,c,dt) in enumerate(p.imap(_job,[(h,flip) for h in J],chunksize=1)):
                res.append(dict(h,rows=r));cur.update({f'{i}_{k}':v for k,v in c.items()})
                if i%25==0:print(i,h['w'],[q.get('why') for q in r],'%.1fs, all %.0fs'%(dt,time.time()-t),flush=True)
        json.dump(res,open(out+'.json','w'));np.savez_compressed(out+'.npz',**cur);print('DONE',len(res),'%.0fs'%(time.time()-t))
if __name__=='__main__':main()
