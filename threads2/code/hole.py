"""hole.py SEG z0 z1 OUT [max_holes] [seconds] : real holes of the published surface prediction (m7) on one hand-made sheet, z0..z1.
For every hole: do the threads of the papyrus pick the right sheet (-1/0/+1) on the far rim? Rules: ../RULES.md
Writes OUT/<piece>.json (one record per crossing) and OUT/<piece>.npz (correlation curves)."""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,json,time,io,zipfile,tifffile
from scipy.ndimage import label,binary_opening,binary_closing,find_objects
from scipy.spatial import cKDTree
from numcodecs import Blosc,get_codec
from net import *
import geo,skin,coh
from geo import angle
from threads import mask,norm
from waves import prep
T0=time.time();PX=.0384;U=5;HW=560;DP=140;NN=57;TIE=4;D=geo.D
JUL=[s.split('/')[-2] for s in json.load(open(D+'segs.json'))][:7]
P7='PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0/'
MESH={}
def seg(n):
    if n not in MESH:
        d=D+'seg/'+n+'/';os.makedirs(d,exist_ok=True)
        for a in 'xyz':
            if not os.path.exists(d+a+'.tif'):
                b=raw(f"PHercParis4/segments/{n}/mesh/{n.split('-')[0]}-on-20230205180739-7.91um.tifxyz/{a}.tif");assert b,n;open(d+a+'.tif','wb').write(b)
        MESH[n]=[q.astype('f8') for q in geo.seg(n)]
    return MESH[n]
VOL={}
def meta(s):
    if s not in VOL:
        v=f'PHercParis4/segments/{s}/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/4/';m=json.loads(raw(v+'.zarray'));VOL[s]=(v,m)
    return VOL[s]
def crop(s,r0,r1,c0,c1):
    v,m=meta(s);sh,c=m['shape'],m['chunks'];sep=m.get('dimension_separator','.');cd=get_codec(m['compressor']) if m['compressor'] else None;O=np.zeros((sh[0],r1-r0,c1-c0),m['dtype'])
    def one(q):
        l,i,j=q;d=raw(v+sep.join(map(str,q)))
        if not d:return
        A=np.frombuffer(cd.decode(d) if cd else d,m['dtype']).reshape(c);a,b=max(i*c[1],r0),min((i+1)*c[1],r1);e,f=max(j*c[2],c0),min((j+1)*c[2],c1);n=min(c[0],sh[0]-l*c[0]);O[l*c[0]:l*c[0]+n,a-r0:b-r0,e-c0:f-c0]=A[:n,a-i*c[1]:b-i*c[1],e-j*c[2]:f-j*c[2]]
    J=[(l,i,j) for l in range(-(-sh[0]//c[0])) for i in range(r0//c[1],-(-r1//c[1])) for j in range(c0//c[2],-(-c1//c[2]))]
    with ThreadPoolExecutor(32) as ex:list(ex.map(one,J))
    return (O>>8).astype('u1') if O.dtype=='u2' else O
def layers(V):
    s,_=skin.skin(V);R=s-cv2.GaussianBlur(s,(0,0),20);F=np.stack([np.clip(128+4*R,0,255)]+[np.clip(skin.rel(V,s,u,v),0,255) for u,v in((-3,2),(-14,-4),(-26,-14),(-40,-26))]).astype('u1');F[:,V.max(0)==0]=0;return F
def window(s,R,C,ax,sg,exact):
    """R,C: level-4 pixel positions of the NN edge nodes; rows of the result run away from the edge (ax 0: along rows, 1: along columns; sg = sign); edge = LAST row"""
    sh=meta(s)[1]['shape'];x=np.linspace(0,NN-1,2*HW);R=np.interp(x,np.arange(NN),R);C=np.interp(x,np.arange(NN),C);t=np.arange(DP-1,-1,-1)[:,None]*sg
    Y=(R[None]+(t if ax==0 else 0*t)).astype('f4');X=(C[None]+(t if ax==1 else 0*t)).astype('f4');g=50;b=[Y.min()-g,Y.max()+g+1,X.min()-g,X.max()+g+1]
    if exact:   # nothing from beyond the edge may be read
        e=(R if ax==0 else C);i=ax*2+(0 if sg>0 else 1);b[i]=e.min() if sg>0 else e.max()+1
    r0,r1,c0,c1=[int(np.floor(q)) for q in b];r0,c0=max(r0,0),max(c0,0);r1,c1=min(r1,sh[1]),min(c1,sh[2])
    if r1-r0<40 or c1-c0<40 or Y.min()<-3 or X.min()<-3 or Y.max()>sh[1]+2 or X.max()>sh[2]+2:return None
    F=layers(crop(s,r0,r1,c0,c1));w=np.stack([cv2.remap(f,X-c0,Y-r0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0) for f in F]);m=mask(w)
    if m[-78:].mean()<.5:return None
    return np.stack([np.clip(np.rint(norm(q,m)*40),-120,120)*(m>0) for q in w]).astype('i1')
class July:
    """the team's July meshes with one continuous turn number"""
    def __init__(s,z0,z1):
        s.g=[];P=[];K=[];I=[]
        for u,n in enumerate(JUL):
            x,y,z=seg(n);T=prep(np.zeros(x.shape,'f4'),x,y,z)['T'].astype('f8');th=angle(x,y,z)[0]/2/np.pi;w0=int(n[-7:-4]);ok=np.isfinite(z)&(z>z0-3200)&(z<z1+3200);d=(T-th)[ok];f=np.angle(np.exp(2j*np.pi*d[::7]).mean())/2/np.pi;T=T-f;k=np.nanmin(np.where(np.isfinite(z)&(abs(z-(z0+z1)/2)<30),T,np.nan));T=T+np.rint(w0-k);i,j=np.nonzero(ok);s.g.append((n,x,y,z,T));P.append(np.c_[x[ok],y[ok],z[ok]]);K.append(np.c_[T[ok]*250,z[ok]/20]);I.append(np.c_[np.full(len(i),u),i,j])
        s.P=cKDTree(np.concatenate(P));s.K=cKDTree(np.concatenate(K));s.I=np.concatenate(I)
    def loc(s,p,tol=5):
        d,q=s.P.query(p)
        if d>13:return None
        u,a,b=s.I[q];n,*X,T=s.g[u];H,W=T.shape
        if not(0<a<H-1 and 0<b<W-1):return None
        p0=np.array([v[a,b] for v in X]);e1=np.array([v[a,b+1]-v[a,b-1] for v in X])/2;e2=np.array([v[a+1,b]-v[a-1,b] for v in X])/2;N=np.cross(e1,e2)
        if not np.isfinite(N).all():return None
        N/=np.linalg.norm(N)+1e-9;v=p-p0
        if abs(v@N)>tol:return None
        r=np.linalg.lstsq(np.stack([e2,e1],1),v,rcond=None)[0];Tt=T[a,b]+r[0]*(T[a+1,b]-T[a-1,b])/2+r[1]*(T[a,b+1]-T[a,b-1])/2;return u,a+r[0],b+r[1],Tt
    def turn(s,T,z):
        d,q=s.K.query([T*250,z/20])
        if d>3:return None
        u,a,b=s.I[q];n,X,Y,Z,TT=s.g[u];H,W=TT.shape
        if not(0<a<H-1 and 0<b<W-1):return None
        A=np.array([[TT[a+1,b]-TT[a-1,b],TT[a,b+1]-TT[a,b-1]],[Z[a+1,b]-Z[a-1,b],Z[a,b+1]-Z[a,b-1]]])/2
        if not np.isfinite(A).all() or abs(np.linalg.det(A))<1e-6:return None
        r=np.linalg.solve(A,[T-TT[a,b],z-Z[a,b]])
        return (u,a+np.clip(r[0],-2,2),b+np.clip(r[1],-2,2),T)
def hand_xyz(X,r,c):
    i,j=int(np.floor(r)),int(np.floor(c));H,W=X[0].shape
    if i<0 or j<0 or i>=H-1 or j>=W-1:return None
    u,v=r-i,c-j;q=np.array([a[i,j]*(1-u)*(1-v)+a[i+1,j]*u*(1-v)+a[i,j+1]*(1-u)*v+a[i+1,j+1]*u*v for a in X]);return q if np.isfinite(q).all() else None
def tie(J,X,sh4,R,C,ax,sg):
    """edge nodes on the hand sheet -> the same places on the July sheets -1/0/+1. returns {d:(seg,R4,C4,sign)} or None"""
    H,W=X[0].shape;fr,fc=sh4[1]/H,sh4[2]/W;k=np.arange(0,NN,TIE);L=[]
    for i in k:
        p=hand_xyz(X,(R[i]+.5)/fr-.5,(C[i]+.5)/fc-.5);L.append((None,None) if p is None else (J.loc(p),p))
    ok=np.array([q[0] is not None for q in L]);m=len(k)//2
    if ok.mean()<.7 or ok[m-1:m+2].sum()<2:return None,'no truth'
    i=k[m];p2=hand_xyz(X,(R[i]+(30*sg if ax==0 else 0)+.5)/fr-.5,(C[i]+(30*sg if ax==1 else 0)+.5)/fc-.5);q2=None if p2 is None else J.loc(p2,9)
    if q2 is None:return None,'no truth'
    out={}
    for d in(-1,0,1):
        Q=[(j,q[0] if d==0 else J.turn(q[0][3]+d,q[1][2])) for j,q in zip(k,L) if q[0] is not None];Q=[(j,q) for j,q in Q if q is not None]
        if len(Q)<.6*len(k):return None,'no neighbour'
        us=[q[0] for _,q in Q];u=max(set(us),key=us.count);Q=[(j,q) for j,q in Q if q[0]==u]
        if len(Q)<.6*len(k):return None,'mesh change'
        jj=np.array([j for j,_ in Q],float);rc=[]
        for a in(1,2):
            v=np.array([q[a] for _,q in Q]);sl=np.median(np.diff(v)/np.diff(jj));e=v-sl*jj;g=abs(e-np.median(e))<25
            if g.mean()<.7:return None,'tie not smooth'
            x=np.arange(NN,dtype=float);w=np.interp(x,jj[g],v[g]);w=np.where(x<jj[g][0],v[g][0]+sl*(x-jj[g][0]),np.where(x>jj[g][-1],v[g][-1]+sl*(x-jj[g][-1]),w));rc.append(w)
        n=J.g[u][0];h=J.g[u][4].shape;s4=meta(n)[1]['shape'];f1,f2=s4[1]/h[0],s4[2]/h[1];near=min(L[m-1:m+2],key=lambda q:q[0] is None)[0];sgn=np.sign(q2[1+ax]-near[1+ax]) if q2[0]==near[0] else sg
        out[d]=(n,(rc[0]+.5)*f1-.5,(rc[1]+.5)*f2-.5,int(sgn) or sg)
    return out,'ok'
FEATS=(coh.f_persist,lambda w:coh.f_dir(w));HALF=(520,260,130);LAG=26
def curves(A,B):
    """features x halves x lags x layers"""
    return np.stack([np.stack([coh.ncc2(a,b,h,LAG) for h in HALF]) for a,b in zip(A,B)])
q1=lambda a:np.clip(np.rint(np.nan_to_num(a)*127),-127,127).astype('i1')
def feats(w):return [np.nan_to_num(f(w)[0]) for f in FEATS]
def upm(a):
    h,w=a.shape;r=np.arange((h-1)*U)/U;c=np.arange((w-1)*U)/U;i,j=r.astype(int),c.astype(int);u,v=(r-i)[:,None],(c-j)[None];return a[i][:,j]*(1-u)*(1-v)+a[i+1][:,j]*u*(1-v)+a[i][:,j+1]*(1-u)*v+a[i+1][:,j+1]*u*v
def support(X):
    """1 = prediction within 8 voxels (77 um, under half a sheet spacing) of the traced sheet, 0 = none = a real hole, not a trace that strays, 2 = no sheet; grid = mesh x5"""
    dr=np.gradient(X,axis=1);dc=np.gradient(X,axis=2);N=np.cross(dr,dc,axis=0);N/=np.linalg.norm(N,axis=0)+1e-9;m=np.isfinite(X).all(0)&np.isfinite(N).all(0);P=X[:,m];n=N[:,m];hit=np.zeros(P.shape[1],bool)
    for d in(-8,-6,-4,-2,0,2,4,6,8):
        Q=np.clip(np.rint(P+n*d).astype('i4'),0,None);B=Q//192;key=B[2].astype('i8')*10000+B[1]*100+B[0];o=np.argsort(key,kind='stable');ks=key[o];cut=np.r_[0,np.nonzero(np.diff(ks))[0]+1,len(ks)]
        def f(i):
            k=int(ks[cut[i]]);w=o[cut[i]:cut[i+1]];fn=(k//10000,k//100%100,k%100)
            b=BL.get(fn)
            if b is None:b=raw(P7+'%d/%d/%d'%fn);BL[fn]=b
            if not b:return
            A=np.frombuffer(Blosc().decode(b),'u1').reshape(192,192,192);q=Q[:,w]%192;hit[w]|=A[q[2],q[1],q[0]]>0
        with ThreadPoolExecutor(8) as ex:list(ex.map(f,range(len(cut)-1)))
    o=np.full(m.shape,2,'u1');o[m]=hit;return o
BL={}
def find(s,z0,z1):
    x,y,z=seg(s);k=np.isfinite(z)&(z>z0-700)&(z<z1+700)
    if not (np.isfinite(z)&(z>z0)&(z<z1)).any():return None
    r=np.nonzero(k.any(1))[0];a,b=r[0],r[-1]+1;X=np.stack([upm(np.where(k,q,np.nan)[a:b]) for q in(x,y,z)]);S=support(X);h=(S==0);h=binary_opening(binary_closing(h,np.ones((3,3))),np.ones((7,7)));lab,n=label(h);L=[]
    for i,sl in enumerate(find_objects(lab)):
        y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop;zc=X[2][(y0+y1)//2,(x0+x1)//2]
        if min(y1-y0,x1-x0)<21 or not np.isfinite(zc) or not z0<=zc<z1:continue     # >= .8 mm both ways, centre in this piece
        L.append(dict(y0=y0,y1=y1,x0=x0,x1=x1,area=int((lab[sl]==i+1).sum())))
    print(s,z0,z1,'sheet px',int((S!=2).sum()),'without prediction %.3f'%((S==0).sum()/max((S!=2).sum(),1)),'holes',len(L),'%.0fs'%(time.time()-T0),flush=True);return S,L,a,X
def crossing(J,s,a,S,h,ax,sg):
    """A = hand sheet on side -sg, B = July sheets on side sg of the hole; edges = box of the hole + .1 mm"""
    X=seg(s);H,W=X[0].shape;sh4=meta(s)[1]['shape'];fr,fc=sh4[1]/H/U,sh4[2]/W/U;q=3
    y0,y1,x0,x1=[(h[k]+(-q if k[1]=='0' else q))*f for k,f in(('y0',fr),('y1',fr),('x0',fc),('x1',fc))];y0+=a*U*fr;y1+=a*U*fr;yc,xc=(y0+y1)/2,(x0+x1)/2;o=np.linspace(-HW,HW,NN)
    # rim: prediction present on >= 50 % of a 1 mm strip along the box on both sides
    if ax==0:st=(S[max(h['y0']-29,0):max(h['y0']-3,1),h['x0']:h['x1']],S[h['y1']+3:h['y1']+29,h['x0']:h['x1']]);ea,eb=(y0,y1) if sg>0 else (y1,y0);Ra,Ca,Rb,Cb=np.full(NN,ea),xc+o,np.full(NN,eb),xc+o
    else:st=(S[h['y0']:h['y1'],max(h['x0']-29,0):max(h['x0']-3,1)],S[h['y0']:h['y1'],h['x1']+3:h['x1']+29]);ea,eb=(x0,x1) if sg>0 else (x1,x0);Ra,Ca,Rb,Cb=yc+o,np.full(NN,ea),yc+o,np.full(NN,eb)
    if h['area']>0 and min((q==1).mean() if q.size else 0 for q in st)<.5:return None,'rim without prediction'
    B,why=tie(J,X,sh4,Rb,Cb,ax,sg)
    if B is None:return None,why
    wa=window(s,Ra,Ca,ax,-sg,True)
    if wa is None:return None,'no window A'
    rng=np.random.default_rng(int(y0*7+x0*13+ax*3+sg));off=rng.uniform(-13,13);fa=feats(wa);C=[]
    for d in(-1,0,1):
        n,R,Cc,sgn=B[d]
        if ax==0:Cc=Cc+off
        else:R=R+off
        w=window(n,R,Cc,ax,sgn,False)
        if w is None:return None,'no window B'
        fb=feats(w);C.append((curves(fa,fb),curves([f[:,::-1] for f in fa],fb)))
    return (np.stack([c[0] for c in C]),np.stack([c[1] for c in C])),'ok'
def fol_load(z0,z1):
    fs=[(8320,9088),(9984,10752),(13824,14592),(15232,16000)];o=[q for q in fs if q[0]<z1 and q[1]>z0]
    if not o:return None
    b=get('https://raw.githubusercontent.com/saksham-loonker/SpiraFolia/main/outputs/foliation-0.5.0-PHercParis4-z%d-%d.zip'%o[0]);
    if not b:print('no foliation file');return None
    Z=zipfile.ZipFile(io.BytesIO(b));P=[];N=[]
    for n in Z.namelist():
        m=re.search(r'/w(\d+)_\d+/x\.tif$',n)
        if not m:continue
        a=[tifffile.imread(io.BytesIO(Z.read(n[:-5]+k+'.tif'))).astype('f4') for k in 'xyz'];ok=(a[0]>0)&(a[2]>0)
        for u in(0,.5):
            for v in(0,.5):
                f=lambda g:g[:-1,:-1]*(1-u)*(1-v)+g[1:,:-1]*u*(1-v)+g[:-1,1:]*(1-u)*v+g[1:,1:]*u*v
                k=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:];P.append(np.stack([f(q)[k] for q in a],1));N.append(np.full(int(k.sum()),int(m[1])))
    print('foliation points',sum(map(len,P)),flush=True);return cKDTree(np.concatenate(P)),np.concatenate(N),o[0]
def fol_pick(F,X,h,ax,sg):
    """foliation's sheet at the two rims and in the hole: turn at the far rim minus turn at the near rim; nan = no surface within 5 voxels"""
    if F is None:return None
    yc,xc=(h['y0']+h['y1'])//2,(h['x0']+h['x1'])//2;H,W=X[0].shape
    def at(y,x):
        ps=[X[:,min(max(y+i,0),H-1),min(max(x+j,0),W-1)] for i in(-8,0,8) for j in(-8,0,8)];ps=np.array([p for p in ps if np.isfinite(p).all() and F[2][0]<=p[2]<=F[2][1]])
        if len(ps)<5:return None
        d,i=F[0].query(ps,distance_upper_bound=5);k=np.isfinite(d)
        if k.sum()<3:return None
        u,c=np.unique(F[1][i[k]],return_counts=True);return int(u[c.argmax()])
    n,f=((h['y0']-10,xc),(h['y1']+10,xc)) if ax==0 else ((yc,h['x0']-10),(yc,h['x1']+10))
    if sg<0:n,f=f,n
    a,b,c=at(*n),at(*f),at(yc,xc);p=X[:,yc,xc];d=None
    if np.isfinite(p).all() and F[2][0]<=p[2]<=F[2][1]:d=float(F[0].query(p)[0])
    return dict(near=a,far=b,mid=c,mid_dist=d)
def main():
    s,z0,z1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];mx=int(sys.argv[5]) if len(sys.argv)>5 else 40;lim=float(sys.argv[6]) if len(sys.argv)>6 else 2700
    os.makedirs(out,exist_ok=True);name=f'{s}_{z0}';fj,fn=f'{out}/{name}.json',f'{out}/{name}.npz';rec=json.load(open(fj)) if os.path.exists(fj) else dict(seg=s,z0=z0,z1=z1,rows=[],done=False);cur=dict(np.load(fn)) if os.path.exists(fn) else {}
    def save():
        json.dump(rec,open(fj+'.p','w'));os.replace(fj+'.p',fj);np.savez_compressed(fn+'.p.npz',**cur);os.replace(fn+'.p.npz',fn)
    if rec['done']:return
    G=find(s,z0,z1)
    if G is None:rec.update(done=True,note='sheet not at this height');save();return
    S,L,a,X=G;BL.clear();rng=np.random.default_rng(z0+int(s[-6:]));o=rng.permutation(len(L));L=[L[i] for i in o];rec['holes']=len(L);J=July(z0,z1);F=fol_load(z0,z1);print('July ready %.0fs'%(time.time()-T0),flush=True)
    # control places: intact sheet, box of the size of a hole, one for every third hole
    H,W=S.shape;zz=X[2];Q=[('hole',h) for h in L[:mx]]
    for i,h in enumerate(L[:mx:3]):
        for _ in range(200):
            dy,dx=h['y1']-h['y0'],h['x1']-h['x0'];y,x=rng.integers(30,max(H-dy-30,31)),rng.integers(30,max(W-dx-30,31));q=S[y-29:y+dy+29,x-29:x+dx+29]
            if q.size and (q==1).mean()>.97 and np.isfinite(zz[y+dy//2,x+dx//2]) and z0<=zz[y+dy//2,x+dx//2]<z1:Q.insert(min(4*i+3,len(Q)),('control',dict(y0=int(y),y1=int(y+dy),x0=int(x),x1=int(x+dx),area=0)));break
    have={(r['kind'],r['y0'],r['x0'],r['ax'],r['sg']) for r in rec['rows']}
    for kind,h in Q:
        for ax in(0,1):
            gap=((h['y1']-h['y0']) if ax==0 else (h['x1']-h['x0']))*PX
            for sg in(1,-1):
                if (kind,h['y0'],h['x0'],ax,sg) in have:continue
                if time.time()-T0>lim:save();print('time is up',len(rec['rows']));return
                r=dict(kind=kind,ax=ax,sg=sg,gap=round(gap,2),width=round(((h['x1']-h['x0']) if ax==0 else (h['y1']-h['y0']))*PX,2),z=round(float(zz[(h['y0']+h['y1'])//2,(h['x0']+h['x1'])//2])),**{k:int(v) for k,v in h.items()})
                if gap>6:C,why=None,'gap > 6 mm'
                else:
                    try:C,why=crossing(J,s,a,S,h,ax,sg)
                    except RuntimeError as e:print('net',e);continue
                r['why']=why;r['fol']=fol_pick(F,X,h,ax,sg)
                if C is not None:k=str(len(rec['rows']));cur['c'+k]=q1(C[0]);cur['m'+k]=q1(C[1][:,:,:2].mean((1,2)));r['quick']=[round(float(np.nanmax(np.nanmean(C[0][d][:,:2].astype('f4'),axis=(0,1,3)))),3) for d in range(3)]
                rec['rows'].append(r);print(r,'%.0fs'%(time.time()-T0),flush=True)
        save()
    rec['done']=True;save();print('DONE',len(rec['rows']),'%.0fs'%(time.time()-T0))
if __name__=='__main__':main()
