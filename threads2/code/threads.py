
"""threads.py : single-thread tracking on flattened CT layers. px 38.4 um. Vertical threads; horizontal = same on the transposed picture."""
import numpy as np,cv2,numba as nb,os,json,sys
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
PX=.0384
ANG=np.arange(-12,12.1,3)          # degrees off the vertical
def kernels(sx=1.6,ly=9):
    r=int(3*ly*.75);y,x=np.mgrid[-r:r+1,-r:r+1].astype('f4');K=[]
    for a in np.deg2rad(ANG):
        u=x*np.cos(a)-y*np.sin(a);v=x*np.sin(a)+y*np.cos(a)
        k=(1-u*u/sx**2)*np.exp(-u*u/2/sx**2-v*v/2/ly**2);k-=k.mean();K.append((k/np.sqrt((k*k).sum())).astype('f4'))
    return K
KS=kernels()
def norm(k,m,s=20):
    k=k.astype('f4');M=np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3);d=(k-cv2.GaussianBlur(k*m,(0,0),s)/M)*m;v=np.sqrt(cv2.GaussianBlur(d*d,(0,0),s*2)/np.maximum(cv2.GaussianBlur(m,(0,0),s*2),1e-3));return np.clip(d/np.maximum(v,2),-3,3)
def mask(O):return cv2.erode((O[1:].max(0)>25).astype('u1'),np.ones((3,3),'u1')).astype('f4')
def ridge(k):
    R=np.stack([cv2.filter2D(k,cv2.CV_32F,q,borderType=cv2.BORDER_REFLECT) for q in KS]);i=R.argmax(0);return np.take_along_axis(R,i[None],0)[0],np.tan(np.deg2rad(ANG))[i].astype('f4')
def loadF(s,tag,sc='2.4'):
    d=HERE+f'data/f_{s}_{tag}_{sc}/';a,b,sh,so=json.load(open(d+'meta.json'));O=np.zeros((5,b-a,sh[2]),'u1')
    for f in os.listdir(d):
        if f.endswith('.npy') and not f.endswith('.t.npy'):
            q=np.load(d+f);c=int(f[:-4])
            if q.shape[1]>1:O[:,:,c:c+q.shape[2]]=q
    return O,a,sh
@nb.njit(cache=True,fastmath=True)
def track(R,A,y0,x0,dy,n,st=4,gate=3.,sm=.8,qs=.012,thr=1.2,miss=5):
    """follow one ridge from (y0,x0), n steps of st rows in direction dy. state x, slope (px per row). returns xs (nan beyond the end), strength"""
    X=np.full(n,np.nan,np.float32);S=np.zeros(n,np.float32);x=x0;s=A[y0,int(x0)]*dy;P00=.5;P01=0.;P11=.01;H,W=R.shape;ms=0
    for i in range(n):
        y=y0+dy*st*i
        if y<0 or y>=H:break
        if i>0:
            x+=s*st;P00+=2*st*P01+st*st*P11;P01+=st*P11;P11+=qs*qs;P00+=.02
        g=min(gate,1.5+2*np.sqrt(P00));lo=int(np.ceil(x-g));hi=int(np.floor(x+g))
        if lo<2 or hi>W-3:break
        b=-1e9;j=-1
        for k in range(lo,hi+1):
            if R[y,k]>=R[y,k-1] and R[y,k]>=R[y,k+1]:
                v=R[y,k]-.5*(k-x)**2/(P00+sm*sm)
                if v>b:b=v;j=k
        if j>=0 and R[y,j]>thr:
            d=R[y,j-1]-2*R[y,j]+R[y,j+1];z=j+(.5*(R[y,j-1]-R[y,j+1])/d if d<0 else 0.);e=z-x;V=P00+sm*sm;k0=P00/V;k1=P01/V;x+=k0*e;s+=k1*e;P11-=k1*P01;P01*=1-k0;P00*=1-k0;ms=0;S[i]=R[y,j]
            # direction reading of the filter as a weak second measurement
            e=A[y,j]*dy-s;V=P11+.05**2;k1=P11/V;k0=P01/V;x+=k0*e;s+=k1*e;P00-=k0*P01;P01*=1-k1;P11*=1-k1
        else:
            ms+=1
            if ms>miss:
                X[max(i-miss,0):]=np.nan;break
        X[i]=x
    return X,S
def peaks(r,thr):
    j=np.nonzero((r[1:-1]>r[:-2])&(r[1:-1]>=r[2:])&(r[1:-1]>thr))[0]+1;return j

def predtest(O,m,k,KS_,smin,gaps=(1,3,5),gate=3.,qs=.012,sm=.8):
    global KS
    KS=KS_;R,A=ridge(k);R[m<.5]=0;yc=k.shape[0]//2;out=[]
    for gap in gaps:
        g=int(gap/PX/2);mu=m[:yc-g].copy();ku=k[:yc-g];Ru,Au=ridge(ku);Ru[mu<.5]=0;e=Ru.shape[0]-1;n=(yc-g)//4
        for j in peaks(Ru[e-1],2.):
            Xu,Su=track(Ru,Au,e-1,float(j),-1,n,4,gate,sm,qs);L_=np.isfinite(Xu).sum()
            if L_<26:continue
            Xd,Sd=track(R,A,e-1,float(j),1,int(2*g/4)+14,4,gate,sm,qs)
            if not np.isfinite(Xd).all():continue
            i=int(round(2*g/4));t=np.arange(L_)*4.;q=t<=104;c=np.polyfit(t[q],Xu[:L_][q],1)
            out.append((gap,L_*4*PX,Su[:26].mean(),Sd.min(),Xd[i]-j,Xd[i]-np.polyval(c,-i*4),j))
    return np.array(out)
