
"""coh.py : threads as columns that persist; bars that follow the threads' own direction; weights by persistence"""
import numpy as np,cv2
CH=(0,1,2,3,4)
def seg_mean(w,ya,yb,sh=None):
    """mean over rows [ya,yb) counted from the gap edge upwards. w int8 5xHxW; the edge is the LAST row"""
    H=w.shape[1];q=w[list(CH),H-yb:H-ya].astype('f4')/40;m=(w[2,H-yb:H-ya]!=0)|(w[3,H-yb:H-ya]!=0);n=m.sum(0);return q.sum(1)/np.maximum(n,1)*(n>.35*(yb-ya)),n/(yb-ya)
def hp(b,s=20):return b-cv2.GaussianBlur(b,(0,0),sigmaX=s,sigmaY=1e-3)
def f_plain(w,L=78):return hp(seg_mean(w,0,L)[0]),None
def f_persist(w,L1=52,L2=130):
    a=hp(seg_mean(w,0,L1)[0]);b=hp(seg_mean(w,L1,L2)[0]);b=cv2.GaussianBlur(b,(0,0),sigmaX=1.2,sigmaY=1e-3);p=a*b;return np.sign(a)*np.sqrt(np.clip(p,0,None)),None
def f_lpc(w,L=(26,52,78,130)):
    return np.concatenate([hp(seg_mean(w,0,l)[0]) for l in L]),None
def ncc2(A,B,half,lag,wa=None,p=1.):
    W=A.shape[1];c=W//2;a=A[:,c-half:c+half];w=np.ones(2*half,'f4') if wa is None else wa[c-half:c+half];w=w/w.sum();a=a-(a*w).sum(1,keepdims=True);na=np.sqrt((a*a*w).sum(1))+1e-6;o=[]
    for s in range(-lag,lag+1):
        b=B[:,c-half+s:c+half+s]
        if b.shape[1]<2*half:continue
        b=b-(b*w).sum(1,keepdims=True);o.append((a*b*w).sum(1)/na/(np.sqrt((b*b*w).sum(1))+1e-6))
    return np.array(o)

SH=np.tan(np.deg2rad(np.arange(-7,7.01,.5))).astype('f4')
import numba as nb
@nb.njit(cache=True,fastmath=True)
def _shear(q,m,sh,y0,H,ya,yb):
    """q ch x H x W (edge = last row): mean along lines x + t*sh, t = distance from the edge"""
    C,_,W=q.shape;o=np.zeros((len(sh),C,W),np.float32);n=np.zeros((len(sh),W),np.float32)
    for k in range(len(sh)):
        for t in range(ya,yb):
            y=H-1-t;f=t*sh[k];i0=int(np.floor(f+.5))
            for x in range(W):
                j=x+i0
                if j<0 or j+1>=W:continue
                if m[y,j]==0:continue
                n[k,x]+=1
                for c in range(C):o[k,c,x]+=q[c,y,j]
        for x in range(W):
            if n[k,x]>.35*(yb-ya):
                for c in range(C):o[k,c,x]/=n[k,x]
            else:
                for c in range(C):o[k,c,x]=0
    return o
def sheared(w,parts,sh=SH):
    q=np.stack([cv2.GaussianBlur(w[c].astype('f4')/40,(0,0),sigmaX=1.1,sigmaY=1e-3) for c in CH]);m=((w[2]!=0)|(w[3]!=0)).astype('u1');return [_shear(q,m,sh,0,q.shape[1],a,b) for a,b in parts]
def direction(S,loc=110,prior=3.):
    """S: sh x ch x W bars over the long part -> smooth best shear index per column, and the energy"""
    E=np.stack([cv2.GaussianBlur((hp(s)**2).sum(0)[None],(0,0),sigmaX=loc,sigmaY=1e-3)[0] for s in S]);E=E/np.maximum(E.mean(0),1e-6);return E
def f_dir(w,L1=52,L2=130,loc=110,persist=True,ret=False):
    a,b,l=sheared(w,((0,L1),(L1,L2),(0,L2)));E=direction(l,loc);i=E.argmax(0);c=np.arange(a.shape[2]);A=hp(a[i,:,c].T.copy());B=hp(b[i,:,c].T.copy());B=cv2.GaussianBlur(B,(0,0),sigmaX=1.2,sigmaY=1e-3)
    if not persist:return hp(l[i,:,c].T.copy()),SH[i]
    p=A*B;return np.sign(A)*np.sqrt(np.clip(p,0,None)),SH[i]
