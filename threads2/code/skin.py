
"""skin.py : the papyrus skin near the mesh, found per pixel; layers read relative to it"""
import numpy as np,cv2,numba as nb
@nb.njit(parallel=True,fastmath=True,cache=True)
def _path(C,S,dy,dx,l1,l2):
    # C,S: H W L ; costs float32; one direction of semi-global matching
    H,W,L=C.shape
    if dy==0:
        for y in nb.prange(H):
            p=np.zeros(L,np.float32);q=np.zeros(L,np.float32)
            for i in range(W):
                x=i if dx>0 else W-1-i
                m=p.min()
                for l in range(L):
                    b=p[l]
                    for k in range(1,4):
                        c=l1*k
                        if l>=k and p[l-k]+c<b:b=p[l-k]+c
                        if l+k<L and p[l+k]+c<b:b=p[l+k]+c
                    if m+l2<b:b=m+l2
                    q[l]=C[y,x,l]+b-m
                for l in range(L):S[y,x,l]+=q[l];p[l]=q[l]
    else:
        for x in nb.prange(W):
            p=np.zeros(L,np.float32);q=np.zeros(L,np.float32)
            for i in range(H):
                y=i if dy>0 else H-1-i
                m=p.min()
                for l in range(L):
                    b=p[l]
                    for k in range(1,4):
                        c=l1*k
                        if l>=k and p[l-k]+c<b:b=p[l-k]+c
                        if l+k<L and p[l+k]+c<b:b=p[l+k]+c
                    if m+l2<b:b=m+l2
                    q[l]=C[y,x,l]+b-m
                for l in range(L):S[y,x,l]+=q[l];p[l]=q[l]
def skin(V,z0=56,sd=16,lo=16,hi=96,l1=4.,l2=60.):
    """V depth x H x W (0..255). returns depth of the skin (bright line whose far side is darker), quality"""
    c=np.concatenate([np.zeros((1,)+V.shape[1:],'f4'),np.cumsum(V.astype('f4'),0)],0);z=np.arange(lo,hi)
    mean=lambda a,b:(c[np.clip(z+b,0,len(V))]-c[np.clip(z+a,0,len(V))])/(b-a)
    line=mean(-2,3);g=line-mean(5,13);e=.6*g+.4*line-20*((z-z0)/sd)[:,None,None]**2/2     # edge towards the gap + brightness + near the mesh
    C=np.ascontiguousarray(np.moveaxis(-e,0,2)).astype('f4');S=np.zeros_like(C)
    for d in((0,1),(0,-1),(1,0),(-1,0)):_path(C,S,d[0],d[1],l1,l2)
    i=S.argmin(2);q=np.take_along_axis(g,i[None],0)[0];return (i+lo).astype('f4'),q
def rel(V,s,a,b):
    """mean of the layers s+a .. s+b"""
    o=np.zeros(s.shape,'f4');i=s.astype(int);Y,X=np.indices(s.shape)
    for k in range(a,b):o+=V[np.clip(i+k,0,len(V)-1),Y,X]
    return o/(b-a)
