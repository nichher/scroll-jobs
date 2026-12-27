"""conv.py IN.npz OUT24.npz OUT9.npz VARS24 : the same pieces for the 2.4 um reader (s24.py) and the 9.6 um readers (r9.py). q=8 pieces come in 9.6 um voxels, q=20 pieces in 2.4 um voxels"""
import sys,json,numpy as np
i,a,b=sys.argv[1:4];mn=float(sys.argv[4]) if len(sys.argv)>4 else 0;Z=np.load(i);A={};B={};ma=[];mb=[]
for n,m in enumerate(sorted(json.loads(str(Z['meta'])),key=lambda m:m['z'][0] if m['q']==8 else 0)):
    if m['q']==8 and m['new']<mn:continue
    F=Z[m['id']+'/F'].astype(float);g=Z[m['id']+'/g']
    if m['q']==20:
        h,w=(g.shape[0]//2)*2,(g.shape[1]//2)*2;F=F[:h+1:2,:w+1:2];g=g[:h,:w].reshape(h//2,2,w//2,2).all((1,3));f24,q24,f9,q9=F,40,(F-1.5)/4,10
    else:f24,q24,f9,q9=F*4+1.5,32,F,8
    g=g&np.isfinite(F[:-1,:-1]).all(-1)&np.isfinite(F[1:,1:]).all(-1)&np.isfinite(F[1:,:-1]).all(-1)&np.isfinite(F[:-1,1:]).all(-1);sc=m['scroll'] if m['scroll']=='t139' else 'p4';key={'p4':'PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr@2','t139':'PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr@2'}[sc]
    ma.append(dict(m,n=len(ma),scroll=sc,q=q24));mb.append(dict(m,vol=key,q=q9));A[m['id']+'/F']=f24.astype('f4');A[m['id']+'/g']=g;B[m['id']+'/F']=f9.astype('f4');B[m['id']+'/g']=g
np.savez_compressed(a,meta=json.dumps(ma),**A);np.savez_compressed(b,meta=json.dumps(mb),**B);print(i,len(ma),'pieces %.0f cm2'%sum(m['cm2'] for m in ma))
