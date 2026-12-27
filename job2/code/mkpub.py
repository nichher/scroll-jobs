"""mkpub.py OUT.npz : pieces cut from public meshes, in 2.4 um voxels: G zones, blank zone tiles, 139 title"""
import sys,io,json,urllib.request,numpy as np,tifffile
S='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/';g=lambda k:urllib.request.urlopen(S+k,timeout=300).read()
V1='PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr';V2='PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr'
def ax(k):c=json.loads(g(k))['control_points'];return np.array(sorted([[a['z'],a['y'],a['x']] for a in c]),float)
def mesh(p):X=np.stack([tifffile.imread(io.BytesIO(g(p+a+'.tif'))) for a in 'xyz'],-1).astype('f4');v=X[...,0]>0;return X,v
sys.path.insert(0,__file__.rsplit('/',1)[0]);import peek,witness
O={};meta=[]
def put(id,X,v,U,vol,sc,q=20):
    ok=v[:-1,:-1]&v[1:,1:]&v[1:,:-1]&v[:-1,1:];X=np.where(v[...,None],X,0).astype(float);n,_=peek.node_normals(X,v);o=v&(np.linalg.norm(n,axis=-1)>.5);z=X[...,2][o];w=X[o][:,:2]-np.stack([np.interp(z,U[:,0],U[:,2]),np.interp(z,U[:,0],U[:,1])],-1);s=float(((n[o][:,:2]*w).sum(-1)>0).mean());i=len(meta)
    meta.append(dict(id=id,n=i,scroll=sc,vol=vol,patch=id,cm2=float(ok.sum()*(q*2.4e-4)**2),new=0.,q=q,sm=2.5,sign=1. if s>=.5 else -1.,outward=max(s,1-s),radius_mm=float(np.median(np.linalg.norm(w,axis=-1))*2.4e-3),z=[float(z.min()),float(z.max())]));O[id+'/F']=np.where(v[...,None],X,np.nan).astype('f4');O[id+'/g']=ok
U=ax('PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json');X,v=mesh('PHercParis4/segments/20260701183124-w010-027/mesh/20260701183124-on-20260411134726-2.4um.tifxyz/');k=8/20
print(X.shape)
cut=lambda x0,x1,y0,y1:np.s_[int(y0*k):int(y1*k)+1,int(x0*k):int(x1*k)+1]
for id,b in dict(G_M=(10600,12200,2500,3600),G_K=(11200,13200,800,1950),G_N=(14600,16600,2500,3600)).items():put(id,X[cut(*b)],v[cut(*b)],U,V1,'p4')
for a,x in enumerate(range(12600,21250,1450)):
    for b,y in enumerate(range(100,8700,1450)):
        s=cut(x,min(x+1500,21240),y,min(y+1500,8710))
        if v[s].mean()>.3:put(f'B_{a}{b}',X[s],v[s],U,V1,'p4')
X,v=mesh('PHerc0139/segments/20260422000000-title_2026042222_zmid_flatboi/mesh/20260422000000-on-20260102150214-2.399um.tifxyz/');put('T139',X,v,ax('PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json'),V2,'t139')
np.savez_compressed(sys.argv[1],meta=json.dumps(meta),**O);print(len(meta),'pieces',round(sum(m['cm2'] for m in meta)),'cm2',[(m['id'],round(m['cm2'],1),round(m['outward'],2)) for m in meta])
