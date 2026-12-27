"""count.py PIECES.npz MAPDIR OUTDIR TAG : frozen stroke/cluster count (fa_frozen.py: comps; cl.py: window 6 x 11 mm) for every map, both orders; small maps and coarse geometry of all, full data of maps with a cluster >= 4"""
import sys,json,os,numpy as np
from scipy import ndimage as nd
f,D,O,t=sys.argv[1:];src=open(os.path.dirname(os.path.abspath(__file__))+'/fa_frozen.py').read();ns={'np':np,'nd':nd};UM=float(os.environ['UM']);exec(f'px=2*{UM}/1000\n'+src[src.index('def comps'):src.index('R={}')],ns);px=2*UM/1000;Z=np.load(f);R={};G={};S={};K=[]
for m in json.loads(str(Z['meta'])):
    i=m['id'];F=Z[i+'/F'];G[i]=F[::4,::4];hot=False
    for o in('out','in'):
        p=f'{D}/{i}_{o}.npz'
        if not os.path.exists(p):continue
        u=np.load(p)['arr_0'];c,a=ns['comps'](u);best=0;at=None
        xy=np.array([[q['c']*px+q['w']/2,q['r']*px+q['h']/2] for q in c]) if c else np.zeros((0,2))
        for j in range(len(c)):
            n=int(((abs(xy[:,0]-xy[j,0])<=6)&(abs(xy[:,1]-xy[j,1])<=11)).sum())
            if n>best:best=n;at=xy[j].round(1).tolist()
        R[f'{i}_{o}']=dict(cm2=round(float(a),2),new=round(m['new'],2),n=len(c),best=best,at=at,z=m['z'],radius=m['radius_mm'],seed=m['patch'],hi=round(float((u>127).sum()/max((u>0).sum(),1)),4));h,w=u.shape;v=u[:h//4*4,:w//4*4].reshape(h//4,4,w//4,4).astype(np.float32);S[f'{i}_{o}']=v.mean((1,3)).round().astype(np.uint8);hot|=best>=4
    if hot:K.append(i)
np.savez_compressed(f'{O}/small_{t}.npz.part.npz',**{'m/'+k:v for k,v in S.items()},**{'g/'+k:v.astype('f4') for k,v in G.items()});os.replace(f'{O}/small_{t}.npz.part.npz',f'{O}/small_{t}.npz');json.dump(R,open(f'{O}/count_{t}.json','w'))
if K:
    np.savez_compressed(f'{O}/hot_{t}.npz',meta=json.dumps([m for m in json.loads(str(Z['meta'])) if m['id'] in K]),**{k:Z[k] for k in Z.files if k.split('/')[0] in K},**{f'map/{i}_{o}':np.load(f'{D}/{i}_{o}.npz')['arr_0'] for i in K for o in('out','in')})
for o in('out','in'):
    q=[v for k,v in R.items() if k.endswith('_'+o)];print(t,o,'maps',len(q),'cm2 %.0f new %.0f'%(sum(v['cm2'] for v in q),sum(v['new'] for v in q)),'strokes',sum(v['n'] for v in q),'clusters >=3/4/5:',*[sum(v['best']>=b for v in q) for b in(3,4,5)])
