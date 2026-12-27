"""fin.py TAG PIECES24.npz MAPS24 MAPS9 OUT : counts (frozen) for the 2.4 um maps, second-reader maps beside them; everything into one file"""
import sys,os,json,glob,subprocess,shutil,numpy as np
t,p,d24,d9,out=sys.argv[1:];Z=np.load(p);tmp=f'/tmp/f_{t}';os.makedirs(tmp,exist_ok=True)
for f in glob.glob(d24+'/*.npy'):
    b=os.path.basename(f)[:-4]
    if b.endswith('.tmp'):continue
    if any(b.startswith(m['id']+'_') for m in json.loads(str(Z['meta']))):np.savez_compressed(f'{tmp}/{b}.npz',np.load(f))
E=dict(os.environ,UM='9.6');print(subprocess.run([sys.executable,os.path.dirname(os.path.abspath(__file__))+'/count.py',p,tmp,tmp,t],env=E,capture_output=True,text=True).stderr[-300:])
R=json.load(open(f'{tmp}/count_{t}.json'));S={};full=len(R)<30
for m in json.loads(str(Z['meta'])):
    i=m['id'];S['geo/'+i]=Z[i+'/F'][::2,::2];hot=full or max([R.get(f'{i}_{o}',{}).get('best',0) for o in('out','in')])>=3
    for o in('out','in','out_shuf','in_shuf'):
        f=f'{d24}/{i}_{o}.npy'
        if os.path.exists(f):u=np.load(f);S[f'C/{i}_{o}']=u if hot else u[:u.shape[0]//2*2,:u.shape[1]//2*2].reshape(u.shape[0]//2,2,u.shape[1]//2,2).mean((1,3)).astype('u1')
    f=f'{d9}/{i}_sep.npz'
    if os.path.exists(f):
        q=np.load(f)
        for k in q.files:
            if k.split('_')[-1]=='reader-v3' or (hot and k.endswith('argus-v3')):u=q[k];S[f'R/{i}_{k}']=u if hot else u[:u.shape[0]//2*2,:u.shape[1]//2*2].reshape(u.shape[0]//2,2,u.shape[1]//2,2).mean((1,3)).astype('u1')
np.savez_compressed(f'{tmp}/all_{t}.npz',meta=str(Z['meta']),count=json.dumps(R),**S);key=open(os.path.dirname(os.path.abspath(__file__))+'/pub.txt').read().strip()
subprocess.run(['age','-r',key,'-o',f'{out}/{t}.part',f'{tmp}/all_{t}.npz'],check=True);os.replace(f'{out}/{t}.part',f'{out}/{t}.age');print(t,'packed',len(R),'maps')
