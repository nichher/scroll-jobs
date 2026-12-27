"""verdict.py DIR : frozen reading of all pieces (RULES.md). DEV = z0 8320, 9984; everything else = TEST."""
import sys,glob,json,os,csv,numpy as np
D=sys.argv[1];DEV={8320,9984};NOTRUTH={'no truth','no neighbour','mesh change','tie not smooth'};UD=(0,2,3,4);LRS={'skin':(1,),'skin+2':(0,1,2),'all':(0,1,2,3,4)}
H=[];pieces=[]
for f in sorted(glob.glob(D+'/*.json')):
    if os.path.basename(f) in('verdict.json',):continue
    r=json.load(open(f));Z=np.load(f[:-5]+'.npz');pieces.append((r['seg'],r['z0'],r['done'],r.get('holes',0)));G={}
    for i,q in enumerate(r['rows']):
        g=G.setdefault((q['kind'],q['y0'],q['x0']),dict(seg=r['seg'],z0=r['z0'],z=q['z'],kind=q['kind'],h=round((q['y1']-q['y0'])*.0384,2),w=round((q['x1']-q['x0'])*.0384,2),why=[],C=[],fol=[]));g['why'].append(q['why'])
        if q.get('fol'):g['fol'].append(q['fol'])
        if 'c%d'%i in Z:g['C'].append((q['ax'],q['gap'],Z['c%d'%i].astype('f4')/127,Z['m%d'%i].astype('f4')/127))
    H+=G.values()
def sc(g,lr,wlr,only=None,mir=False):
    """score of -1/0/+1: per crossing best shift of the mean over 2 features x widths 40 and 20 mm x layers; crossings averaged, left/right with weight wlr"""
    s=np.zeros(3);n=0
    for ax,gap,c,m in g['C']:
        if only is not None and ax!=only:continue
        w=1. if ax==0 else wlr
        if not w:continue
        ch=list(UD if ax==0 else LRS[lr]);v=m[:,:,ch].mean(2) if mir else c[:,:,:2][...,ch].mean((1,2,4));s+=w*v.max(1);n+=w
    return s/n if n else None
def read(L,lr,wlr,**k):
    o=[]
    for g in L:
        s=sc(g,lr,wlr,**k)
        if s is None:o.append((np.nan,np.nan));continue
        q=np.sort(s);o.append((float(s.argmax()==1),q[2]-q[1]))
    return np.array(o).reshape(-1,2)
isd=lambda g:g['z0'] in DEV
hd=[g for g in H if g['kind']=='hole' and isd(g)];ht=[g for g in H if g['kind']=='hole' and not isd(g)]
judge=lambda L:[g for g in L if g['C'] or not set(g['why'])<=NOTRUTH]
hd,ht_all=judge(hd),judge(ht);out=[];P=lambda *a:out.append(' '.join(map(str,a)))
P('# Threads at real holes, frozen reading');P('pieces',len(pieces),'finished',sum(p[2] for p in pieces),'| holes found',sum(p[3] for p in pieces),'| DEV judged',len(hd),'TEST judged',len(ht_all))
best=None
for lr in LRS:
    for w in(0,.5,1.):
        r=read(hd,lr,w);k=np.isfinite(r[:,1]);a=r[k,0].mean() if k.any() else 0;c=k.mean() if len(k) else 0;key=(round(a*k.sum(),6)/max(len(k),1),w)
        P('DEV layers',lr,'weight left/right',w,'right %.3f of %d scored (%d holes)'%(a,k.sum(),len(k)))
        if best is None or key>best[0]:best=(key,lr,w)
_,lr,w=best;r=read(hd,lr,w);t=None;N=max(len(hd),1)
for x in np.arange(0,.4001,.005):
    k=np.isfinite(r[:,1])&(r[:,1]>=x)
    if k.sum()/N<.3:break
    a=r[k,0].mean()
    if t is None or a>t[1]:t=(float(x),float(a),k.sum()/N)
    if a>=.8:t=(float(x),float(a),k.sum()/N);break
t=t or (0.,float('nan'),0.);P('CHOSEN ON DEV: layers',lr,'weight',w,'threshold %.3f (DEV right %.3f, decided %.2f)'%t);thr=t[0]
res={}
def line(L,name,**k):
    r=read(L,lr,w,**k);s=np.isfinite(r[:,1]);d=s&(r[:,1]>=thr);b=np.array([hash((g['seg'],g['z0'])) for g in L]);u=np.unique(b);rg=np.random.default_rng(0);B=[]
    if d.sum()==0:P(name,'holes',len(L),'none decided');return
    ix=[np.nonzero(b==q)[0] for q in u]
    for _ in range(1000):
        i=np.concatenate([ix[j] for j in rg.integers(0,len(u),len(u))]);e=i[d[i]]
        if len(e):B.append(r[e,0].mean())
    q=np.quantile(B,[.05,.95]);P(name,'| holes %d scored %d decided %d = %.2f | RIGHT %.3f [%.2f-%.2f] of the decided | without threshold %.3f'%(len(L),s.sum(),d.sum(),d.sum()/len(L),r[d,0].mean(),*q,r[s,0].mean()));return dict(n=len(L),scored=int(s.sum()),decided=int(d.sum()),acc=float(r[d,0].mean()),lo=q[0],hi=q[1],acc_all=float(r[s,0].mean()))
T=line(ht_all,'TEST all')
for z in sorted({g['z0'] for g in ht_all}):line([g for g in ht_all if g['z0']==z],'  TEST z %d'%z)
for a,b in((.8,1.5),(1.5,2.5),(2.5,4),(4,99)):line([g for g in ht_all if a<=max(g['h'],g['w'])<b],'  TEST size %g-%g mm'%(a,b))
line(ht_all,'  TEST up/down only',only=0);
if w:line(ht_all,'  TEST left/right only',only=1)
line(ht_all,'  CONTROL mirrored upper side (must be about .33)',mir=True);line([g for g in H if g['kind']=='control' and not isd(g)],'  CONTROL intact places, same box sizes')
# foliation at the same holes
def fol(g):
    for f in g['fol']:
        if f['near'] is None and f['far'] is None:continue
        return f['mid_dist'] is not None and f['mid_dist']<=3 and f['mid'] is not None and f['mid'] in(f['near'],f['far'])
for nm,L in(('DEV',hd),('TEST z 15232',[g for g in ht_all if g['z0']==15232])):
    r=read(L,lr,w) if L else np.zeros((0,2));f=[fol(g) for g in L];k=np.array([q is not None for q in f],bool);
    if k.any():
        fv=np.array([bool(q) for q in f]);d=k&np.isfinite(r[:,1])&(r[:,1]>=thr);P('FOLIATION',nm,'right sheet within 3 voxels in the middle of the hole: %.3f of %d'%(fv[k].mean(),k.sum()),'| at the %d holes the threads decide: foliation %.3f, threads %.3f'%(d.sum(),fv[d].mean() if d.any() else np.nan,r[d,0].mean() if d.any() else np.nan))
if T is None or T['decided']==0:V='NO RESULT'
else:
    c=T['decided']/T['n'];V='GO' if T['acc']>=.70 and c>=.30 and T['decided']>=60 and T['n']>=200 else 'STOP' if T['acc']<.60 else 'BETWEEN (report, no build)'
    if T['n']<200:V+=' - PROVISIONAL, fewer than 200 holes'
if not all(p[2] for p in pieces) or len(pieces)<int(os.environ.get('EXPECT','0')):V+=' - PROVISIONAL, pieces still open'
P('VERDICT:',V);txt='\n'.join(out);open(D+'/VERDICT.md','w').write(txt+'\n');json.dump(dict(verdict=V,test=T,thr=thr,layers=lr,weight=w),open(D+'/verdict.json','w'));print(txt)
with open(D+'/holes.csv','w') as fo:
    c=csv.writer(fo);c.writerow('seg z kind height_mm width_mm truth threads_choice margin decided foliation_right n_crossings reasons s-1 s0 s+1'.split())
    for g in H:
        s=sc(g,lr,w);q=None if s is None else np.sort(s);f=fol(g);c.writerow([g['seg'],g['z'],g['kind'],g['h'],g['w'],0,'' if s is None else int(s.argmax())-1,'' if s is None else round(q[2]-q[1],4),'' if s is None else int(q[2]-q[1]>=thr),'' if f is None else int(bool(f)),len(g['C']),';'.join(sorted(set(g['why']))),*(['']*3 if s is None else s.round(4))])
if V in('GO','STOP','BETWEEN (report, no build)'):open(D+'/DONE','w').write(V)
