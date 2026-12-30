"""verdict9.py choose DIR  (dev only -> DIR/choice.json) | verdict9.py test DIR  (reads the test once with the frozen choice)"""
import sys,json,numpy as np
D=sys.argv[2]+'/';UD=(0,2,3,4);LRS={'skin':(1,),'skin+2':(0,1,2),'all':(0,1,2,3,4)}
def load(f):
    R=json.load(open(D+f+'.json'));Z=np.load(D+f+'.npz');K=set(Z.files);H=[]
    for i,q in enumerate(R):
        g=dict(w=q['w'],kind=q['kind'],z=q['z'],key=(q['w'],q['y0'],q['x0']),why=[a.get('why','') for a in q['rows']],gap=[a.get('gap',0) for a in q['rows']],C=[])
        for j,a in enumerate(q['rows']):
            if f'{i}_c{j}' in K:g['C'].append((a['ax'],a['gap'],a['broken'],{k:Z[f'{i}_{k}{j}'].astype('f4')/127 for k in 'cmpe' if f'{i}_{k}{j}' in K}))
        H.append(g)
    return H
def score(g,p,k='c',only=None,view='wide'):
    """-1/0/+1: per crossing the best common shift of the mean over 2 features x widths x layers; crossings averaged. wide = 40 and 20 mm; broken = only columns where the prediction does not run through"""
    s=np.zeros(3);n=0
    for ax,gap,br,c in g['C']:
        w=1. if ax==0 else p['wlr']
        if not w or k not in c or (only is not None and ax!=only) or (view=='broken' and br<4):continue
        ch=list(UD if ax==0 else LRS[p['lr']]);v=c[k][:,:,(0,1) if view=='wide' else (2,)][...,ch].mean((1,2,4));s+=w*v.max(1);n+=w
    return s/n if n else None
def read(H,p,thr,**k):
    """share decided of ALL holes, share right of the decided, picks -1/0/+1 of the decided"""
    P=np.zeros(3,int);R=[]
    for g in H:
        s=score(g,p,**k)
        if s is None:R.append(-1);continue
        o=np.sort(s);d=o[2]-o[1]
        if d<thr or o[2]<=0:R.append(-1);continue
        P[s.argmax()]+=1;R.append(int(s.argmax()==1))
    R=np.array(R);n=(R>=0).sum();return dict(holes=len(H),decided=int(n),share=n/max(len(H),1),right=float((R==1).sum()/max(n,1)),picks=P.tolist()),R
def boot(H,R,n=2000):
    """range by drawing blocks again: wrap x 10 mm of height"""
    b=np.array([g['w']*100+int(g['z']//1068) for g in H]);u=np.unique(b);rng=np.random.default_rng(0);T=np.array([[(R[b==q]==1).sum(),(R[b==q]>=0).sum()] for q in u]);o=[]
    for _ in range(n):q=T[rng.integers(0,len(u),len(u))].sum(0);o.append(q[0]/max(q[1],1))
    return np.percentile(o,[2.5,97.5]).round(3).tolist()
f=lambda q:'holes %d decided %d = %.2f | RIGHT %.3f | picks -1/0/+1 %s'%(q['holes'],q['decided'],q['share'],q['right'],q['picks'])
if sys.argv[1]=='choose':
    best=None
    for flip in(0,1):
        H=[g for g in load('dev%d'%flip) if g['kind']=='hole']
        for lr in LRS:
            for wlr in(0.,.5,1.):
                p=dict(flip=flip,lr=lr,wlr=wlr);q,_=read(H,p,0.);print('DEV',p,f(q));n=q['decided']*q['right']
                if best is None or n>best[0]:best=(n,p,H)
    _,p,H=best;c=None
    for t in np.arange(0,.201,.0025):
        q,_=read(H,p,t)
        if q['share']>=.55 and q['right']>=.88:c=(t,q);break      # a little inside the marks
    if c is None:c=max(((t,read(H,p,t)[0]) for t in np.arange(0,.201,.0025) if read(H,p,t)[0]['share']>=.55),key=lambda a:a[1]['right'],default=(0.,read(H,p,0.)[0]))
    p['thr']=float(c[0]);json.dump(p,open(D+'choice.json','w'));print('CHOSEN',p,f(c[1]))
    for v in('wide','broken'):
        for k in 'cmpe':print('DEV',v,dict(c='real',m='mirrored',p='scrambled',e='elsewhere on the same sheet')[k],f(read(H,p,p['thr'],k=k,view=v)[0]))
else:
    p=json.load(open(D+'choice.json'));A=load('test');H=[g for g in A if g['kind']=='hole'];I=[g for g in A if g['kind']=='intact'];q,R=read(H,p,p['thr']);t=p['thr'];print('CHOICE',p);print('TEST wide',f(q),'range',boot(H,R))
    b,Rb=read(H,p,t,view='broken');print('TEST broken columns only',f(b),'range',boot(H,Rb));C={}
    for v in('wide','broken'):
        for k,n in(('m','mirrored'),('p','scrambled'),('e','elsewhere on the same sheet')):
            c,_=read(H,p,t,k=k,view=v);c0,_=read(H,p,0.,k=k,view=v);C[v+k]=c;print('CONTROL',v,n,f(c),'| without threshold',f(c0))
    print('without threshold',f(read(H,p,0.)[0]));print('intact places',f(read(I,p,t)[0]))
    for a,b_ in((1.5,2.5),(2.5,4),(4,99)):
        S=[g for g in H if g['C'] and a<=min(c[1] for c in g['C'])<b_];print('gap %.1f-%.1f mm (of holes with a score)'%(a,b_),f(read(S,p,t)[0]))
    for ax,n in((0,'up/down'),(1,'left/right')):print(n,'only',f(read(H,dict(p,wlr=p['wlr'] or 1.),t,only=ax)[0]))
    for a,b_ in((0,4),(4,8),(8,15),(15,25),(25,60)):
        S=[g for g in H if g['C'] and a<=max(c[2] for c in g['C'])<b_];print('broken width %d-%d mm: wide'%(a,b_),f(read(S,p,t)[0]),'| broken columns only',f(read(S,p,t,view='broken')[0]))
    for w in sorted({g['w'] for g in H}):print('  wrap',w,f(read([g for g in H if g['w']==w],p,t)[0]))
    import collections;print('crossings:',collections.Counter(x[:40] for g in H for x in g['why']).most_common())
    ok=q['holes']>=300 and q['share']>=.5 and q['right']>=.85 and C['widem']['right']<=.40 and C['widee']['right']<=.40;use=b['share']>=.3 and b['right']>=.70
    kill=q['right']<.70 or q['share']<.30 or C['widem']['right']>.45
    v='PASS' if ok and use else 'KILL' if kill else 'ONLY BESIDE THE HOLE' if ok else 'BETWEEN';print('VERDICT:',v);json.dump(dict(verdict=v,wide=q,broken=b,controls=C),open(D+'verdict.json','w'),indent=1)
