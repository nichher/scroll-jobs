"""f10.py : highway-thread trial on the practice wraps. Rules: ../RULES_HIGHWAY.md
f10.py run W OUT NPROC    holes of wrap W and one intact copy of each -> thread features of both rims and all three sheets"""
import sys,os
from f9 import *
import f9
FLIP=json.load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/choice.json'))['flip']
SEGR=((0,26),(26,52),(52,91),(91,130))
def feats(G,R,C):
    """as f9.strip, but keeps the parts: P = f_persist, D = f_dir, T = own tilt, Q = the four parts of the stripe along its own tilt"""
    M=(np.nan_to_num(R,nan=-99).astype('f4'),np.nan_to_num(C,nan=-99).astype('f4'));V=np.stack([cv2.remap(v,M[1],M[0],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0) for v in G['V']])
    F=layers(V,FLIP);m=mask(F)
    if m[-78:].mean()<.5:return None
    w=np.stack([np.clip(np.rint(norm(q,m)*40),-120,120)*(m>0) for q in F]).astype('i1');P=coh.f_persist(w)[0];Dd,T=coh.f_dir(w)
    parts=coh.sheared(w,((0,130),)+SEGR);i=coh.direction(parts[0]).argmax(0);c=np.arange(P.shape[1]);Q=np.stack([coh.hp(b[i,:,c].T.copy()) for b in parts[1:]])
    return dict(P=np.nan_to_num(P).astype('f2'),D=np.nan_to_num(Dd).astype('f2'),T=np.nan_to_num(T).astype('f2'),Q=np.nan_to_num(Q).astype('f2'))
def crossings(h,wbs=None):
    """wbs: for an intact copy, the broken-column pattern of its hole, by axis"""
    w=h['w'];G=wrap(w);X=G['X'];N={-1:wrap(w-1),1:wrap(w+1)};rows=[];cur={}
    for ax in h['axes']:
        gap=((h['y1']-h['y0']) if ax==0 else (h['x1']-h['x0']));base=dict(ax=ax,gap=round(gap*PX,2),gpx=gap+6)
        if h['area']>0 and rim(G['S'],h,ax)<.5:rows.append(dict(base,sg=0,why='rim without prediction'));continue
        rng=np.random.default_rng([w,h['y0'],h['x0'],ax]);wb=broken(G['S'],h,ax,1) if wbs is None else wbs[ax];nb=float(wb[HW-520:HW+520].sum()*PX)
        for sg in(1,-1):
            r=dict(base,sg=sg,broken=round(nb,1));rows.append(r);R,C=grid(h,ax,-sg);A=feats(G,R,C)
            if A is None:r['why']='near side empty';continue
            off=rng.uniform(-13,13);R,C=grid(h,ax,sg,off);B={};why='ok'
            for d in(-1,1,0):
                if d:
                    q,why=onto(N[d],X,R,C)
                    if q is None:break
                    s=feats(N[d],q[0],q[1])
                else:s=feats(G,R,C)
                if s is None:why='far side empty';break
                B[d]=s
            r['why']=why
            if why!='ok':continue
            j=len(rows)-1;cur[f'{j}_w']=wb.astype('u1')
            for k in 'PDTQ':
                cur[f'{j}_a{k}']=A[k];cur[f'{j}_b{k}']=np.stack([B[d][k] for d in(-1,0,1)])
    return rows,cur
def reach(h):
    """does an intact place have both neighbours? cheap look at the far rims"""
    G=wrap(h['w'])
    for ax in h['axes']:
        for sg in(1,-1):
            R,C=grid(h,ax,sg)
            for d in(-1,1):
                if onto(wrap(h['w']+d),G['X'],R,C)[0] is None:return False
    return True
def work(h):
    t=time.time()
    try:
        r,c=crossings(h);out=[(dict(h,kind='hole',rows=r),c)];G=wrap(h['w']);S=G['S'];rng=np.random.default_rng([77,h['w'],h['y0'],h['x0']]);dy,dx=h['y1']-h['y0'],h['x1']-h['x0']
        for _ in range(400):
            y,x=int(rng.integers(30,S.shape[0]-dy-30)),int(rng.integers(30,S.shape[1]-dx-30))
            if (S[y-29:y+dy+29,x-29:x+dx+29]==1).mean()<=.97:continue
            q=dict(h,y0=y,y1=y+dy,x0=x,x1=x+dx,area=0)
            if reach(q):
                r,c=crossings(q,{ax:broken(S,h,ax,1) for ax in h['axes']});out.append((dict(q,kind='intact',rows=r),c));break
        return out,time.time()-t
    except Exception as e:
        import traceback;traceback.print_exc();return [(dict(h,kind='hole',rows=[dict(why='ERROR '+repr(e)[:200])]),{})],time.time()-t
def main():
    w=int(sys.argv[2]);out=sys.argv[3];n=int(sys.argv[4]);cap=int(sys.argv[5]) if len(sys.argv)>5 else 9999;assert w in DEVW
    for a in(w-1,w,w+1):prep(a);wrap(a)
    H=[h for h in json.load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/holes.json')) if h['w']==w];L=find(w);assert [(h['y0'],h['x0']) for h in L]==[(h['y0'],h['x0']) for h in H],'holes differ from the first run';H=H[:cap]
    import multiprocessing as mp
    res=[];cur={};t=time.time()
    with mp.get_context('fork').Pool(n) as p:
        for i,(o,dt) in enumerate(p.imap(work,H,chunksize=1)):
            for q,c in o:cur.update({f'{len(res)}_{k}':v for k,v in c.items()});res.append(q)
            if i%5==0:print(w,i,'of',len(H),'%.1fs, all %.0fs'%(dt,time.time()-t),[[a.get('why') for a in q['rows']] for q,_ in o],flush=True)
    json.dump(res,open(out+'.json','w'));np.savez_compressed(out+'.npz',**cur);print('DONE',w,len(res),'%.0fs'%(time.time()-t))
if __name__=='__main__':main()
