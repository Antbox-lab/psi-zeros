import numpy as np, time
C2=0.6601618158468696
a={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,
   9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
def aj(j): return a[j] if j<=16 else 1.9
def Sfun(k):
    s=1.0
    for p in (3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113):
        if k%p==0: s*=(p-1)/(p-2)
    return s
def run(lo,hi):
    t=time.time(); lim=int(np.sqrt(hi))+2
    ss=np.ones(lim//2+1,bool); ss[0]=False
    for i in range(1,(int(lim**0.5)+1)//2+1):
        if i<len(ss) and ss[i]:
            p=2*i+1; ss[(p*p)//2::p]=False
    sp=np.concatenate([[2],2*np.nonzero(ss)[0]+1]); sp=sp[(sp>=3)&(sp<=lim)]
    cur=lo if lo%2 else lo+1
    tot=0; ks=list(range(1,101)); G=[2*k for k in ks]
    cs=np.zeros(100,dtype=np.int64); prev=None
    while cur<hi:
        nxt=min(cur+2*10**9,hi)
        seg=np.ones((nxt-cur)//2,bool)
        for p in sp:
            p=int(p); m=max(p*p,((cur+p-1)//p)*p)
            if m%2==0: m+=p
            if m>=nxt: continue
            seg[(m-cur)//2::p]=False
        vals=2*np.nonzero(seg)[0]+cur
        allv=vals if prev is None else np.concatenate([[prev],vals])
        if allv.size>1:
            g=np.diff(allv); g=g[allv[:-1]>=cur]
            tot+=g.size; gs=np.sort(g)
            for i,gg in enumerate(G): cs[i]+=np.searchsorted(gs,gg,side='right')
        prev=vals[-1] if vals.size else prev
        cur=nxt
        del seg,vals,allv
    L=(hi-lo)/tot
    obs=cs/tot
    # a_j 表式
    prod=1.0; mod=np.zeros(100)
    for i,k in enumerate(ks):
        D=2*C2*Sfun(k)/L
        prod*=(1-D*(1+aj(k)/L)); mod[i]=1-prod
    return G,obs,mod,L,tot,time.time()-t
for lo,hi in [(6*10**9,9*10**9),(9*10**9,12*10**9)]:
    G,obs,mod,L,tot,el=run(lo,hi)
    errs=[abs(mod[i]-obs[i])/obs[i]*100 for i in range(100) if obs[i]>0.001]
    print("\n=== [%.0e,%.0e] L=%.4f tot=%d %.0fs ==="%(lo,hi,L,tot,el))
    print("  a_j表式: mean=%.4f%%  max=%.4f%%"%(np.mean(errs),np.max(errs)))
    print("  G:   2     4     12     20     40     50     100")
    for gg in (2,4,12,20,40,50,100):
        i=G.index(gg)
        print("    %3d  obs=%.6f mod=%.6f err=%+.3f%%"%(gg,obs[i],mod[i],(mod[i]-obs[i])/obs[i]*100))
    np.savez("s445_%d.npz"%(lo//10**9),G=np.array(G),obs=obs,mod=mod,L=L,tot=tot)
