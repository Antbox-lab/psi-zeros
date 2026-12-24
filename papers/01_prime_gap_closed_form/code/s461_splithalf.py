import numpy as np, time, sys
C2=0.6601618158468696; TWC=2*C2
QS=(3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113)
def Sf(k):
    s=1.0
    for p in QS:
        if k%p==0: s*=(p-1)/(p-2)
    return s

def seg_cdf(lo,hi,J=40,chunk=2*10**9):
    t=time.time()
    lim=int(np.sqrt(hi))+2
    ss=np.ones(lim//2+1,bool); ss[0]=False
    for i in range(1,(int(lim**0.5)+1)//2+1):
        if i<len(ss) and ss[i]:
            p=2*i+1; ss[(p*p)//2::p]=False
    sp=np.concatenate([[2],2*np.nonzero(ss)[0]+1]); sp=sp[(sp>=3)&(sp<=lim)]
    cur=lo if lo%2 else lo+1
    tot=0; G=[2*k for k in range(1,J+1)]
    cs=np.zeros(J,dtype=np.int64); prev=None
    while cur<hi:
        nxt=min(cur+chunk,hi)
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
        del seg
    L=(hi-lo)/tot
    return L,tot,cs/tot,time.time()-t

def solve_a(cdf,L,J=40):
    a=[]; P=1.0
    for j in range(1,J+1):
        D=TWC*Sf(j)/L
        Pj=1-cdf[j-1]
        r=(1-Pj/P)/D
        a.append((r-1)*L); P=Pj
    return np.array(a)

if __name__=="__main__":
    lo,hi=3*10**9,6*10**9
    mid=(lo+hi)//2
    print("splitting [%.2e,%.2e] at %.3e"%(lo,hi,mid))
    La,ta,ca,da=seg_cdf(lo,mid); print("half A: L=%.4f n=%d %.0fs"%(La,ta,da))
    Lb,tb,cb,db=seg_cdf(mid,hi); print("half B: L=%.4f n=%d %.0fs"%(Lb,tb,db))
    aA=solve_a(ca,La); aB=solve_a(cb,Lb)
    ref={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,
         9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
    print("\n j   a_A       a_B       A-B      rel%%   ref(16)")
    for j in range(1,17):
        d=aA[j-1]-aB[j-1]
        rel=200*abs(d)/(abs(aA[j-1])+abs(aB[j-1])+1e-12)
        print("%2d  %8.4f  %8.4f  %+8.4f  %6.2f  %8.4f"%(j,aA[j-1],aB[j-1],d,rel,ref[j]))
    np.savez('data/s461_splithalf.npz',aA=aA,aB=aB,La=La,Lb=Lb,ta=ta,tb=tb)
    print("\nmean |A-B| j=1..16: %.4f ; mean rel%%: %.2f"%(
        np.mean(np.abs(aA[:16]-aB[:16])),
        np.mean(200*np.abs(aA[:16]-aB[:16])/(np.abs(aA[:16])+np.abs(aB[:16])+1e-12))))
