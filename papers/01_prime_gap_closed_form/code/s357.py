import numpy as np, time
C2=0.6601618158468696; TWC=2*C2
def Sf(k):
    s=1.0
    for p in (3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113):
        if k%p==0: s*=(p-1)/(p-2)
    return s
a={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,
   9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
def aj(j): return a[j] if j<=16 else 1.9
lo,hi=10**9,3*10**9
t=time.time()
lim=int(np.sqrt(hi))+2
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
        tot+=g.size
        gs=np.sort(g)
        for i,gg in enumerate(G): cs[i]+=np.searchsorted(gs,gg,side='right')
    prev=vals[-1] if vals.size else prev
    cur=nxt
L=(hi-lo)/tot
print("L=%.4f tot=%d %.0fs"%(L,tot,time.time()-t))
surv=1.0
print("\n 2k   实测CDF      模型CDF     P(g>2k)实测  相对差")
out=[]
for i,k in enumerate(ks):
    c=cs[i]/tot
    D=TWC*Sf(k)/L
    surv*=(1-D*(1+aj(k)/L))
    m=1-surv
    if k<32 or k in (40,50,60,70,80,90,100):
        print(f"{2*k:3d}  {c:.7f}  {m:.7f}  {1-c:.3e}  {100*(m-c)/max(c,1e-12):+8.2f}%")
    out.append((2*k,c,m))
np.savez('s357_cdf100.npz',G=np.array([o[0] for o in out]),obs=np.array([o[1] for o in out]),mod=np.array([o[2] for o in out]),L=L,tot=tot)
