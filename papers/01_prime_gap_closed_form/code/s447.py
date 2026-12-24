import numpy as np
C2=0.6601618158468696
QS=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
def Sfun(k):
    s=1.0
    for p in QS:
        if k%p==0: s*=(p-1)/(p-2)
    return s
segs=[]
for f in ["s443_cdf.npz","s445_6.npz","s445_9.npz"]:
    d=np.load(f); segs.append((d["G"],d["obs"],float(d["L"])))
def rj(k,L,zmax,lam):
    if k==1: return 1.0
    i=np.arange(1,k); Di=np.array([lam*2*C2*Sfun(t)/L for t in i])
    r=1.0
    for q in [q for q in QS if q<=zmax]:
        aa=np.arange(1,q)[:,None]; inv2=pow(2,-1,q)
        cc=np.where(i[None,:]%q==0,1.0,(q-1)/(q-2))
        cc=np.where(i[None,:]%q==((-aa*inv2)%q),0.0,cc)
        w=np.prod(1-Di[None,:]*cc,axis=1)
        aw=(-2*k)%q
        Pq=w[aw-1]/w.sum() if aw!=0 else 0.0
        beta=1.0 if k%q==0 else (q-2)/(q-1)
        r*=(1-Pq)/beta
    return r
def evaluate(zmax,lam,verbose=False):
    out=[]
    for G,obs,L in segs:
        prod=1.0; errs=[]
        for k in range(1,101):
            rk=rj(k,L,zmax,lam); Dk=2*C2*Sfun(k)/L
            prod*=(1-Dk*rk); cdf=1-prod
            o=obs[k-1]
            if o>0.001: errs.append(abs(cdf-o)/o*100)
        out.append((np.mean(errs),np.max(errs)))
    return out
print("λ扫描 (z=199)，每段 mean/max：\n")
print(" λ    | 3-6e9        | 6-9e9        | 9e9-1e10     | 三段总mean")
best=None
for lam in [1.00,1.02,1.04,1.06,1.07,1.08,1.10,1.12,1.15]:
    res=evaluate(199,lam)
    tot=np.mean([r[0] for r in res])
    print(" %.2f | %.4f/%.4f | %.4f/%.4f | %.4f/%.4f | %.4f"%(
        lam,res[0][0],res[0][1],res[1][0],res[1][1],res[2][0],res[2][1],tot))
    if best is None or tot<best[0]: best=(tot,lam)
print("\n最优 λ=%.2f (总mean %.4f%%)"%(best[1],best[0]))
# z 扫描 at best lam
print("\nz 扫描 (λ=%.2f)："%best[1])
for zmax in [47,97,199,331,499]:
    res=evaluate(zmax,best[1])
    tot=np.mean([r[0] for r in res])
    print(" z=%3d  总mean %.4f%%  max %.4f%%"%(zmax,tot,max(r[1] for r in res)))
