import numpy as np, json
C2=0.6601618158468696
QS=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
    101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
a={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,
   9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
def aj(j): return a[j] if j<=16 else 1.9
def Sfun(j):
    r=1.0;n=j;d=2
    while d*d<=n:
        if n%d==0:
            if d>2: r*=(d-1)/(d-2)
            while n%d==0: n//=d
        d+=1
    if n>2: r*=(n-1)/(n-2)
    return r
L=21.367
def rj_compute(k):
    if k==1: return 1.0
    i=np.arange(1,k)
    Di=np.array([2*C2*Sfun(t)/L for t in i])
    r=1.0
    for q in QS:
        aa=np.arange(1,q)[:,None]
        inv2=pow(2,-1,q)
        cc=np.where(i[None,:]%q==0,1.0,(q-1)/(q-2))
        cc=np.where(i[None,:]%q==((-aa*inv2)%q),0.0,cc)
        w=np.prod(1-Di[None,:]*cc,axis=1)
        aw=(-2*k)%q
        Pq=w[aw-1]/w.sum() if aw!=0 else 0.0
        beta=1.0 if k%q==0 else (q-2)/(q-1)
        r*=(1-Pq)/beta
    return r
d=np.load("s357_cdf100.npz")
G=d["G"]; obs=d["obs"]
prod=1.0; rows=[]
print(" 2k    实测      类层式     相对差     r_k      1+a_k/L")
for k in range(1,51):
    rk=rj_compute(k)
    Dk=2*C2*Sfun(k)/L
    prod*=(1-Dk*rk)
    c=1-prod
    idx=np.where(G==2*k)[0]
    if idx.size:
        o=obs[idx[0]]
        err=(c-o)/o*100 if o>0 else 0
        if k<=16 or k in (20,25,30,40,50):
            print("%3d  %.6f  %.6f  %+7.3f%%  %.5f   %.5f"%(2*k,o,c,err,rk,1+aj(k)/L))
        rows.append((2*k,o,c,rk,1+aj(k)/L))
json.dump([{"G":g,"obs":o,"cdf":c,"rk":rk,"oneplus":op} for g,o,c,rk,op in rows],open("s438_rj.json","w"),indent=1)
# 全体误差
errs=[abs(c-o)/o*100 for g,o,c,rk,op in rows if o>0.001]
print("\nG=2..100: mean rel err=%.4f%%  max=%.4f%%"%(np.mean(errs),np.max(errs)))
