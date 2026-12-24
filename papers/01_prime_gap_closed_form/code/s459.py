import numpy as np
C2=0.6601618158468696
QS=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
def Sfun(k):
    s=1.0
    for p in QS:
        if k%p==0: s*=(p-1)/(p-2)
    return s
A=np.load("s446_A.npy")
tab={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
files=["s357_cdf100.npz","s443_cdf.npz","s445_6.npz","s445_9.npz","s457_10.npz"]
segs=[np.load(f) for f in files]
tsum=sum(int(d["tot"]) for d in segs); Leff=sum(int(d["tot"])*float(d["L"]) for d in segs)/tsum
obs=np.zeros(100)
for d in segs: obs+=d["obs"]*int(d["tot"])
obs/=tsum
def cdfcurve(c, kmin=41):
    prod=1.0; out=[]
    for k in range(1,101):
        D=2*C2*Sfun(k)/Leff
        a = tab[k] if k<=16 else (A[k-1] if k<=40 else c)
        prod*=(1-D*(1+a/Leff)); out.append(1-prod)
    return np.array(out)
base=cdfcurve(3.0)
print("j>40 的 a_j 全改成一个常数 c，看 CDF 与基准(3.0)的最大偏离\n")
print("  c    max|dCDF| 在 G=   | 相对基准 max | 相对实测 max")
for c in [0.0,1.0,1.5,2.0,2.5,3.0,3.5,4.0,5.0,6.0,8.0,10.0]:
    cur=cdfcurve(c)
    dd=np.abs(cur-base); i=int(np.argmax(dd))
    rel=np.abs((cur-base)/base).max()*100
    rl2=np.abs((cur-obs)/obs).max()*100
    print("%5.1f   %.6f   %4d    %+7.4f%%      %+7.4f%%"%(c,dd.max(),2*(i+1),rel,rl2))
# 逐项随机散布
print("\n逐项 a_j(j>40) 在 [1,6] 均匀随机 2000 次，CDF 的散布：")
rng=np.random.default_rng(7)
mx=0
for t in range(2000):
    aa=rng.uniform(1,6,size=60)
    prod=1.0; cur=[]
    for k in range(1,101):
        D=2*C2*Sfun(k)/Leff
        a = tab[k] if k<=16 else (A[k-1] if k<=40 else aa[k-41])
        prod*=(1-D*(1+a/Leff)); cur.append(1-prod)
    mx=max(mx,max(abs(np.array(cur)-base)))
print("  2000 次中最大 |dCDF| = %.6f  (相对 %.4f%%)"%(mx,mx/max(base)*100))
# 关键：G=50/100/200 三个点的敏感度
print("\n关键点敏感度（c 从 1 到 6）：")
for gg in (50,80,100,140,200):
    i=gg//2-1
    lo=cdfcurve(1.0)[i]; hi=cdfcurve(6.0)[i]
    print("  G=%3d: CDF 从 %.6f(c=1) 到 %.6f(c=6)，跨度 %.6f = 相对 %.4f%%"%(
        gg,lo,hi,abs(hi-lo),abs(hi-lo)/obs[i]*100))
