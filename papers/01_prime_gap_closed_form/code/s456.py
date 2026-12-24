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
def aj(k): return tab[k] if k<=16 else (A[k-1] if k<=40 else 3.0)
alld=[np.load("s443_cdf.npz"),np.load("s445_6.npz"),np.load("s445_9.npz")]
tsum=sum(d["tot"] for d in alld); osum=np.zeros(100)
for d in alld: osum+=d["obs"]*d["tot"]
oall=osum/tsum
Leff=sum(d["tot"]*float(d["L"]) for d in alld)/tsum
G=np.array(alld[0]["G"],float)
prod=1.0; mall=[]
for k in range(1,101):
    D=2*C2*Sfun(k)/Leff
    prod*=(1-D*(1+aj(k)/Leff)); mall.append(1-prod)
mall=np.array(mall)
# PMF
po=np.diff(np.concatenate([[0],oall])); pm=np.diff(np.concatenate([[0],mall]))
print("PMF: p(g=2k) 实测 vs 闭式（n=%d, L=%.4f）\n"%(tsum,Leff))
print(" 2k    实测p     闭式p     差       | 实测峰值标注")
errs=[]
for i in range(0,50):
    e=(pm[i]-po[i])/po[i]*100; errs.append(abs(e))
    tag=""
    if po[i]>po[max(0,i-1)] and po[i]>po[min(99,i+1)] and po[i]>0.05: tag=" <-峰"
    if i<20 or tag:
        print("%4d  %.6f  %.6f  %+7.3f%%%s"%(G[i],po[i],pm[i],e,tag))
print("\nPMF 残差(2..100): mean %.4f%% max %.4f%%"%(np.mean(errs),np.max(errs)))
sel=[i for i in range(50) if po[i]>0.01]
print("PMF 残差(仅 p>0.01 的 %d 档): mean %.4f%% max %.4f%%"%(
    len(sel),np.mean([errs[i] for i in sel]),np.max([errs[i] for i in sel])))
# 峰位与峰高
print("\n峰位对比（p 局部极大且>0.05）：")
for i in range(1,99):
    if po[i]>po[i-1] and po[i]>po[i+1] and po[i]>0.05:
        print("  g=%3d 实测 %.4f 闭式 %.4f  %+5.2f%%"%(G[i],po[i],pm[i],(pm[i]-po[i])/po[i]*100))
# 关键比：p6/p4, p12/p10, p18/p16
print("\n关键比（偶数 6 的倍数 vs 相邻）：")
for g1,g2 in [(6,4),(12,10),(18,16),(24,22),(30,28)]:
    i1=int(g1/2-1); i2=int(g2/2-1)
    print("  p(%d)/p(%d) 实测 %.4f 闭式 %.4f  %+5.2f%%"%(g1,g2,po[i1]/po[i2],pm[i1]/pm[i2],
        (pm[i1]/pm[i2])/(po[i1]/po[i2])*100-100))
