import numpy as np
C2=0.6601618158468696
PR=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
def Sfun(k):
    s=1.0
    for p in PR:
        if k%p==0: s*=(p-1)/(p-2)
    return s
# 合并四段提高精度
segs=[]
for f in ["s445_6.npz","s445_9.npz"]:
    d=np.load(f); segs.append((d["G"],d["obs"],d["tot"],float(d["L"])))
d=np.load("s443_cdf.npz"); segs.append((d["G"],d["obs"],d["tot"],float(d["L"])))
tots=sum(s[2] for s in segs); Leff=sum(s[2]*s[3] for s in segs)/tots
obs=np.zeros(100)
for G,o,t,L in segs: obs+=o*t
obs/=tots
print("合并 n=%d  L_eff=%.5f"%(tots,Leff))
# 顺次反解 a_j
P=1.0; A=[]
for j in range(1,101):
    D=2*C2*Sfun(j)/Leff
    surv=1-obs[j-1]
    ratio=surv/P
    aj=Leff*((1-ratio)/D-1)
    A.append(aj); P=surv
np.save("s446_A.npy",np.array(A))
print("\n j   a_j(反解)   a_j(表)   差")
tab={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
for j in list(range(1,21))+[25,30,35,40,50,60,80,100]:
    t=tab.get(j,1.9)
    print("%4d  %9.4f  %9.4f  %+7.2f%%"%(j,A[j-1],t,(A[j-1]/t-1)*100 if t else 0))
print("\nj=17..40 反解: ",np.round(A[16:40],3))
print("j=41..100 反解均值 %.4f 中位 %.4f 标准 %.4f"%(np.mean(A[40:]),np.median(A[40:]),np.std(A[40:])))
print("j=17..100 均值 %.4f"%(np.mean(A[16:])))
# 用全 100 反解 a_j 重建 → 应 0（自洽检查）
prod=1.0; err=[]
for j in range(1,101):
    D=2*C2*Sfun(j)/Leff
    prod*=(1-D*(1+A[j-1]/Leff)); err.append(abs((1-prod)-obs[j-1])/obs[j-1]*100)
print("\n自洽检查(全100反解重建): mean %.6f%% max %.6f%%"%(np.mean(err),np.max(err)))
