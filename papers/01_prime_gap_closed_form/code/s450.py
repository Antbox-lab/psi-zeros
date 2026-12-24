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
def aj(k):
    if k<=16: return tab[k]
    if k<=40: return A[k-1]
    return 1.9
segs=[]
for f in ["s443_cdf.npz","s445_6.npz","s445_9.npz"]:
    d=np.load(f); segs.append((d["G"],d["obs"],float(d["L"])))
def qpoint(G,cdf,p):
    # 插值找 CDF=p 的 G
    idx=np.searchsorted(cdf,p)
    if idx==0: return G[0]
    if idx>=len(cdf): return G[-1]
    g0,g1=G[idx-1],G[idx]; c0,c1=cdf[idx-1],cdf[idx]
    return g0+(g1-g0)*(p-c0)/(c1-c0)
print("闭式出数：q50/q90/q99 与实测对照\n")
print(" 段          L     |  q50闭式  q50实测  err  | q90闭式 q90实测  err  | q99闭式 q99实测  err")
for G,obs,L in segs:
    prod=1.0; cdf=[]
    for k in range(1,101):
        D=2*C2*Sfun(k)/L
        prod*=(1-D*(1+aj(k)/L)); cdf.append(1-prod)
    cdf=np.array(cdf); G=np.array(G,float)
    line="%.1e  %6.3f |"%(L,L)
    for p in (0.5,0.9,0.99):
        qm=qpoint(G,cdf,p); qo=qpoint(G,obs,p)
        line+=" %7.3f %7.3f %+6.2f%% |"%(qm,qo,(qm-qo)/qo*100)
    print(line)
# 合并四段（取前两段+此三段）
print("\n合并所有段（n 加权）：")
tot=0; obsA=0
for G,obs,L in segs:
    d=np.load("s405_joint.npz") if False else None
tsum=0; osum=np.zeros(100)
import glob
alld=[np.load("s443_cdf.npz")]+[np.load("s445_6.npz"),np.load("s445_9.npz")]
for d in alld:
    tsum+=d["tot"]; osum+=d["obs"]*d["tot"]
oall=osum/tsum
# 加载旧段 s357 的
try:
    d357=np.load("s357_cdf100.npz")
    print("(s357 旧段 G 键:",d357["G"][:5],"... 只到",d357["G"][-1],")")
except Exception as e:
    print("s357 load err",e)
