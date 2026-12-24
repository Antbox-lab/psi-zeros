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
files=["s357_cdf100.npz","s443_cdf.npz","s445_6.npz","s445_9.npz","s457_10.npz"]
segs=[]
for f in files:
    d=np.load(f); segs.append((d["G"],d["obs"],int(d["tot"]),float(d["L"])))
tsum=sum(s[2] for s in segs)
Leff=sum(s[2]*s[3] for s in segs)/tsum
obs=np.zeros(100)
for G,o,t,L in segs: obs+=o*t
obs/=tsum
G=np.array(segs[0][0],float)
print("五段合并 n=%d  L_eff=%.5f"%(tsum,Leff))
for f,(G_,o_,t_,L_) in zip(files,segs): print("  %-18s L=%.4f n=%d"%(f,L_,t_))
prod=1.0; mod=[]
for k in range(1,101):
    D=2*C2*Sfun(k)/Leff
    prod*=(1-D*(1+aj(k)/Leff)); mod.append(1-prod)
mod=np.array(mod)
ec=(mod-obs)/obs*100
print("\nCDF: mean %.5f%%  max %.5f%%"%(np.mean(abs(ec)),np.max(abs(ec))))
po=np.diff(np.concatenate([[0],obs])); pm=np.diff(np.concatenate([[0],mod]))
sel=[i for i in range(100) if po[i]>0.01]
ep=[(pm[i]-po[i])/po[i]*100 for i in sel]
print("PMF(p>0.01, %d 档): mean %.5f%%  max %.5f%%"%(len(sel),np.mean(abs(np.array(ep))),np.max(abs(np.array(ep)))))
print("\n  g     CDF实测    CDF闭式    差")
for gg in (2,4,6,12,20,40,50,100,140,200):
    i=int(gg/2-1)
    print("%4d  %.6f  %.6f  %+.4f%%"%(gg,obs[i],mod[i],ec[i]))
print("\n峰与峰比：")
for gg in (6,12,18):
    i=int(gg/2-1); print("  p(%d)=%.6f/%.6f  %+.3f%%"%(gg,po[i],pm[i],(pm[i]-po[i])/po[i]*100))
for g1,g2 in [(6,4),(12,10),(18,16)]:
    print("  p(%d)/p(%d)=%.4f/%.4f  %+.3f%%"%(g1,g2,po[g1//2-1]/po[g2//2-1],pm[g1//2-1]/pm[g2//2-1],
        (pm[g1//2-1]/pm[g2//2-1])/(po[g1//2-1]/po[g2//2-1])*100-100))
