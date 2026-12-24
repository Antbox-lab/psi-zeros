import numpy as np
C2=0.6601618158468696
QS=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
def Sfun(k):
    s=1.0
    for p in QS:
        if k%p==0: s*=(p-1)/(p-2)
    return s
A=np.load("data/s446_A.npy")
tab={1:0.0060,2:1.4091,3:0.5394,4:1.0823,5:1.9829,6:0.9082,7:2.3266,8:2.0726,9:1.6849,10:0.7983,11:3.5190,12:1.6818,13:2.0393,14:3.6727,15:1.1531,16:1.8123}
def aj(k): return tab[k] if k<=16 else (A[k-1] if k<=40 else 3.0)
files=[('s357_cdf100.npz','1-3e9'),('s443_cdf.npz','3-6e9'),('s445_6.npz','6-9e9'),
       ('s445_9.npz','9e9-1e10'),('s457_10.npz','1e10-1.3e10')]
allG=allO=allM=None; rows=[]
for f,lab in files:
    d=np.load('data/'+f); G=np.array(d['G'],float); o=np.array(d['obs'],float); L=float(d['L']); tot=int(d['tot'])
    prod=1.0; m=[]
    for k in range(1,101):
        D=2*C2*Sfun(k)/L
        prod*=(1-D*(1+aj(k)/L)); m.append(1-prod)
    m=np.array(m)
    r=(m-o)/o*100
    rows.append((lab,L,tot,np.mean(np.abs(r)),np.max(np.abs(r)),f))
    np.savez('data/seg3_'+f.replace('s','').replace('_cdf.npz','').replace('.npz','')+'.npz',G=G,obs=o,mod=m,L=L,tot=tot)
print("%-14s %10s %12s %9s %9s"%("segment","L","gaps","mean%","max%"))
for lab,L,tot,mu,mx,f in rows:
    print("%-14s %10.4f %12d %9.4f %9.4f"%(lab,L,tot,mu,mx))
