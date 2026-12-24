# -*- coding: utf-8 -*-
# 82 · 四个量（rbar/var/skew/exkurt）的"前后半差"统计底曲线
import numpy as np, struct, math, sys, json
DT=np.dtype([('a','<u8'),('b','<u4'),('c','u1')])
def decode(fn):
    buf=open(fn,'rb').read(); nb=struct.unpack('Q',buf[:8])[0]; off=8; o=[]
    for _ in range(nb):
        t0,t1,N0,N1=struct.unpack('ddQQ',buf[off:off+32]); off+=32
        n=N1-N0; arr=np.frombuffer(buf,dtype=DT,count=n,offset=off); off+=13*n
        inc=arr['a'].astype(np.float64)+arr['b'].astype(np.float64)*2**64+arr['c'].astype(np.float64)*2**96
        o.append(t0+np.cumsum(inc*2.0**-101))
    return np.concatenate(o)
def stats(d):
    m=d.mean(); x=d/m
    r=np.minimum(x[1:],x[:-1])/np.maximum(x[1:],x[:-1])
    xc=x-x.mean()
    return dict(rbar=float(r.mean()), var=float(x.var()),
                skew=float((xc**3).mean()/x.std()**3),
                exkurt=float((xc**4).mean()/x.var()**2-3.0))
TAG=sys.argv[1] if len(sys.argv)>1 else '30001046000'
z=decode('lmfdb_zeros/zeros_%s.dat'%TAG)
print("段 %s n=%d"%(TAG,z.size))
res=[]
print("%8s %6s %24s %24s"%("n_sub","样本","p95: rbar/var/skew/exkurt","c=p95*sqrt(n)/(1.96*sqrt2)"))
for nsub in [50000,100000,150000,200000,300000,400000,500000,700000]:
    step=nsub//4; acc={k:[] for k in ['rbar','var','skew','exkurt']}
    i=0
    while i+nsub<=z.size:
        s=z[i:i+nsub]; h=nsub//2
        a=stats(np.diff(s[:h])); b=stats(np.diff(s[h:]))
        for k in acc: acc[k].append(abs(a[k]-b[k]))
        i+=step
    row={'n_sub':nsub,'n_sample':len(acc['skew'])}
    for k in acc:
        row['p95_'+k]=round(float(np.percentile(acc[k],95)),6)
        row['c_'+k]=round(float(np.percentile(acc[k],95))*math.sqrt(nsub)/(1.96*math.sqrt(2)),4)
    res.append(row)
    print("%8d %6d  %.5f/%.5f/%.5f/%.5f | %.3f/%.3f/%.3f/%.3f"%(
        nsub,row['n_sample'],row['p95_rbar'],row['p95_var'],row['p95_skew'],row['p95_exkurt'],
        row['c_rbar'],row['c_var'],row['c_skew'],row['c_exkurt']))
# 汇总 c 的中位数
for k in ['rbar','var','skew','exkurt']:
    cs=[r['c_'+k] for r in res]
    print("%-7s c 中位数 %.3f  → se=%.3f/sqrt(n)"%(k,np.median(cs),np.median(cs)))
json.dump(res,open('82_四量底曲线_结果_2026-12-19.json','w'),ensure_ascii=False,indent=1)
print("saved")
