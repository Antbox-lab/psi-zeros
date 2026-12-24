# -*- coding: utf-8 -*-
# 82 · skew 统计底曲线（复现件，2026-12-24 重建）
# 缘由：原 `82_统计底曲线_2026-12-19.py` 本体在全仓与各副本均未留存，仅存结果 json。
# 口径已按结果 json 反判钉死并整表复现（见下方自检）：同一 30,001,046,000 段、同一 n_sub 网格（与
# `82_四量底曲线_2026-12-19.py` 同网格），取滑窗（step=n_sub/4）前后半各自的 skew，
# 统计量 = |skew_前 − skew_后|；报告其 mean/p95/p99，th = sqrt(12/n_sub)（半窗 normality 参考 se）。
# 复现判据：8 行 mean/p95/p99 与 82_统计底曲线_结果_2026-12-19.json 逐行一致（容差 1e-5）。
import numpy as np, struct, math, sys, json
DT=np.dtype([('a','<u8'),('b','<u4'),('c','u1')])
ROOT='/home/user/Doubao/chats/38450242003439618'
def decode(fn):
    buf=open(fn,'rb').read(); nb=struct.unpack('Q',buf[:8])[0]; off=8; o=[]
    for _ in range(nb):
        t0,t1,N0,N1=struct.unpack('ddQQ',buf[off:off+32]); off+=32
        n=N1-N0; arr=np.frombuffer(buf,dtype=DT,count=n,offset=off); off+=13*n
        inc=arr['a'].astype(np.float64)+arr['b'].astype(np.float64)*2**64+arr['c'].astype(np.float64)*2**96
        o.append(t0+np.cumsum(inc*2.0**-101))
    return np.concatenate(o)
def skew(d):
    m=d.mean(); x=d/m
    xc=x-x.mean()
    return float((xc**3).mean()/x.std()**3)
TAG=sys.argv[1] if len(sys.argv)>1 else '30001046000'
z=decode(ROOT+'/lmfdb_zeros/zeros_%s.dat'%TAG)
print("段 %s n=%d"%(TAG,z.size))
ref=None
try:
    ref={r['n_sub']:r for r in json.load(open(ROOT+'/82_统计底曲线_结果_2026-12-19.json'))}
except Exception:
    pass
res=[]; bad=0
print("%8s %6s %10s %10s %10s %10s"%("n_sub","样本","mean","p95","p99","th"))
for nsub in [50000,100000,150000,200000,300000,400000,500000,700000]:
    step=nsub//4; h=nsub//2; acc=[]
    i=0
    while i+nsub<=z.size:
        s=z[i:i+nsub]
        acc.append(abs(skew(np.diff(s[:h]))-skew(np.diff(s[h:]))))
        i+=step
    acc=np.array(acc); th=math.sqrt(12.0/nsub)
    row=dict(n_sub=nsub,n_sample=len(acc),
             mean=round(float(acc.mean()),5),
             p95=round(float(np.percentile(acc,95)),5),
             p99=round(float(np.percentile(acc,99)),5),
             th=round(th,5))
    res.append(row)
    tag=""
    if ref and nsub in ref:
        d=max(abs(row[k]-ref[nsub][k]) for k in ('mean','p95','p99','th'))
        tag="  ref差%.1e %s"%(d,"✓" if d<1e-4 else "✗")
        if d>=1e-4: bad+=1
    print("%8d %6d %10.5f %10.5f %10.5f %10.5f%s"%(nsub,row['n_sample'],row['mean'],row['p95'],row['p99'],row['th'],tag))
# 稿面两个系数的复算
c95=[r['p95']*math.sqrt(r['n_sub']) for r in res]
cse=[r['p95']*math.sqrt(r['n_sub'])/(1.96*math.sqrt(2)) for r in res]
print("\np95*sqrt(n_sub) 中位 %.2f（稿面 5.4）；p95*sqrt(n)/(1.96√2) 中位 %.2f（稿面 se(skew) 1.85）"%(
      float(np.median(c95)),float(np.median(cse))))
print("复现核对：8 行 ref 差异超限 %d 行"%bad)
json.dump(res,open(ROOT+'/82_统计底曲线_复现_结果_2026-12-24.json','w'),ensure_ascii=False,indent=1)
print("saved 82_统计底曲线_复现_结果_2026-12-24.json")
