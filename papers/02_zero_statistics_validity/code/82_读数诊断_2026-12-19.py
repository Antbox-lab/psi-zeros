# -*- coding: utf-8 -*-
# 82 · 读数有效性诊断器（P55/P57/P58/P59/P60′ 合一）
# 用法: python3 82_读数诊断_2026-12-19.py <段标签> [<段标签> ...]
import numpy as np, struct, json, math, sys
PI=np.pi
DT=np.dtype([('a','<u8'),('b','<u4'),('c','u1')])
def decode(fn):
    buf=open(fn,'rb').read(); nb=struct.unpack('Q',buf[:8])[0]; off=8; o=[]
    for _ in range(nb):
        t0,t1,N0,N1=struct.unpack('ddQQ',buf[off:off+32]); off+=32
        n=N1-N0; arr=np.frombuffer(buf,dtype=DT,count=n,offset=off); off+=13*n
        inc=arr['a'].astype(np.float64)+arr['b'].astype(np.float64)*2**64+arr['c'].astype(np.float64)*2**96
        o.append(t0+np.cumsum(inc*2.0**-101))
    return np.concatenate(o)

def rtilde(z):
    d=np.diff(z); mn=np.minimum(d[:-1],d[1:]); mx=np.maximum(d[:-1],d[1:])
    return float(np.mean(mn/mx))
def skew(z):
    d=np.diff(z); s=np.diff(z)  # 间距
    x=np.diff(z); x=x/x.mean()
    return float(((x-x.mean())**3).mean()/x.std()**3)

rows=[]
for TAG in sys.argv[1:]:
    z=decode('lmfdb_zeros/zeros_%s.dat'%TAG)
    t0_,t1_=float(z[0]),float(z[-1])
    L0=math.log(0.5*(t0_+t1_)/(2*PI))
    DL=math.log(t1_/t0_)                      # 段内 L 的跨幅
    rhoD=math.log(math.log(t1_)/math.log(t0_)) # 段内 ln D 的变化（密度不均项的自然量）
    h=z.size//2
    s1,s2=skew(z[:h]),skew(z[h:])
    dsk=abs(s1-s2)
    # P55 判定
    ok55 = dsk<0.002
    # P60′：E 档
    if rhoD>0.10: E8,E3,E5=200.0,120.0,163.0
    elif rhoD>0.03: E8,E3,E5=100.0,60.0,80.0
    else: E8,E3,E5=25.0,15.0,12.0
    dseg=DL/8
    err8=E8*dseg; err3=E3*dseg
    # 能报的位数（@0.8 亏 2% 量级）
    digs = '≤2 位' if err8>10 else ('3 位' if err8>1 else '4 位')
    rows.append(dict(段=TAG,n=int(z.size),L0=round(L0,3),DL=round(DL,4),rhoD=round(rhoD,4),
                     skew_half1=round(s1,4),skew_half2=round(s2,4),dsk=round(dsk,5),
                     P55合格=bool(ok55),E8档=E8,err8_pct=round(err8,3),err3_pct=round(err3,3),
                     可报位数=digs,rtilde=round(rtilde(z),5)))
    print("%-12s n=%8d L0=%6.3f ΔL=%.4f ρD=%.4f |skew 前后半差|=%.5f %s | E8=%3.0f @0.8误差=%.3f%% %s"%(
        TAG,z.size,L0,DL,rhoD,dsk,'合格' if ok55 else '不合格',E8,err8,digs),flush=True)

json.dump(dict(键='读数诊断',行=rows),open('82_读数诊断_结果_2026-12-19.json','w'),ensure_ascii=False,indent=1)
print('written 82_读数诊断_结果_2026-12-19.json')
