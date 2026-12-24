# -*- coding: utf-8 -*-
# 时序伪影 · 设定件的读数与图（2026-12-25，珩）
# 只读仓内 lmfdb 段，不新增假设；输出四面板图 + 一份读数 json。
# 口径：θ(t)=t/2·ln(t/2π)-t/2-π/8+1/(48t)+7/(5760t^3)；u=θ/π；格号 c=floor(u)；
#       n_c=格内零点数；d_c=n_c-1；h_c=Σ_{j≤c}d_j；e_k=c_k-c_0-(k-1)
import numpy as np, struct, json, math

TAG = '236000'
FN  = 'lmfdb_zeros/zeros_%s.dat' % TAG
DT  = np.dtype([('a', '<u8'), ('b', '<u4'), ('c', 'u1')])

def decode(fn):
    buf = open(fn, 'rb').read()
    nb = struct.unpack('Q', buf[:8])[0]; off = 8; o = []
    for _ in range(nb):
        t0, t1, N0, N1 = struct.unpack('ddQQ', buf[off:off+32]); off += 32
        n = N1 - N0
        arr = np.frombuffer(buf, dtype=DT, count=n, offset=off); off += 13*n
        inc = (arr['a'].astype(np.float64) + arr['b'].astype(np.float64)*2**64
               + arr['c'].astype(np.float64)*2**96)
        o.append(t0 + np.cumsum(inc*2.0**-101))
    return np.concatenate(o)

def theta(t):
    t = np.asarray(t, dtype=np.float64)
    return t/2*np.log(t/(2*np.pi)) - t/2 - np.pi/8 + 1/(48*t) + 7/(5760*t**3)

z = decode(FN)
u = theta(z)/np.pi
c = np.floor(u).astype(np.int64)
c0 = int(c[0]); c = c - c0
M = int(c[-1]) + 1
n_c = np.bincount(c, minlength=M).astype(np.int64)
d = n_c - 1
h = np.cumsum(d)

# e_k：第 k 颗零点相对第 k 格的位置
e = c - np.arange(c.size)
res = {}
res['段'] = 'zeros_%s.dat' % TAG
res['零点数'] = int(z.size)
res['t区间'] = [float(z[0]), float(z[-1])]
res['格数'] = M
res['n_c分布'] = {int(k): int(v) for k, v in zip(*np.unique(n_c, return_counts=True))}
res['sum_d'] = int(d.sum())
res['h末'] = int(h[-1])
res['max_h'] = int(np.abs(h).max())
res['h取值'] = {int(k): int(v) for k, v in zip(*np.unique(h, return_counts=True))}
res['e取值'] = {int(k): int(v) for k, v in zip(*np.unique(e, return_counts=True))}
res['max_e'] = int(np.abs(e).max())

# (h,d) 联合表：h_c 取 {-1,0,1}，d 取 {-2..+2}；看四个零格
Hs = [-1, 0, 1]; Ds = [-2, -1, 0, 1, 2]
tab = np.zeros((3, 5), dtype=np.int64)
hh = h[:-1]; dd = d[1:]
ok = (hh >= -1) & (hh <= 1) & (dd >= -2) & (dd <= 2)
for a, hv in enumerate(Hs):
    for b, dv in enumerate(Ds):
        tab[a, b] = int(np.sum(ok & (hh == hv) & (dd == dv)))
res['hd表'] = {f'{hv},{dv}': int(tab[a, b]) for a, hv in enumerate(Hs) for b, dv in enumerate(Ds)}
zero_cells = [(-1, -1), (0, 2), (1, 1), (1, 2)]
res['四零格计数'] = {f'{a},{b}': int(tab[Hs.index(a), Ds.index(b)]) for a, b in zero_cells}

# 对照：同一批 d 只重排次序（打乱）
rng = np.random.default_rng(20261225)
shuf_max = []
for _ in range(5):
    ds = rng.permutation(d)
    hs = np.cumsum(ds)
    shuf_max.append(int(np.abs(hs).max()))
res['打乱max_h五次'] = shuf_max

# 枯端点复跑：四零格封 0、其余一律均匀，逐步走
def simulate(trials=6, seed=7):
    r = np.random.default_rng(seed)
    allowed = np.zeros((3, 5), dtype=bool)
    allowed[:, :] = (tab > 0)
    for a, b in zero_cells:
        allowed[Hs.index(a), Ds.index(b)] = False
    # 每行的允许集合（h 必须留在 {-1,0,1} 内）
    opts = []
    for a, hv in enumerate(Hs):
        cand = [Ds[b] for b in range(5) if allowed[a, b] and hv + Ds[b] in Hs]
        opts.append(cand)
    out = []
    for _ in range(trials):
        hv = 0; mx = 0
        choose = r.integers(0, 4, size=M)
        for i in range(M):
            if i > 0:
                o = opts[Hs.index(hv)]
                if not o:
                    mx = 99; break
                hv += o[int(choose[i]) % len(o)]
            mx = max(mx, abs(hv))
        out.append(mx)
    return out
res['枯萎四零格max_h六次'] = simulate()

print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open('时序伪影_设定_读数_2026-12-25.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for fp in ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
           '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
           '/usr/share/fonts/truetype/arphic/uming.ttc']:
    try:
        font_manager.fontManager.addfont(fp)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
        break
    except Exception:
        continue

fig, ax = plt.subplots(2, 2, figsize=(13.5, 8.4))
step = max(1, M//20000)

a0 = ax[0, 0]
W = min(1200, M)
a0.step(np.arange(W), h[:W], where='post', lw=0.9, color='#1a6fb5')
a0.axhline(1, ls='--', lw=0.8, color='#c0392b'); a0.axhline(-1, ls='--', lw=0.8, color='#c0392b')
a0.set_title('A 原序（前 %d 格放大）：h 只在 {−1,0,1}；全段 max|h|=%d' % (W, res['max_h']), fontsize=11)
a0.set_xlabel('格号 c'); a0.set_ylabel('h_c')
a0.set_ylim(-2.2, 2.2)

a1 = ax[0, 1]
ds = rng.permutation(d); hs = np.cumsum(ds)
a1.plot(np.arange(0, M, step), hs[::step], lw=0.7, color='#7f8c8d')
a1.axhline(1, ls='--', lw=0.8, color='#c0392b'); a1.axhline(-1, ls='--', lw=0.8, color='#c0392b')
a1.set_title('B 同一批 d 只重排次序：h 走散（max|h|=%d）' % shuf_max[0], fontsize=11)
a1.set_xlabel('同一格数'); a1.set_ylabel('h_c')

a2 = ax[1, 0]
ks = sorted(res['n_c分布'].keys())
a2.bar([str(k) for k in ks], [res['n_c分布'][k] for k in ks], color='#2e8b57')
a2.set_title('C 格容量 n_c 的分布（一格一颗 %0.2f%%）'
             % (100.0*res['n_c分布'].get(1, 0)/M), fontsize=11)
a2.set_xlabel('n_c（格内零点数）'); a2.set_ylabel('格数')
a2.set_yscale('log')

a3 = ax[1, 1]
im = a3.imshow(tab, cmap='Oranges', aspect='auto')
a3.set_xticks(range(5)); a3.set_xticklabels([str(x) for x in Ds])
a3.set_yticks(range(3)); a3.set_yticklabels([str(x) for x in Hs])
a3.set_xlabel('d = n_c − 1（下一格的电荷）'); a3.set_ylabel('h（当前净高）')
for a in range(3):
    for b in range(5):
        a3.text(b, a, str(tab[a, b]), ha='center', va='center', fontsize=9,
                color='white' if tab[a, b] > tab.max()*0.5 else 'black')
for x, y in zero_cells:
    a3.plot(Ds.index(y), Hs.index(x), marker='o', ms=17, mfc='none', mec='#c0392b', mew=2.2)
    a3.text(Ds.index(y), Hs.index(x), '0', ha='center', va='center',
            fontsize=10, color='#c0392b', fontweight='bold')
a3.set_title('D (h,d) 联合表：红圈四格恒零（枯萎终点）', fontsize=11)

plt.tight_layout()
plt.savefig('时序伪影_设定_四面板_2026-12-25.png', dpi=150)
print('图已出：时序伪影_设定_四面板_2026-12-25.png')

# ---------- 图二：退化后的残留 = e 的一次抖动 ----------
fig2, bx = plt.subplots(1, 2, figsize=(13.5, 4.2))
W2 = min(1600, e.size)
bx[0].step(np.arange(W2), e[:W2], where='post', lw=0.9, color='#8e44ad')
bx[0].axhline(1, ls='--', lw=0.8, color='#c0392b'); bx[0].axhline(-1, ls='--', lw=0.8, color='#c0392b')
bx[0].set_ylim(-2.2, 2.2)
bx[0].set_title('E 退化后的残留：e_k 一次抖动（前 %d 颗），全段 max|e|=%d' % (W2, res['max_e']), fontsize=11)
bx[0].set_xlabel('第 k 颗零点'); bx[0].set_ylabel('e_k = c_k − c_0 − (k−1)')

hv = [res['h取值'].get(k, 0) for k in (-1, 0, 1)]
ev = [res['e取值'].get(k, 0) for k in (-1, 0, 1)]
xx = np.arange(3); w = 0.38
bx[1].bar(xx - w/2, hv, w, label='h_c 计数', color='#1a6fb5')
bx[1].bar(xx + w/2, ev, w, label='e_k 计数', color='#8e44ad')
bx[1].set_xticks(xx); bx[1].set_xticklabels(['−1', '0', '+1'])
bx[1].set_title('F 同一偏差的正反两读：h 与 e 的 ±1 计数互换', fontsize=11)
bx[1].set_ylabel('计数'); bx[1].legend()
for i in range(3):
    bx[1].text(xx[i]-w/2, hv[i], str(hv[i]), ha='center', va='bottom', fontsize=8)
    bx[1].text(xx[i]+w/2, ev[i], str(ev[i]), ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig('时序伪影_空位符_2026-12-25.png', dpi=150)
print('图已出：时序伪影_空位符_2026-12-25.png')
