# -*- coding: utf-8 -*-
# 82 · 零点侧 <r~>(L) 低段细曲线——双表重出件（2026-12-25，珩）
#
# 缘由：原件 `82_零点低段细曲线_2026-12-19.py` 是三表交叉，其中 `zeros_hybrid.npy` 不在仓
#       （该表不可精确重建，见批次 README §5.4），整个脚本因此跑不起来。
#       但同批 `82_零点低段细曲线_结果_2026-12-19.json` 里，L=4→6 各箱的
#       `zeros_hybrid` 与 `zeros_odlyzko_2M`、`zeros_odlyzko_1e5` 读数逐箱完全相同——
#       说明 hybrid 低段就是这两批 Odlyzko 数。于是低段曲线可以只用仓内两表重出。
#
# 口径（照原件，不另立）：展开 u(t)=∫dt·(ln t−ln2π)/2π；间距取正；r~=mean(min/max)；
#   箱界 EDGES 同原件 [4,5,...,13,13.7694]；每箱样本 <50 记 None。
# 判据：本件两表各箱的 n 与 rr 须与结果 json 里同名两列**逐箱全等**。
import numpy as np, math, json

ROOT = '/home/user/Doubao/chats/38450242003439618'
TP = 2*math.pi
GUE, POI = 0.5996, 0.386294
EDGES = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 13.7694]
TABS = {'zeros_odlyzko_2M.npy': None, 'zeros_odlyzko_1e5.npy': None}

def stats(x):
    s = np.diff(x); s = s[s > 0]
    if s.size < 8: return float('nan'), 0
    r = np.minimum(s[1:], s[:-1])/np.maximum(s[1:], s[:-1])
    return float(r.mean()), int(r.size)

def unfold(t):
    L = np.log(t) - math.log(TP)
    return np.concatenate([[0.0], np.cumsum(np.diff(t)*(0.5*(L[:-1]+L[1:]))/TP)])

for f in TABS:
    TABS[f] = np.sort(np.load('%s/%s' % (ROOT, f)).ravel().astype(np.float64))

rows = []
for k in range(len(EDGES)-1):
    a, b = EDGES[k], EDGES[k+1]
    rec = {'L': [a, b]}
    for f, t in TABS.items():
        L = np.log(t) - math.log(TP)
        i0 = int(np.searchsorted(L, a, 'left')); i1 = min(int(np.searchsorted(L, b, 'right')), L.size)
        if i1-i0 < 50:
            rec[f] = None; continue
        m, n = stats(unfold(t[i0:i1]))
        rec[f] = {'n': int(i1-i0), 'rr': round(m, 5), '比值数': n}
    rows.append(rec)

ref = json.load(open('%s/脚本/82_12-19批次_2026-12-19/82_零点低段细曲线_结果_2026-12-19.json' % ROOT, encoding='utf-8'))['箱']
bad = 0; checked = 0
print('%6s %6s | %-22s | %-22s' % ('L下', 'L上', '2M(n, rr)', '1e5(n, rr)'))
for r, o in zip(rows, ref):
    cells = []
    for f in TABS:
        cur, old = r[f], o.get(f)
        same = (cur is None and old is None) or (
            cur is not None and old is not None and cur['n'] == old['n'] and cur['rr'] == old['rr'])
        checked += 1; bad += 0 if same else 1
        cells.append('%7d %.5f %s' % (cur['n'], cur['rr'], '✓' if same else '✗') if cur else '     ——      ')
    print('%6.2f %6.2f | %-22s | %-22s' % (r['L'][0], r['L'][1], cells[0], cells[1]))

print('对照结果：%d 箱×2 表 = %d 格，不符 %d 格' % (len(rows), checked, bad))
json.dump({'说明': '低段细曲线双表重出（不含 hybrid；hybrid 不在仓且不可精确重建）',
           'GUE_ref': GUE, 'Poisson_ref': POI, '箱': rows},
          open('%s/82_零点低段细曲线_双表重出_结果_2026-12-25.json' % ROOT, 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('written 82_零点低段细曲线_双表重出_结果_2026-12-25.json')
