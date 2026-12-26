# -*- coding: utf-8 -*-
"""论文 04 图 5／第 6 节：k0 敏感度，局部协方差的邻域数从 12 扫到 48。

口径：k=12、STEPS=40、只沿第 2 个坐标拉伸 10 倍、毛 = 每点累计首现邻居数的均值。
本脚本只换 maha 里估协方差用的 k0，不动 k 与帧。
"""
import json, os, time
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "Noto Serif CJK SC"
matplotlib.rcParams["font.sans-serif"] = ["Noto Serif CJK SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R0, K, STEPS, EPS = 0.35, 12, 40, 1e-6


def band(w, n, s=11):
    r = np.random.default_rng(s); th = r.uniform(0, 2 * np.pi, n)
    rad = R0 + w * (2 * r.random(n) - 1)
    return np.c_[rad * np.cos(th), rad * np.sin(th)]


def helix_tube(rc, w, n, s=11, pitch=0.05):
    r = np.random.default_rng(s); t = r.uniform(0, 2 * np.pi, n)
    p = pitch / (2 * np.pi)
    c = np.c_[rc * np.cos(t), rc * np.sin(t), p * t]
    d = c.copy()
    d[1:] = c[1:] - c[:-1]; d[0] = c[0] - c[-1]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.c_[-np.cos(t), -np.sin(t), np.zeros_like(t)]
    nrm -= (nrm * d).sum(1, keepdims=True) * d
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    bi = np.cross(d, nrm)
    ang = r.uniform(0, 2 * np.pi, n); rr = w * np.sqrt(r.random(n))
    return c + (np.cos(ang) * rr)[:, None] * nrm + (np.sin(ang) * rr)[:, None] * bi


def slab(h, n, L=0.4, s=11):
    r = np.random.default_rng(s)
    return np.c_[r.uniform(0, L, n), r.uniform(0, L, n), r.uniform(-h / 2, h / 2, n)]


def euclid_idx(Q, k):
    _, idx = cKDTree(Q).query(Q, k=k + 1)
    return idx[:, 1:]


def maha_idx(Q, k, k0, reg=EPS):
    n, d = Q.shape
    i0 = euclid_idx(Q, k0)
    out = np.zeros((n, k), int)
    for i in range(n):
        A = Q[i0[i]] - Q[i0[i]].mean(0)
        Si = np.linalg.inv(A.T @ A / len(A) + reg * np.eye(d))
        D = Q - Q[i]
        md = np.einsum("ij,jk,ik->i", D, Si, D)
        md[i] = np.inf
        out[i] = np.argpartition(md, k)[:k]
    return out


def hair_from_idx(idxs, n):
    seen = [set() for _ in range(n)]; root = np.zeros(n, int); prev = None
    for idx in idxs:
        if prev is None:
            for i in range(n): seen[i] |= set(idx[i].tolist())
        else:
            for i in range(n):
                cur = set(idx[i].tolist())
                root[i] += len((cur - set(prev[i].tolist())) - seen[i]); seen[i] |= cur
        prev = idx
    return root


def sweep(P, mode, k0=None):
    n, d = P.shape; seq = []
    for s in range(STEPS):
        sc = np.ones(d); sc[1] = 1.0 + 9.0 * s / (STEPS - 1)
        Q = P * sc
        seq.append(euclid_idx(Q, K) if mode == "eu" else maha_idx(Q, K, k0))
    return hair_from_idx(seq, n)


t0 = time.time()
CASES = (("1D 薄环 w=.05", band(0.05, 600)),
         ("1D 螺线 rc=.35", helix_tube(0.35, 0.02, 600)),
         ("2D 薄板 h=.01", slab(0.01, 600)))
out = {nm: {"hair_eu": float(sweep(P, "eu").mean())} for nm, P in CASES}
for k0 in (12, 18, 24, 32, 48):
    for nm, P in CASES:
        hm = float(sweep(P, "ma", k0).mean())
        he = out[nm]["hair_eu"]
        out[nm].setdefault("k0", {})[k0] = dict(hair_ma=hm, drop_pct=100 * (he - hm) / he)
        print("k0=%2d  %-14s 毛 %.2f -> %.2f  降%+6.1f%%" % (k0, nm, he, hm, 100 * (he - hm) / he))

os.makedirs(os.path.join(BASE, "data"), exist_ok=True)
os.makedirs(os.path.join(BASE, "figs"), exist_ok=True)
json.dump(out, open(os.path.join(BASE, "data", "附测_k0扫.json"), "w"), ensure_ascii=False, indent=1)

fig, ax = plt.subplots(figsize=(7.6, 5.2))
K0 = [12, 18, 24, 32, 48]
for nm, mk, col in zip([c[0] for c in CASES], "so^", ["steelblue", "purple", "darkgreen"]):
    ys = [out[nm]["k0"][k0]["drop_pct"] for k0 in K0]
    ax.plot(K0, ys, mk + "-", color=col, lw=1.7, ms=9, label=nm)
ax.axhline(0, color="gray", ls="--", lw=1)
ax.axvspan(18, 32, color="gold", alpha=0.15, label="判据成立窗口 [18,32]")
ax.set_xlabel("$k_0$（估局部协方差用的邻域数）"); ax.set_ylabel("白化后毛的降幅 %")
ax.set_xticks(K0); ax.grid(alpha=0.25); ax.legend(fontsize=8.5)
ax.set_title("$k_0$ 的窗口：窗口内 1 维降、2 维不降；$k_0{=}48$ 三件全翻号", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(BASE, "figs", "04_k0_window.png"), dpi=140)
print("用时 %.1fs" % (time.time() - t0))
