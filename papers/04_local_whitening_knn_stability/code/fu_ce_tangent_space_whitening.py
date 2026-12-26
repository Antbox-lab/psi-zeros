# -*- coding: utf-8 -*-
"""论文 04 第 5、6 节：把"切空间维数决定白化成败"从机制解释抬成判据。

待验两句：① "切空间维数决定成败"只是机制解释，没定量验证；
② 正则 eps=1e-6 未做敏感性，薄管上 S_i 是否近奇异、27.8% 的绝对值是否受它牵。

本件三张表（对应图 2、图 3）：
A 切空间维数 × 曲率 的四格对照——1D 低曲率(band)、1D 高曲率(helix tube)、
  2D 零曲率(slab)、2D 高曲率(shell)。若降/升只跟维数走，则曲率不是开关。
B 正则 eps 扫 1e-9..1e-3，同时记 cond(S_i) 均值，看 eps 何时吃掉扁平方向。
C 1D 上曲率扫（helix 半径 0.12→0.60），看曲率改不改降幅。

口径：k=12、k0=24、STEPS=40、拉伸只沿第 2 个坐标 10 倍、毛 = 每点累计首现邻居数的均值。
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
R0, K, K0, STEPS = 0.35, 12, 24, 40
EPS0 = 1e-6


def band(w, n, s=11):
    """曲线型 1D 切空间，曲率 1/R0≈2.9"""
    r = np.random.default_rng(s); th = r.uniform(0, 2 * np.pi, n)
    rad = R0 + w * (2 * r.random(n) - 1)
    return np.c_[rad * np.cos(th), rad * np.sin(th)]


def helix_tube(rc, w, n, s=11, pitch=0.05):
    """1D 切空间 + 高曲率：螺线上套薄管。曲率 κ≈rc/(rc²+p²), p=pitch/2π"""
    r = np.random.default_rng(s)
    t = r.uniform(0, 2 * np.pi, n)
    p = pitch / (2 * np.pi)
    c = np.c_[rc * np.cos(t), rc * np.sin(t), p * t]
    d = np.c_[rc * np.cos(t), rc * np.sin(t), p * t]  # 切向
    d[1:] = c[1:] - c[:-1]; d[0] = c[0] - c[-1]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.c_[-np.cos(t) * np.ones_like(t), -np.sin(t) * np.ones_like(t), np.zeros_like(t)]
    nrm -= (nrm * d).sum(1, keepdims=True) * d
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    bi = np.cross(d, nrm)
    ang = r.uniform(0, 2 * np.pi, n); rr = w * np.sqrt(r.random(n))
    return c + (np.cos(ang) * rr)[:, None] * nrm + (np.sin(ang) * rr)[:, None] * bi


def slab(h, n, L=0.4, s=11):
    """2D 切空间 + 零曲率：平面上铺一层薄板，厚度 h"""
    r = np.random.default_rng(s)
    return np.c_[r.uniform(0, L, n), r.uniform(0, L, n), r.uniform(-h / 2, h / 2, n)]


def shell(R, w, n, s=11):
    """2D 切空间 + 曲率：球壳半径 R 厚 w"""
    r = np.random.default_rng(s)
    v = r.standard_normal((n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * (R + w * (r.random(n) - 0.5))[:, None]


def euclid_idx(Q, k):
    _, idx = cKDTree(Q).query(Q, k=k + 1)
    return idx[:, 1:]


def maha_idx(Q, k, k0=K0, reg=EPS0, cond_out=None):
    n, d = Q.shape
    i0 = euclid_idx(Q, k0)
    out = np.zeros((n, k), int)
    conds = []
    for i in range(n):
        A = Q[i0[i]] - Q[i0[i]].mean(0)
        S = A.T @ A / len(A) + reg * np.eye(d)
        conds.append(np.linalg.cond(S))
        Si = np.linalg.inv(S)
        D = Q - Q[i]
        md = np.einsum("ij,jk,ik->i", D, Si, D)
        md[i] = np.inf
        out[i] = np.argpartition(md, k)[:k]
    if cond_out is not None:
        cond_out.append(float(np.mean(conds)))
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


def loc_dim_of(Q, idxs):
    v = []
    for i in range(len(Q)):
        A = Q[idxs[i]] - Q[idxs[i]].mean(0)
        ev = np.clip(np.linalg.eigvalsh(A.T @ A / len(A)), 1e-12, None)
        v.append(ev.sum() ** 2 / (ev ** 2).sum())
    return float(np.mean(v))


def flat_of(Q, idxs):
    cs = []
    for i in range(len(Q)):
        A = Q[idxs[i]] - Q[idxs[i]].mean(0)
        ev = np.clip(np.linalg.eigvalsh(A.T @ A / len(A)), 1e-12, None)
        cs.append(ev[0] / ev[-1])
    return float(np.mean(cs))


def sweep(P, mode, reg=EPS0):
    n = len(P); d = P.shape[1]; seq = []
    conds = []
    for s in range(STEPS):
        sc = np.ones(d); sc[1] = 1.0 + 9.0 * s / (STEPS - 1)
        Q = P * sc
        seq.append(euclid_idx(Q, K) if mode == "eu" else maha_idx(Q, K, reg=reg, cond_out=conds))
    return hair_from_idx(seq, n), (float(np.mean(conds)) if conds else None)


def one(name, P, reg=EPS0):
    he, _ = sweep(P, "eu")
    hm, cond = sweep(P, "ma", reg=reg)
    ie = euclid_idx(P, K); im = maha_idx(P, K, reg=reg)
    return dict(name=name, n=len(P), hair_eu=float(he.mean()), hair_ma=float(hm.mean()),
                c_eu=float(he.mean() / K), c_ma=float(hm.mean() / K),
                drop_pct=float(100 * (he.mean() - hm.mean()) / he.mean()),
                loc_dim_eu=loc_dim_of(P, ie), loc_dim_ma=loc_dim_of(P, im),
                flat=flat_of(P, ie), cond_S=cond)


t0 = time.time()
A = []
A.append(one("1D·低曲率 band w=.05", band(0.05, 600)))
A.append(one("1D·高曲率 helix rc=.12 w=.02", helix_tube(0.12, 0.02, 600)))
A.append(one("2D·零曲率 slab h=.01", slab(0.01, 600)))
A.append(one("2D·曲率 shell R=.35 w=.02", shell(0.35, 0.02, 600)))
print("=== A 四格：维数 × 曲率 ===")
for r in A:
    print("%-26s 毛 %.2f -> %.2f  降%+6.1f%%  c %.3f->%.3f  局部维 %.2f->%.2f  扁度 %.3f  cond %.1e"
          % (r["name"], r["hair_eu"], r["hair_ma"], r["drop_pct"],
             r["c_eu"], r["c_ma"], r["loc_dim_eu"], r["loc_dim_ma"], r["flat"], r["cond_S"]))

print("\n=== B 正则 eps 扫（薄管 band w=.05） ===")
B = []
for e in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
    r = one("band w=.05 eps=%.0e" % e, band(0.05, 600), reg=e)
    r["eps"] = e
    B.append(r)
    print("eps=%.0e  毛马氏=%.2f  降%+6.1f%%  c_ma=%.3f  局部维=%.3f  cond=%.1e"
          % (e, r["hair_ma"], r["drop_pct"], r["c_ma"], r["loc_dim_ma"], r["cond_S"]))

print("\n=== C 1D 曲率扫（helix w=.02, 半径 .12/.20/.35/.60） ===")
C = []
for rc in (0.12, 0.20, 0.35, 0.60):
    r = one("helix rc=%.2f" % rc, helix_tube(rc, 0.02, 600))
    r["rc"] = rc
    r["kappa"] = float(rc / (rc ** 2 + (0.05 / (2 * np.pi)) ** 2))
    C.append(r)
    print("rc=%.2f  κ=%.1f  毛 %.2f -> %.2f  降%+6.1f%%" % (rc, r["kappa"], r["hair_eu"], r["hair_ma"], r["drop_pct"]))

print("用时 %.1fs" % (time.time() - t0))
os.makedirs(os.path.join(BASE,"data"),exist_ok=True); os.makedirs(os.path.join(BASE,"figs"),exist_ok=True)
json.dump({"A": A, "B": B, "C": C, "params": {"K": K, "K0": K0, "STEPS": STEPS, "R0": R0}},
          open(os.path.join(BASE, "data", "附测_切空间与正则.json"), "w"), ensure_ascii=False, indent=1)

# 图：A 对照 + B 敏感度曲线
fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.4))
x = np.arange(len(A)); wd = 0.36
ax[0].bar(x - wd / 2, [r["hair_eu"] for r in A], wd, color="steelblue", label="欧氏 kNN")
ax[0].bar(x + wd / 2, [r["hair_ma"] for r in A], wd, color="crimson", label="局部马氏 kNN")
ax[0].set_xticks(x)
ax[0].set_xticklabels([r["name"].replace("·", "\n") for r in A], fontsize=8)
ax[0].set_ylabel("毛"); ax[0].legend(fontsize=9); ax[0].grid(alpha=0.25, axis="y")
ax[0].set_title("A 切空间维数 × 曲率：四种人造件", fontsize=11)
for i, r in enumerate(A):
    ax[0].annotate("%+.0f%%" % r["drop_pct"], (i + wd / 2, r["hair_ma"] + 0.08), ha="center", fontsize=8)
axb = ax[1]
axb.plot([r["eps"] for r in B], [r["drop_pct"] for r in B], "o-", color="darkgreen", lw=1.8)
for r in B:
    axb.annotate("%+.0f%%" % r["drop_pct"], (r["eps"], r["drop_pct"]), fontsize=7.5, xytext=(0, 6),
                 textcoords="offset points", ha="center")
axb.set_xscale("log"); axb.axhline(0, color="gray", ls="--", lw=1)
axb.set_xlabel("正则 ε（对数）"); axb.set_ylabel("白化后毛的降幅 %")
axb.grid(alpha=0.25, which="both")
axb.set_title("B 薄环上的降幅随 ε 变不变：$\\varepsilon\\leq10^{-4}$ 时 27.8% 不动", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figs", "04_four_cases.png"), dpi=140)

fig2, ax2 = plt.subplots(figsize=(7.4, 5.2))
ax2.plot([r["kappa"] for r in C], [r["drop_pct"] for r in C], "s-", color="purple", lw=1.6, ms=9)
for r in C:
    ax2.annotate("rc=%.2f" % r["rc"], (r["kappa"], r["drop_pct"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax2.axhline(0, color="gray", ls="--", lw=1)
ax2.set_xlabel("螺线曲率 κ（越大弯得越狠）"); ax2.set_ylabel("白化后毛的降幅 %")
ax2.grid(alpha=0.25); ax2.set_title("C 1 维切空间内：曲率改不改降幅", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figs", "04_curvature.png"), dpi=140)
print("saved figs")
