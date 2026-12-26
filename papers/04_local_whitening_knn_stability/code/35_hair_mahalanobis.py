# -*- coding: utf-8 -*-
"""论文 04 图1/图4：六组流形上欧氏 vs 局部马氏 kNN 的毛。
口径：k=12、k0=24、STEPS=40，只沿第 2 个坐标拉伸 10 倍，毛 = 每点累计首现邻居数的均值。
做法：每点用它 k0 个欧氏近邻算局部协方差 S_i，按马氏距离 d_M^2=(xj-xi)^T S_i^-1 (xj-xi) 重新取 k 近邻。
这就是"局部白化 kNN"：把局部形状的椭球拉成球，再看邻居是谁。
量三件：欧氏毛 vs 马氏毛；局部维数变化；c 的变化。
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


def band(w, n, s=11):
    r = np.random.default_rng(s); th = r.uniform(0, 2 * np.pi, n)
    rad = R0 + w * (2 * r.random(n) - 1)
    return np.c_[rad * np.cos(th), rad * np.sin(th)]


def torus(w, n, s=11):
    r = np.random.default_rng(s); u = r.uniform(0, 2 * np.pi, n); v = r.uniform(0, 2 * np.pi, n)
    rad = w * np.sqrt(r.random(n))
    return np.c_[(R0 + rad * np.cos(v)) * np.cos(u), (R0 + rad * np.cos(v)) * np.sin(u), rad * np.sin(v)]


def ring4(w, n, s=11):
    r = np.random.default_rng(s); th = r.uniform(0, 2 * np.pi, n)
    v = r.standard_normal((n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    p = v * (w * r.random(n) ** (1 / 3))[:, None]
    return np.c_[(R0 + p[:, 0]) * np.cos(th), (R0 + p[:, 0]) * np.sin(th), p[:, 1], p[:, 2]]


def euclid_idx(Q, k):
    _, idx = cKDTree(Q).query(Q, k=k + 1)
    return idx[:, 1:]


def maha_idx(Q, k, k0=K0, reg=1e-6):
    n, d = Q.shape
    i0 = euclid_idx(Q, k0)
    out = np.zeros((n, k), int)
    for i in range(n):
        A = Q[i0[i]] - Q[i0[i]].mean(0)
        S = A.T @ A / len(A) + reg * np.eye(d)
        Si = np.linalg.inv(S)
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


def loc_dim(Q, k=K):
    tr = cKDTree(Q); _, idx = tr.query(Q, k=k + 1); idx = idx[:, 1:]
    v = []
    for i in range(len(Q)):
        A = Q[idx[i]] - Q[idx[i]].mean(0)
        ev = np.clip(np.linalg.eigvalsh(A.T @ A / len(A)), 1e-12, None)
        v.append(ev.sum() ** 2 / (ev ** 2).sum())
    return float(np.mean(v))


def sweep(P, mode):
    n = len(P); d = P.shape[1]; seq = []
    for s in range(STEPS):
        sc = np.ones(d); sc[1] = 1.0 + 9.0 * s / (STEPS - 1)
        Q = P * sc
        seq.append(euclid_idx(Q, K) if mode == "eu" else maha_idx(Q, K))
    return hair_from_idx(seq, n)


res = []
t0 = time.time()
for nm, gen, w, n in (("2D .05", band, 0.05, 600), ("2D .15", band, 0.15, 600), ("2D .35", band, 0.35, 600),
                      ("3D .15", torus, 0.15, 600), ("3D .35", torus, 0.35, 600),
                      ("4D .35", ring4, 0.35, 600)):
    P = gen(w, n)
    he = sweep(P, "eu"); hm = sweep(P, "ma")
    de, dm = loc_dim(P, K), None
    r = {"name": nm, "n": n, "hair_eu": float(he.mean()), "hair_ma": float(hm.mean()),
         "c_eu": float(he.mean() / K), "c_ma": float(hm.mean() / K),
         "drop_pct": float(100 * (he.mean() - hm.mean()) / he.mean()),
         "std_eu": float(he.std()), "std_ma": float(hm.std()), "loc_dim_eu": de}
    # 马氏后的局部维数：用马氏邻居重算
    idxm = maha_idx(P, K)
    v = []
    for i in range(n):
        A = P[idxm[i]] - P[idxm[i]].mean(0)
        ev = np.clip(np.linalg.eigvalsh(A.T @ A / len(A)), 1e-12, None)
        v.append(ev.sum() ** 2 / (ev ** 2).sum())
    r["loc_dim_ma"] = float(np.mean(v))
    # 局部椭球有多扁：最小/最大特征值比（越小越扁）
    tr = cKDTree(P); _, idx0 = tr.query(P, k=K + 1); idx0 = idx0[:, 1:]
    cs = []
    for i in range(n):
        A = P[idx0[i]] - P[idx0[i]].mean(0)
        ev = np.clip(np.linalg.eigvalsh(A.T @ A / len(A)), 1e-12, None)
        cs.append(ev[0] / ev[-1])
    r["flat_ratio"] = float(np.mean(cs))
    res.append(r)
    print("%-7s 毛欧氏=%.2f 马氏=%.2f 降%+.1f%%  c %.3f->%.3f  局部维 %.3f->%.3f"
          % (nm, he.mean(), hm.mean(), r["drop_pct"], r["c_eu"], r["c_ma"], de, r["loc_dim_ma"]))
    print("        局部椭球扁度 lamb_min/lamb_max = %.5f" % r["flat_ratio"])
print("用时 %.1fs" % (time.time() - t0))
os.makedirs(os.path.join(BASE,"data"),exist_ok=True); os.makedirs(os.path.join(BASE,"figs"),exist_ok=True)
json.dump(res, open(os.path.join(BASE, "data", "35_马氏白化.json"), "w"), ensure_ascii=False, indent=1)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
x = np.arange(len(res)); wd = 0.36
ax[0].bar(x - wd / 2, [r["hair_eu"] for r in res], wd, color="steelblue", label="欧氏 kNN")
ax[0].bar(x + wd / 2, [r["hair_ma"] for r in res], wd, color="crimson", label="局部马氏 kNN")
ax[0].set_xticks(x); ax[0].set_xticklabels([r["name"] for r in res], fontsize=9)
ax[0].set_ylabel("毛"); ax[0].legend(fontsize=9); ax[0].grid(alpha=0.25, axis="y")
ax[0].set_title("A 白化前后：毛降没降", fontsize=11)
for r in res:
    ax[0].annotate("%+.0f%%" % r["drop_pct"], (x[res.index(r)] + wd / 2, r["hair_ma"] + 0.15), ha="center", fontsize=8)
ax[1].scatter([r["hair_eu"] for r in res], [r["hair_ma"] for r in res], s=110, c="purple", edgecolor="k", zorder=3)
lim = [5, max(max(r["hair_eu"] for r in res), max(r["hair_ma"] for r in res)) * 1.15]
ax[1].plot(lim, lim, "k--", lw=1.2, label="不降（马氏=欧氏）")
for r in res:
    ax[1].annotate(r["name"], (r["hair_eu"], r["hair_ma"]), fontsize=8, xytext=(5, -9), textcoords="offset points")
ax[1].set_xlabel("欧氏毛"); ax[1].set_ylabel("马氏毛"); ax[1].legend(fontsize=9); ax[1].grid(alpha=0.25)
ax[1].set_title("B 对角线下方 = 白化让抖动下降", fontsize=11)
fig2, axb = plt.subplots(figsize=(7.2, 5.4))
axb.scatter([r["flat_ratio"] for r in res], [r["drop_pct"] for r in res], s=130, c=[{"2D .05":"steelblue","2D .15":"royalblue","2D .35":"navy","3D .15":"seagreen","3D .35":"darkgreen","4D .35":"purple"}[r["name"]] for r in res], edgecolor="k", zorder=3)
for r in res:
    axb.annotate(r["name"], (r["flat_ratio"], r["drop_pct"]), fontsize=9, xytext=(6, 4), textcoords="offset points")
axb.axhline(0, color="gray", lw=1, ls="--")
axb.set_xscale("log")
axb.set_xlabel("局部椭球扁度 = 最小特征值/最大特征值（对数，越小越扁）")
axb.set_ylabel("白化后毛的降幅 %")
axb.grid(alpha=0.25, which="both")
axb.set_title("扁度与降幅：不成单调关系（最扁两件在零轴下）", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(BASE, "figs", "04_whitening_six_groups.png"), dpi=140)
fig2.tight_layout(); fig2.savefig(os.path.join(BASE, "figs", "04_flatness.png"), dpi=140)
print("saved")
