#!/usr/bin/env python3
"""Visualise matrix-multiplication benchmark results (bench.csv).

Usage:  python matmul_plots.py bench.csv [output_dir]
Needs:  pandas, numpy, matplotlib

Expected columns: method, threads, block, M, K, N, t_median, t_std, rel_fro,
and optionally `aux` (tuning parameter used by `packed` / `treg`).
All runs are square (n x n x n).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

csv = sys.argv[1] if len(sys.argv) > 1 else "bench.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "plots")
out.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Load + clean
# --------------------------------------------------------------------------
df = pd.read_csv(csv)
if "aux" not in df:
    df["aux"] = 0
df = df[df.method != "_transpose_serial"].copy()      # helper row, not a matmul
df["n"] = df["K"]
# Recompute GFLOPS from median time (robust to inf values from coarse timers).
df["gflops"] = np.where(df.t_median > 0, 2.0 * df.M * df.K * df.N / df.t_median / 1e9, np.nan)
RELIABLE_MIN_N = 500          # tiny sizes are timer-limited; drop them from GFLOPS plots
big = df[df.n >= RELIABLE_MIN_N]
sizes = sorted(big.n.unique())
THREADS = sorted(df.threads.unique())
MAXT = max(THREADS)

PARALLEL = [m for m in ["openmp", "openmp_transpose", "hybrid_parallel",
                        "hybrid_transposed", "treg", "packed"] if m in df.method.unique()]
ORDER = [m for m in ["naive", "transposed", "blocked", "blocked_transpose", "simd",
                     "simd_transpose", "simd_transpose_blocked", "openmp",
                     "openmp_transpose", "hybrid_parallel", "hybrid_transposed",
                     "treg", "packed"] if m in df.method.unique()]
ORDER += [m for m in df.method.unique() if m not in ORDER]
cmap = plt.get_cmap("tab20")
COL = {m: cmap(i) for i, m in enumerate(ORDER)}

plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "font.size": 10,
})

def best_per(group_cols, data=None):
    """Row with the highest GFLOPS for each group (i.e. the best configuration)."""
    data = big if data is None else data
    idx = data.groupby(group_cols)["gflops"].idxmax()
    return data.loc[idx.dropna()]

def cfg(r):
    parts = []
    if r.threads > 1: parts.append(f"{int(r.threads)}T")
    if r.block: parts.append(f"blk {int(r.block)}")
    if r.aux: parts.append(f"aux {int(r.aux)}")
    return "  (" + ", ".join(parts) + ")" if parts else ""

def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / name)

b = best_per(["method", "n"])

# 1. Best GFLOPS per method vs matrix size (log y: methods span >2 orders of magnitude)
fig, ax = plt.subplots(figsize=(10, 6))
pos = {n: i for i, n in enumerate(sizes)}
for m in ORDER:
    d = b[b.method == m].sort_values("n")
    ax.plot(d.n.map(pos), d.gflops, marker="o", ms=4, lw=2, color=COL[m], label=m)
ax.set_yscale("log")
ax.set_xticks(range(len(sizes))); ax.set_xticklabels(sizes)
ax.set_xlabel("Matrix size n (n x n x n)"); ax.set_ylabel("GFLOPS, log scale (best config per method)\n(↑ higher is better)")
ax.set_title("Throughput vs matrix size")
ax.legend(ncol=2, fontsize=8, frameon=False)
save(fig, "1_gflops_vs_size.png")

# 2. Ranking at the largest sizes
big_sizes = sizes[-2:] if len(sizes) >= 2 else sizes
fig, axes = plt.subplots(1, len(big_sizes), figsize=(7 * len(big_sizes), 6.5), sharex=True)
axes = np.atleast_1d(axes)
for ax, n in zip(axes, [sizes[-3], sizes[-1]] if len(sizes) >= 3 else big_sizes):
    d = b[b.n == n].sort_values("gflops")
    ax.barh(d.method, d.gflops, color=[COL[m] for m in d.method])
    for y, (_, r) in enumerate(d.iterrows()):
        ax.text(r.gflops + 3, y, f"{r.gflops:.1f}{cfg(r)}", va="center", fontsize=8)
    ax.set_title(f"n = {n}"); ax.set_xlabel("GFLOPS  (→ higher is better)"); ax.grid(axis="y", alpha=0)
    ax.set_xlim(0, b.gflops.max() * 1.35)
fig.suptitle("Method ranking at large sizes (best thread/block/aux config)", fontweight="bold")
save(fig, "2_ranking_large_sizes.png")

# 3. Heatmap method x size
pv = b.pivot(index="method", columns="n", values="gflops").reindex(ORDER)
fig, ax = plt.subplots(figsize=(9, 6.5))
im = ax.imshow(pv.values, aspect="auto", cmap="viridis", norm=LogNorm(vmin=np.nanmin(pv.values), vmax=np.nanmax(pv.values)))
ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns)
ax.set_yticks(range(len(pv.index))); ax.set_yticklabels(pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v < np.nanmax(pv.values) ** 0.5 * np.nanmin(pv.values) ** 0.5 * 3 else "black")
ax.grid(False); ax.set_xlabel("Matrix size n")
ax.set_title("Best GFLOPS: method x size (log colour scale; blank = not run)")
fig.colorbar(im, ax=ax, label="GFLOPS (higher is better)")
save(fig, "3_heatmap_method_size.png")

# 4. Thread scaling (speedup vs own 1-thread run, best block/aux config at each thread count)
scale_sizes = [s for s in [1024, 2048, 4096] if s in sizes] or sizes[-3:]
fig, axes = plt.subplots(1, len(scale_sizes), figsize=(5.5 * len(scale_sizes), 5), sharey=True)
axes = np.atleast_1d(axes)
for ax, n in zip(axes, scale_sizes):
    for m in PARALLEL:
        t = big[(big.method == m) & (big.n == n)].groupby("threads")["gflops"].max()
        if 1 in t.index and len(t) > 1:
            ax.plot(t.index, t / t.loc[1], marker="o", lw=2, color=COL[m], label=m)
    ax.plot([1, MAXT], [1, MAXT], "k--", lw=1, label="ideal")
    ax.set_xticks(THREADS); ax.set_title(f"n = {n}"); ax.set_xlabel("Threads")
axes[0].set_ylabel("Speedup vs own 1-thread run\n(↑ higher is better)\n(closer to dashed ideal line = better)"); axes[0].legend(fontsize=8, frameon=False)
fig.suptitle("Thread scaling (best block/aux config at each thread count)", fontweight="bold")
save(fig, "4_thread_scaling.png")

# 5. Absolute GFLOPS and parallel efficiency at one size
n = 4096 if 4096 in sizes else sizes[-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for m in PARALLEL:
    t = big[(big.method == m) & (big.n == n)].groupby("threads")["gflops"].max()
    axes[0].plot(t.index, t, marker="o", lw=2, color=COL[m], label=m)
    if 1 in t.index:
        axes[1].plot(t.index, t / t.loc[1] / t.index * 100, marker="o", lw=2, color=COL[m])
axes[0].set_yscale("log"); axes[0].set_ylabel("GFLOPS (log scale)\n(↑ higher is better)"); axes[0].legend(fontsize=8, frameon=False)
axes[1].set_ylabel("Parallel efficiency (%)\n(↑ higher is better)\n(100% = perfect scaling)"); axes[1].axhline(100, color="k", ls="--", lw=1)
for a in axes:
    a.set_xticks(THREADS); a.set_xlabel("Threads")
fig.suptitle(f"Absolute throughput and parallel efficiency at n = {n}", fontweight="bold")
save(fig, "5_threads_absolute_efficiency.png")

# 6. Block size x threads heatmaps for blocked-parallel methods (best aux if any)
blk_methods = [m for m in ["hybrid_parallel", "hybrid_transposed", "treg", "packed"] if m in df.method.unique()]
n = 4096 if 4096 in sizes else sizes[-1]
fig, axes = plt.subplots(1, len(blk_methods), figsize=(5.2 * len(blk_methods), 4.8))
axes = np.atleast_1d(axes)
for ax, m in zip(axes, blk_methods):
    d = big[(big.method == m) & (big.n == n)]
    p = d.pivot_table(index="threads", columns="block", values="gflops", aggfunc="max")
    im = ax.imshow(p.values, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(p.columns))); ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p.index))); ax.set_yticklabels(p.index)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            if np.isfinite(p.values[i, j]):
                ax.text(j, i, f"{p.values[i, j]:.0f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_title(m); ax.set_xlabel("Block size"); ax.set_ylabel("Threads"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="GFLOPS (higher is better)")
fig.suptitle(f"Block size x threads, n = {n} (best over aux where applicable)", fontweight="bold")
save(fig, "6_block_threads_heatmap.png")

# 7. Block size vs GFLOPS across matrix sizes at max threads
fig, axes = plt.subplots(1, len(blk_methods), figsize=(5.2 * len(blk_methods), 4.8))
axes = np.atleast_1d(axes)
pc = plt.get_cmap("plasma")
for ax, m in zip(axes, blk_methods):
    d = big[(big.method == m) & (big.threads == MAXT)]
    for i, s in enumerate(sizes):
        g = d[d.n == s].groupby("block")["gflops"].max()
        if len(g):
            ax.plot(g.index, g.values, marker="o", lw=1.8, color=pc(i / max(len(sizes) - 1, 1)), label=f"n={s}")
    ax.set_xscale("log", base=2)
    blocks_here = sorted(d.block.unique())
    ax.set_xticks(blocks_here); ax.set_xticklabels(blocks_here, rotation=45)
    ax.minorticks_off()
    ax.set_title(f"{m} ({MAXT} threads)"); ax.set_xlabel("Block size")
axes[0].set_ylabel("GFLOPS\n(↑ higher is better)"); axes[-1].legend(fontsize=7, frameon=False)
save(fig, "7_block_size_by_n.png")

# 8. Power-of-two (1024) vs non-power-of-two (1000): cache-aliasing sensitivity
if {1000, 1024} <= set(sizes):
    ms = [m for m in ORDER if {1000, 1024} <= set(b[b.method == m].n)]
    v1000 = [b[(b.method == m) & (b.n == 1000)].gflops.iloc[0] for m in ms]
    v1024 = [b[(b.method == m) & (b.n == 1024)].gflops.iloc[0] for m in ms]
    x = np.arange(len(ms))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].bar(x - 0.2, v1000, 0.4, label="n = 1000", color="#6baed6")
    axes[0].bar(x + 0.2, v1024, 0.4, label="n = 1024", color="#08519c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(ms, rotation=35, ha="right")
    axes[0].set_yscale("log"); axes[0].set_ylabel("GFLOPS (log, best config)\n(↑ higher is better)")
    axes[0].set_title("n = 1000 vs n = 1024"); axes[0].legend(frameon=False)
    ratio = np.array(v1024) / np.array(v1000)
    axes[1].barh(ms, (ratio - 1) * 100, color=["#d62728" if r < 1 else "#2ca02c" for r in ratio])
    axes[1].axvline(0, color="k", lw=1); axes[1].set_xlabel("Change at n=1024 vs n=1000 (%)\n(red = slower at power-of-two size)")
    axes[1].set_title("Power-of-two penalty"); axes[1].grid(axis="y", alpha=0)
    save(fig, "8_pow2_vs_nonpow2.png")

# 9. Accuracy
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].boxplot([df[df.method == m].rel_fro.values for m in ORDER], vert=False, patch_artist=True,
                boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color="k"))
axes[0].set_yticks(range(1, len(ORDER) + 1)); axes[0].set_yticklabels(ORDER)
axes[0].set_xlabel("Relative Frobenius error vs reference\n(← lower is better)")
axes[0].set_title("Error distribution per method (all configs)")
for m in ORDER:
    d = df[df.method == m].groupby("n").rel_fro.mean()
    axes[1].plot(range(len(d)), d.values, marker="o", ms=3, color=COL[m], label=m)
    xt = d.index
axes[1].set_xticks(range(len(sizes))); axes[1].set_xticklabels(sizes)
axes[1].set_xlabel("n"); axes[1].set_ylabel("mean rel_fro\n(↓ lower is better)"); axes[1].set_title("Error vs matrix size")
axes[1].legend(fontsize=7, ncol=2, frameon=False)
save(fig, "9_accuracy.png")

# 10. Timing variability
v = big.copy(); v["cv"] = v.t_std / v.t_median * 100
ms = [m for m in ORDER if m in v.method.unique()]
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.boxplot([v[v.method == m].cv.dropna().values for m in ms], patch_artist=True,
           boxprops=dict(facecolor="#fdd0a2"), medianprops=dict(color="k"))
ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels(ms, rotation=35, ha="right")
ax.set_ylabel("Std / median time (%)\n(↓ lower is better)"); ax.set_title("Run-to-run timing noise per method")
save(fig, "10_timing_variability.png")

# 11. packed / treg tuning: block x aux at max threads, largest size
tune = [m for m in ["packed", "treg"] if m in df.method.unique() and (df[df.method == m].aux > 0).any()]
if tune:
    n = sizes[-1]
    fig, axes = plt.subplots(1, len(tune), figsize=(5.8 * len(tune), 4.8))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, tune):
        d = big[(big.method == m) & (big.n == n) & (big.threads == MAXT)]
        p = d.pivot_table(index="aux", columns="block", values="gflops", aggfunc="max")
        im = ax.imshow(p.values, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(p.columns))); ax.set_xticklabels(p.columns)
        ax.set_yticks(range(len(p.index))); ax.set_yticklabels(p.index)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.values[i, j]:.0f}", ha="center", va="center", color="white", fontsize=9)
        ax.set_title(m); ax.set_xlabel("Block size"); ax.set_ylabel("aux parameter"); ax.grid(False)
        fig.colorbar(im, ax=ax, label="GFLOPS (higher is better)")
    fig.suptitle(f"Tuning: block size x aux, n = {n}, {MAXT} threads", fontweight="bold")
    save(fig, "11_packed_treg_tuning.png")

# 12. Fair comparison: best single-thread vs best multi-thread per method at the largest size
n = sizes[-1]
s1 = best_per(["method"], big[(big.n == n) & (big.threads == 1)]).set_index("method").gflops
sm = best_per(["method"], big[(big.n == n)]).set_index("method").gflops
ms = [m for m in ORDER if m in sm.index]
x = np.arange(len(ms))
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(x - 0.2, [s1.get(m, np.nan) for m in ms], 0.4, label="best 1 thread", color="#9ecae1")
ax.bar(x + 0.2, [sm[m] for m in ms], 0.4, label=f"best overall (up to {MAXT} threads)", color="#08519c")
ax.set_yscale("log"); ax.set_ylabel("GFLOPS (log scale)\n(↑ higher is better)")
ax.set_xticks(x); ax.set_xticklabels(ms, rotation=35, ha="right")
ax.set_title(f"Single-thread vs multi-thread, n = {n}"); ax.legend(frameon=False)
save(fig, "12_single_vs_multi_thread.png")

# Summary table
top = best_per(["method"]).sort_values("gflops", ascending=False)
print(top[["method", "n", "threads", "block", "aux", "gflops", "t_median"]].to_string(index=False))
