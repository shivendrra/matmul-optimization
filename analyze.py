"""analyze.py - turn results/bench.csv + results/meta.csv (from bench.c) into paper-ready tables and figures.

Usage:  python analyze.py [--results results] [--baseline blocked]
Outputs (in <results>/): best_per_shape.csv/.tex, correctness.csv, fig_gflops_vs_size.png, fig_block_sweep.png, fig_thread_scaling.png, fig_error.png
No seaborn needed; only pandas, numpy, matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
p.add_argument("--baseline", default="blocked", help="single-thread method used for speedup columns")
args = p.parse_args()
R = Path(args.results)

df = pd.read_csv(R / "bench.csv")
def read_meta(path):   # tolerant parser: value may contain commas / quotes (e.g. CPU name) or CRLF line endings
  out = {}
  for line in Path(path).read_text().splitlines()[1:]:
    if "," in line:
      k, v = line.split(",", 1)
      out[k.strip()] = v.strip().strip('"')
  return out
meta = read_meta(R / "meta.csv")
probe = df[df.method == "_transpose_serial"].copy()      # serial B^T cost per (K,N)
df = df[df.method != "_transpose_serial"].copy()
df["flops"] = 2.0 * df.M * df.K * df.N
df["shape"] = df.apply(lambda r: f"{r.M}x{r.K}@{r.K}x{r.N}", axis=1)
df["square"] = (df.M == df.K) & (df.K == df.N)
# GFLOPS interval from the IQR of the timing distribution (slowest quartile -> low, fastest -> high)
df["g_lo"] = df.flops / df.t_p75 / 1e9
df["g_hi"] = df.flops / df.t_p25 / 1e9

maxthr = int(df.threads.max())
def peak(t):   # clocks vary between and during runs: use the highest FMA throughput measured (start of run, end of run)
  v = [float(meta[k]) for k in (f"peak_fma_gflops_t{t}", f"peak_fma_gflops_t{t}_end") if k in meta]
  return max(v) if v else np.nan
bw = lambda t: float(meta.get(f"triad_gbs_t{t}", np.nan))

# ---------------------------------------------------------------- correctness
bad = df[df["pass"] == 0]
bad[["method", "threads", "block", "shape", "rel_fro", "err_over_Ku", "nonfinite"]].to_csv(R / "correctness.csv", index=False)
print(f"Correctness: {len(df) - len(bad)}/{len(df)} rows pass (rel. Frobenius error < K*u vs double reference)")
if len(bad):
  print(bad[["method", "threads", "block", "shape", "err_over_Ku", "nonfinite"]].to_string(index=False))

# ---------------------------------------------------------------- best configuration per method/shape
# "best" = highest median GFLOPS over block sizes, at the highest thread count for parallel kernels
def pick(g):
  g = g[g.threads == (maxthr if g.threads.max() > 1 else 1)]
  return g.loc[g.gflops_median.idxmax()]

best = df.groupby(["method", "M", "K", "N"], as_index=False).apply(pick, include_groups=False).reset_index(drop=True)
best["shape"] = best.apply(lambda r: f"{r.M}x{r.K}@{r.K}x{r.N}", axis=1)
best["pct_peak"] = [100 * g / peak(t) if peak(t) == peak(t) else np.nan for g, t in zip(best.gflops_median, best.threads)]

base = df[(df.method == args.baseline) & (df.threads == 1)].groupby(["M", "K", "N"]).t_median.min().rename("t_base")
best = best.join(base, on=["M", "K", "N"])
best["speedup_vs_" + args.baseline] = best.t_base / best.t_median
if "openblas" in set(best.method):
  ob = best[best.method == "openblas"].set_index(["M", "K", "N"]).gflops_median.rename("g_blas")
  best = best.join(ob, on=["M", "K", "N"])
  best["pct_of_openblas"] = 100 * best.gflops_median / best.g_blas
cols = ["method", "shape", "threads", "block", "t_median", "t_std", "gflops_median", "pct_peak", "speedup_vs_" + args.baseline, "err_over_Ku"]
if "pct_of_openblas" in best: cols.insert(-1, "pct_of_openblas")
best = best.sort_values(["M", "K", "N", "gflops_median"], ascending=[True, True, True, False])
best[cols].to_csv(R / "best_per_shape.csv", index=False)

def to_latex(t):
  out = ["\\begin{tabular}{" + "l" * len(t.columns) + "}", "\\toprule", " & ".join(c.replace("_", "\\_") for c in t.columns) + " \\\\", "\\midrule"]
  for _, r in t.iterrows():
    out.append(" & ".join(f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v).replace("_", "\\_") for v in r) + " \\\\")
  return "\n".join(out + ["\\bottomrule", "\\end{tabular}"])(R / "best_per_shape.tex").write_text(to_latex(best[cols]))

# ---------------------------------------------------------------- figures
def style(ax, xl, yl, title):
  ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, fontweight="bold"); ax.grid(True, alpha=0.3)

# 1. GFLOPS vs size (square)
sq = best[(best.M == best.K) & (best.K == best.N)]
fig, ax = plt.subplots(figsize=(9, 6))
for m, g in sq.groupby("method"):
  g = g.sort_values("N")
  ax.plot(g.N, g.gflops_median, marker="o", label=m)
if peak(maxthr) == peak(maxthr):
  ax.axhline(peak(maxthr), color="k", ls="--", label=f"measured FMA peak ({maxthr} thr)")
  ax.axhline(peak(1), color="gray", ls=":", label="measured FMA peak (1 thr)")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.legend(fontsize=7, ncol=2)
style(ax, "N (square N x N x N)", "GFLOPS (median)", "Throughput vs size (best block per size)")
fig.savefig(R / "fig_gflops_vs_size.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 2. block-size sweep for block-parametrised kernels, with IQR bars
hb = df[(df.block > 0) & (df.threads == maxthr) & df.square]
if len(hb):   # packed kernel also sweeps mc (aux column): keep the best mc per (N, block)
  hb = hb.loc[hb.groupby(["method", "N", "block"]).gflops_median.idxmax()]
if len(hb):
  meths = sorted(hb.method.unique())
  fig, axes = plt.subplots(1, len(meths), figsize=(6 * len(meths), 5), squeeze=False)
  for ax, m in zip(axes[0], meths):
    for n, g in hb[hb.method == m].groupby("N"):
      g = g.sort_values("block")
      y_lo = np.maximum(g.gflops_median - g.g_lo, 0)   # median can fall outside the IQR-derived interval -> clip
      y_hi = np.maximum(g.g_hi - g.gflops_median, 0)
      ax.errorbar(g.block, g.gflops_median, yerr=[y_lo, y_hi], marker="o", capsize=2, label=f"N={n}")
    ax.set_xscale("log", base=2); ax.legend(fontsize=7)
    style(ax, "block size", "GFLOPS (median, IQR bars)", m)
  fig.savefig(R / "fig_block_sweep.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 3. strong scaling for parallel kernels at the largest square size
par = df[(df.threads > 1) | (df.method.isin(df[df.threads > 1].method.unique()))]
if len(par) and df.square.any():
  nmax = df[df.square].N.max()
  fig, ax = plt.subplots(figsize=(7, 5))
  for m, g in par[(par.N == nmax) & par.square].groupby("method"):
    g = g.loc[g.groupby("threads").gflops_median.idxmax()].sort_values("threads")
    ax.plot(g.threads, g.gflops_median, marker="o", label=m)
    if g.threads.min() == 1:
      ax.plot(g.threads, g.gflops_median.iloc[0] * g.threads, ls=":", color="gray", lw=0.8)
  ax.legend(fontsize=8)
  style(ax, "threads", "GFLOPS", f"Strong scaling, N={nmax} (dotted = ideal)")
  fig.savefig(R / "fig_thread_scaling.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 4. numerical error vs K, normalised by the K*u worst-case bound
fig, ax = plt.subplots(figsize=(8, 5))
for m, g in best[(best.M == best.K) & (best.K == best.N)].groupby("method"):
  g = g.sort_values("K"); ax.plot(g.K, g.err_over_Ku.clip(lower=1e-6), marker="o", label=m)
ax.axhline(1.0, color="r", ls="--", label="worst-case bound")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.legend(fontsize=7, ncol=2)
style(ax, "K", "rel. Frobenius error / (K*u)", "Accuracy vs double-precision reference")
fig.savefig(R / "fig_error.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 5. packed kernel tuning surface (kc x mc) at the largest square size, one panel per thread count
pk = df[(df.method == "packed") & df.square] if "aux" in df else df.iloc[0:0]
if len(pk):
  nmax = pk.N.max(); thr = sorted(pk.threads.unique())
  fig, axes = plt.subplots(1, len(thr), figsize=(4.2 * len(thr), 4), squeeze=False)
  for ax, t in zip(axes[0], thr):
    piv = pk[(pk.N == nmax) & (pk.threads == t)].pivot_table(index="block", columns="aux", values="gflops_median")
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns); ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    for (i, j), v in np.ndenumerate(piv.values): ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("mc"); ax.set_ylabel("kc"); ax.set_title(f"packed, N={nmax}, {t} thr (GFLOPS)", fontsize=9)
  fig.savefig(R / "fig_packed_tuning.png", dpi=200, bbox_inches="tight"); plt.close(fig)
  edge = []
  for t in thr:
    piv = pk[(pk.N == nmax) & (pk.threads == t)].pivot_table(index="block", columns="aux", values="gflops_median")
    kc_b, mc_b = np.unravel_index(np.nanargmax(piv.values), piv.shape)
    if mc_b in (0, len(piv.columns) - 1) or kc_b in (0, len(piv.index) - 1):
      edge.append(f"{t} thr: best (kc={piv.index[kc_b]}, mc={piv.columns[mc_b]}) is at the edge of the sweep")
  if edge: print("\nWARNING: tuning optimum at sweep boundary -> extend the grid:\n  " + "\n  ".join(edge))

# ---------------------------------------------------------------- console summary
print("\nSystem:", meta.get("cpu"), "| compiler", meta.get("compiler"), "| flags", meta.get("build_flags"), "| git", meta.get("git_hash"))
if meta.get("build_flags", "unknown") == "unknown" or meta.get("git_hash", "unknown") == "unknown":
  print("WARNING: build_flags/git_hash not recorded - pass --flags and --git to bench for a reproducible run")
pb = meta.get("omp_proc_bind", "unset")
if pb not in ("close", "spread", "true", "master", "primary"): print(f"WARNING: OMP_PROC_BIND looks unset/malformed ({pb!r}); set it and OMP_PLACES on separate lines")
if any(g.gflops_median.max() > peak(t) for t, g in df.groupby("threads")):
  print("WARNING: a kernel exceeds the measured FMA peak -> the peak micro-benchmark ran at lower clocks than the sweep; treat pct_peak as an upper bound")
print(f"Measured FMA peak: 1 thread {peak(1):.1f} GFLOPS, {maxthr} threads {peak(maxthr):.1f} GFLOPS; triad {bw(maxthr):.1f} GB/s")
print("\nTop result per shape:")
print(best.groupby("shape").head(1)[["shape", "method", "threads", "block", "gflops_median", "pct_peak"]].to_string(index=False))
print(f"\nWrote tables and figures to {R}/")