"""paper_tables.py - ablation ladder and speedup-vs-naive tables for the paper, from results/bench.csv.

Usage: python paper_tables.py [--results results] [--sizes 1000,1024,2048]

Writes into <results>/:
  ablation.csv / ablation.tex     GFLOPS, speedup vs naive (with +-% from timing spread) for each rung of the ladder
  transpose_overhead.csv          share of hybrid_transposed's runtime spent in the (serial) B^T copy
  fig_ablation.png                bar chart, one panel per size (log-y)
Baseline = single-thread 'naive'. Where naive was skipped (large N) the single-thread 'openmp' kernel is used
(same loop order, one thread) and marked with '*'.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--sizes", default="1000,1024,2048")
args = ap.parse_args()
R = Path(args.results)
df = pd.read_csv(R / "bench.csv")
probe = df[df.method == "_transpose_serial"]
df = df[df.method != "_transpose_serial"].copy()
df["cv"] = df.t_std / df.t_median
maxthr = int(df.threads.max())
sizes = [int(s) for s in args.sizes.split(",") if ((df.M == int(s)) & (df.K == int(s)) & (df.N == int(s))).any()]

# (method, threads, label). Thread token "max" = highest thread count in the file.
LADDER = [
  ("naive", 1, "naive (ijk)"),
  ("transposed", 1, "+ B^T layout (scalar)"),
  ("simd_transpose", 1, "+ AVX2/FMA dot product"),
  ("simd_transpose_blocked", 1, "+ k-blocking"),
  ("hybrid_transposed", 1, "hybrid_transposed, 1 thr"),
  ("treg", 1, "B^T + 4x3 register tile, 1 thr"),
  ("hybrid_transposed", "max", "hybrid_transposed, all thr"),
  ("treg", "max", "B^T + 4x3 register tile, all thr"),
  ("simd", 1, "[std layout] AVX2 broadcast"),
  ("blocked", 1, "[std layout] blocked ikj (auto-vec)"),
  ("hybrid_parallel", 1, "[std layout] hybrid, 1 thr"),
  ("hybrid_parallel", "max", "[std layout] hybrid, all thr"),
  ("packed", 1, "packed (BLIS-style), 1 thr"),
  ("packed", "max", "packed (BLIS-style), all thr"),
]

def best(method, thr, n):
  t = maxthr if thr == "max" else thr
  g = df[(df.method == method) & (df.threads == t) & (df.M == n) & (df.K == n) & (df.N == n)]
  return g.loc[g.gflops_median.idxmax()] if len(g) else None

rows = []
for n in sizes:
  base = best("naive", 1, n); star = ""
  if base is None:
    base = best("openmp", 1, n); star = "*"
  bb = best("blocked", 1, n)
  for m, thr, label in LADDER:
    r = best(m, thr, n)
    if r is None: continue
    sp = base.t_median / r.t_median if base is not None else np.nan
    err = sp * np.sqrt(base.cv ** 2 + r.cv ** 2) if base is not None else np.nan
    spb = bb.t_median / r.t_median if bb is not None else np.nan
    rows.append(dict(N=n, rung=label, method=m, threads=maxthr if thr == "max" else thr, block=int(r.block), aux=int(r.aux) if "aux" in r else 0, gflops=r.gflops_median, t_ms=r.t_median * 1e3, speedup_vs_naive=sp, speedup_err=err, speedup_vs_blocked=spb, baseline=("none" if base is None else ("naive" if not star else "openmp(1thr)*"))))
A = pd.DataFrame(rows)
A.to_csv(R / "ablation.csv", index=False)

def tex(t):
  lines = ["\\begin{tabular}{l" + "r" * (len(t.columns) - 1) + "}", "\\toprule", " & ".join(str(c).replace("_", "\\_") for c in t.columns) + " \\\\", "\\midrule"]
  for _, r in t.iterrows():
    lines.append(" & ".join(r.iloc[0].replace("_", "\\_").replace("^T", "$^T$") if i == 0 else ("" if pd.isna(v) else v) for i, v in enumerate(r)) + " \\\\")
  return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])

P = A.copy()
P["cell"] = P.apply(lambda r: f"{r.gflops:.1f}" if r.baseline == "none" else f"{r.gflops:.1f} ({r.speedup_vs_naive:.0f}$\\times$)" + ("*" if r.baseline.endswith("*") else ""), axis=1)
P["cell_b"] = P.apply(lambda r: f"{r.gflops:.1f} ({r.speedup_vs_blocked:.1f}$\\times$)", axis=1)
piv = P.pivot_table(index="rung", columns="N", values="cell", aggfunc="first").reindex([l for _, _, l in LADDER if l in set(P.rung)])
(R / "ablation.tex").write_text(tex(piv.reset_index()))
piv_b = P.pivot_table(index="rung", columns="N", values="cell_b", aggfunc="first").reindex([l for _, _, l in LADDER if l in set(P.rung)])
(R / "ablation_vs_blocked.tex").write_text(tex(piv_b.reset_index()))
print("GFLOPS (speedup vs naive; '*' = baseline is 1-thread openmp where naive was skipped):\n")
print(piv.to_string())

# transpose overhead of hybrid_transposed
ov = []
for n in sizes:
  pr = probe[(probe.K == n) & (probe.N == n)]
  if pr.empty: continue
  for t in (1, maxthr):
    r = best("hybrid_transposed", t, n)
    if r is not None: ov.append(dict(N=n, threads=t, transpose_ms=pr.t_median.iloc[0] * 1e3, kernel_ms=r.t_median * 1e3, transpose_pct=100 * pr.t_median.iloc[0] / r.t_median))
O = pd.DataFrame(ov); O.to_csv(R / "transpose_overhead.csv", index=False)
print("\nGFLOPS (speedup vs single-thread blocked ikj with compiler auto-vectorisation; available at every size):\n")
print(piv_b.to_string())
print("\nSerial B^T copy as % of hybrid_transposed runtime:\n", O.round(1).to_string(index=False))

# figure
if len(sizes):
  fig, axes = plt.subplots(1, len(sizes), figsize=(6.5 * len(sizes), 6.5), squeeze=False, sharey=True)
  for ax, n in zip(axes[0], sizes):
    g = A[A.N == n].iloc[::-1]
    colors = ["#888" if "[std" in l else ("#2E86AB" if "B^T" in l else ("#C73E1D" if "packed" in l else "#555")) for l in g.rung]
    ax.barh(g.rung, g.gflops, color=colors)
    for y, (v, s) in enumerate(zip(g.gflops, g.speedup_vs_naive)): ax.text(v * 1.05, y, f"{v:.1f} ({s:.0f}x)", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("GFLOPS (median)"); ax.set_title(f"N = {n}", fontweight="bold"); ax.grid(True, axis="x", alpha=0.3)
  fig.suptitle("Optimisation ladder: GFLOPS and speedup vs single-thread naive", fontweight="bold")
  fig.savefig(R / "fig_ablation.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print(f"\nWrote ablation.csv/.tex, transpose_overhead.csv, fig_ablation.png to {R}/")