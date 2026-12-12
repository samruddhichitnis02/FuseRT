"""Regenerate every chart in docs/assets/charts/ from the measured results.

    python docs/make_charts.py

Benchmark numbers are copied from the result logs named next to each table.
The Nsight Systems breakdown is computed directly from the .sqlite traces in
RTX5090/results/.
"""
import collections
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
GPU_COLOR = {"RTX 3060 Laptop": BLUE, "RTX 5090": ORANGE}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT2,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.hashsalt": "fusert",  # stable SVG ids -> clean git diffs
})


def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis == "y":
        ax.spines["left"].set_visible(False)
    else:
        ax.spines["bottom"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, main, sub):
    fig.text(0.012, 0.975, main, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.012, 0.915, sub, ha="left", va="top", fontsize=10.5, color=TEXT2)


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


BAR = dict(edgecolor="white", linewidth=1.5)  # 2px surface gap between adjacent fills

# ---------------------------------------------------------------- data
# results/baseline/09_bench_ort.txt, 10_bench_trt.txt (RTX 3060 Laptop)
# RTX5090/results/07_bench_ort.txt, 08_bench_trt.txt (RTX 5090)
# p50 ms, FP32, seq 128.  value = (original, FuseRT)
BATCHES = [1, 8, 32]
LAT = {
    "RTX 3060 Laptop": {
        "ORT optimizer off": [(15.68, 7.39), (36.68, 29.38), (130.32, 106.10)],
        "ORT optimizer on": [(7.15, 6.12), (27.01, 27.19), (96.78, 99.52)],
        "TensorRT": [(3.83, 3.93), (19.98, 20.33), (78.17, 77.96)],
    },
    "RTX 5090": {
        "ORT optimizer off": [(7.24, 3.56), (7.67, 4.97), (18.07, 13.29)],
        "ORT optimizer on": [(3.80, 3.11), (5.24, 5.03), (13.11, 12.61)],
        "TensorRT": [(2.70, 2.60), (2.95, 2.93), (9.17, 9.16)],
    },
}

# ---------------------------------------------------------------- 1. graph reduction
def chart_graph_reduction():
    steps = ["Exported\nONNX", "Inline\nconstants", "Fuse\nLayerNorm", "Fuse\nGELU", "Merge\nQKV"]
    nodes = [1231, 883, 683, 635, 599]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = [MUTED] + [BLUE] * 3 + [BLUE]
    bars = ax.bar(steps, nodes, width=0.62, color=colors, **BAR)
    for i, (b, n) in enumerate(zip(bars, nodes)):
        ax.text(b.get_x() + b.get_width() / 2, n + 25, f"{n:,}", ha="center", va="bottom",
                fontsize=11.5, fontweight="bold", color=TEXT)
        if i:
            ax.text(b.get_x() + b.get_width() / 2, n / 2, f"−{nodes[i-1]-n}", ha="center",
                    va="center", fontsize=10.5, color="white", fontweight="bold")
    ax.set_ylim(0, 1420)
    ax.set_ylabel("ONNX nodes")
    style(ax)
    title(fig, "FuseRT halves the ONNX graph: 1,231 → 599 nodes (−51.3%)",
          "Node count after each pass in fusert/optimize.py. White labels show nodes removed by that pass.")
    fig.subplots_adjust(top=0.80)
    save(fig, "graph_reduction")


# ---------------------------------------------------------------- 2. speedup
def chart_speedup():
    modes = ["ORT optimizer off", "ORT optimizer on", "TensorRT"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    w = 0.4
    for ax, mode in zip(axes, modes):
        for j, gpu in enumerate(GPU_COLOR):
            sp = [o / f for o, f in LAT[gpu][mode]]
            xs = [i + (j - 0.5) * w for i in range(3)]
            ax.bar(xs, sp, width=w, color=GPU_COLOR[gpu], label=gpu, **BAR)
            for x, s in zip(xs, sp):
                ax.text(x, s + 0.03, f"{s:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.axhline(1.0, color=TEXT2, linewidth=1)
        ax.set_xticks(range(3), [f"batch {b}" for b in BATCHES])
        ax.set_title(mode, pad=10)
        ax.set_ylim(0, 2.4)
        style(ax)
    axes[0].set_ylabel("Speedup vs. original ONNX (×)")
    axes[0].legend(loc="upper right")
    title(fig, "FuseRT speedup is large only when nothing else optimizes the graph",
          "Original-graph p50 latency ÷ FuseRT-graph p50 latency, FP32, sequence length 128. The line at 1.0× means no change.")
    fig.subplots_adjust(top=0.76, wspace=0.08)
    save(fig, "fusert_speedup")


# ---------------------------------------------------------------- 3. RTX 5090 batch-1 latency
def chart_latency_5090():
    modes = ["ORT optimizer off", "ORT optimizer on", "TensorRT"]
    data = LAT["RTX 5090"]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    h = 0.36
    for j, (label, color) in enumerate([("Original ONNX", MUTED), ("FuseRT ONNX", BLUE)]):
        vals = [data[m][0][j] for m in modes]
        ys = [i + (j - 0.5) * h for i in range(3)]
        ax.barh(ys, vals, height=h, color=color, label=label, **BAR)
        for y, v in zip(ys, vals):
            ax.text(v + 0.08, y, f"{v:.2f} ms", va="center", fontsize=10, color=TEXT)
    ax.set_yticks(range(3), modes)
    ax.invert_yaxis()
    ax.set_xlim(0, 8.4)
    ax.set_xlabel("p50 latency (ms) — lower is better")
    ax.legend(loc="lower right")
    style(ax, "x")
    title(fig, "RTX 5090, batch 1: TensorRT is fastest with or without FuseRT",
          "BERT-base, FP32, sequence length 128. Source: RTX5090/results/07_bench_ort.txt, 08_bench_trt.txt")
    fig.subplots_adjust(top=0.76)
    save(fig, "rtx5090_latency_b1")


# ---------------------------------------------------------------- 4. TRT layer profile
def chart_layer_profile():
    # results/logs/14_profile_trt_original_b1.txt, RTX5090/results/09_profile_trt_original_b1.txt
    prof = {
        "RTX 3060 Laptop": {"GEMM (73 layers)": 4.925, "Generated kernels, kgen (75)": 1.589,
                            "Cast / Reshape / Shape (49)": 0.220 + 0.149 + 0.019},
        "RTX 5090": {"GEMM (73 layers)": 2.371, "Generated kernels, kgen (75)": 0.977,
                     "Cast / Reshape / Shape (49)": 0.138 + 0.191 + 0.004},
    }
    logged_total = {"RTX 3060 Laptop": 6.901, "RTX 5090": 3.681}  # "sum of layer times" in the logs
    cats = list(next(iter(prof.values())))
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, gpu in enumerate(prof):
        left = 0
        total = sum(prof[gpu].values())
        for c, col in zip(cats, colors):
            v = prof[gpu][c]
            ax.barh(i, v, left=left, height=0.55, color=col, label=c if i == 0 else None, **BAR)
            if v / total > 0.12:
                ax.text(left + v / 2, i, f"{v:.2f} ms\n{100*v/total:.0f}%", ha="center",
                        va="center", color="white", fontsize=9.5, fontweight="bold", linespacing=1.3)
            left += v
        ax.text(total + 0.08, i, f"{logged_total[gpu]:.3f} ms", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(range(2), list(prof))
    ax.invert_yaxis()
    ax.set_xlim(0, 7.8)
    ax.set_xlabel("Sum of per-layer times from the TensorRT layer profiler (ms), batch 1")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    style(ax, "x")
    title(fig, "Matrix multiplies dominate both TensorRT engines",
          "Original-graph engine, 197 layers. The profiler synchronizes per layer, so totals exceed real latency.")
    fig.subplots_adjust(top=0.74)
    save(fig, "trt_layer_profile")


# ---------------------------------------------------------------- 5. Nsight kernel time
ROLE = ["QKV projection", "Q × Kᵀ", "Softmax", "Scores × V", "Transpose", "Output projection",
        "LayerNorm + residual", "Feed-forward GEMMs", "GELU", "Feed-forward GEMMs",
        "LayerNorm + residual", "LayerNorm + residual"]
KERNELS_PER_PASS = 148  # 2 embedding kernels + 12 layers x 12 kernels + pooler GEMM + tanh


def nsys_sequence(path):
    """The 148 kernels of one batch-1 inference as (BERT operation, µs), in launch order.

    Each trace holds two batch-1 passes of 148 kernels in a fixed order; for each
    kernel position the faster of the two passes is used, which drops a single
    260 µs outlier in the optimized trace.
    """
    con = sqlite3.connect(path)
    rows = con.execute(
        "SELECT k.end - k.start, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.shortName = s.id ORDER BY k.start").fetchall()
    assert len(rows) == 2 * KERNELS_PER_PASS, len(rows)
    seq = []
    for i in range(KERNELS_PER_PASS):
        (d1, name), (d2, _) = rows[i], rows[i + KERNELS_PER_PASS]
        if 2 <= i < 146:
            role = ROLE[(i - 2) % 12]
            assert ("gemm" in name) == role.endswith(("projection", "Kᵀ", "× V", "GEMMs")), (i, name)
        else:
            role = "Embedding + pooler"
        seq.append((role, min(d1, d2) / 1000))
    return seq


def nsys_breakdown(path):
    """Per-inference kernel time by BERT operation (µs)."""
    acc = collections.Counter()
    for role, us in nsys_sequence(path):
        acc[role] += us
    return acc


def chart_nsight():
    res = ROOT / "RTX5090" / "results"
    orig = nsys_breakdown(res / "nsys_original_b1.sqlite")
    opt = nsys_breakdown(res / "nsys_optimized_b1.sqlite")
    order = sorted(orig, key=orig.get)
    attention_core = {"Q × Kᵀ", "Softmax", "Scores × V"}
    t_orig, t_opt = sum(orig.values()), sum(opt.values())
    core = sum(orig[k] for k in attention_core)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    h = 0.38
    for j, (label, data, color) in enumerate([("Engine from original ONNX", orig, MUTED),
                                               ("Engine from FuseRT ONNX", opt, BLUE)]):
        ys = [i + (0.5 - j) * h for i in range(len(order))]
        ax.barh(ys, [data[k] for k in order], height=h, color=color, label=label, **BAR)
    for i, k in enumerate(order):
        v = max(orig[k], opt[k])
        ax.text(v + 6, i, f"{orig[k]:.0f} / {opt[k]:.0f} µs", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(range(len(order)), order)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in attention_core:
            lbl.set_fontweight("bold")
            lbl.set_color(TEXT)
    ax.set_xlim(0, 700)
    ax.set_xlabel("GPU kernel time per inference (µs), batch 1, summed over 12 encoder layers")
    ax.legend(loc="lower right")
    style(ax, "x")
    title(fig, f"RTX 5090 Nsight Systems: linear-layer GEMMs take {100*(1-(t_orig-sum(orig[k] for k in ('QKV projection','Output projection','Feed-forward GEMMs')))/t_orig):.0f}% of GPU time",
          f"Kernel time per inference: {t_orig/1000:.2f} ms (original) vs {t_opt/1000:.2f} ms (FuseRT). "
          f"Bold rows = core attention, {core:.0f} µs ({100*core/t_orig:.0f}%) in the original engine.")
    fig.subplots_adjust(top=0.84)
    save(fig, "rtx5090_nsight_kernel_time")

    print("\nNsight per-inference kernel time (µs), original / FuseRT engine")
    for k in sorted(orig, key=orig.get, reverse=True):
        print(f"  {k:22s} {orig[k]:7.1f} {100*orig[k]/t_orig:5.1f}%   {opt[k]:7.1f} {100*opt[k]/t_opt:5.1f}%")
    print(f"  {'total':22s} {t_orig:7.1f}          {t_opt:7.1f}")
    print(f"  core attention {core:.1f} µs ({100*core/t_orig:.1f}%) / "
          f"{sum(opt[k] for k in attention_core):.1f} µs ({100*sum(opt[k] for k in attention_core)/t_opt:.1f}%)")


# ---------------------------------------------------------------- 6. hero stat tiles
def chart_hero():
    t_gpu = sum(nsys_breakdown(ROOT / "RTX5090" / "results" / "nsys_original_b1.sqlite").values())
    tiles = [
        ("−51%", "ONNX graph nodes", "1,231 → 599 after four fusion passes"),
        ("2.03×", "ONNX Runtime speedup", "RTX 5090, batch 1, ORT optimizer off"),
        ("2.2e-5", "max output error", "4 input configurations, all PASS"),
        (f"{t_gpu/1000:.2f} ms", "GPU time per inference", "RTX 5090 TensorRT · Nsight Systems"),
    ]
    fig = plt.figure(figsize=(12, 2.7))
    fig.text(0.012, 0.96, "FuseRT", fontsize=22, fontweight="bold", va="top", color=TEXT)
    fig.text(0.125, 0.935, "graph rewriting and GPU profiling for BERT-base inference  ·  FP32 · sequence length 128",
             fontsize=11, va="top", color=TEXT2)
    w, gap, x0 = 0.235, 0.012, 0.012
    for i, (big, label, note) in enumerate(tiles):
        x = x0 + i * (w + gap)
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (x, 0.06), w, 0.62, boxstyle="square,pad=0", transform=fig.transFigure,
            facecolor="#f5f7fa", edgecolor="none"))
        fig.patches.append(matplotlib.patches.Rectangle(
            (x, 0.06), 0.006, 0.62, transform=fig.transFigure, facecolor=BLUE, edgecolor="none"))
        fig.text(x + 0.02, 0.52, big, fontsize=24, fontweight="bold", color=TEXT, va="center")
        fig.text(x + 0.02, 0.30, label, fontsize=11.5, fontweight="bold", color=TEXT, va="center")
        fig.text(x + 0.02, 0.16, note, fontsize=9, color=TEXT2, va="center")
    save(fig, "hero")


# ---------------------------------------------------------------- 7. fusion diagram
def chart_fusion_patterns():
    rows = [
        ("LayerNorm  ×25", ["ReduceMean", "Sub", "Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"],
         ["LayerNormalization"], "−200 nodes"),
        ("GELU  ×12", ["Div", "Erf", "Add", "Mul", "Mul"], ["Gelu"], "−48 nodes"),
        ("Q/K/V projection  ×12", ["MatMul Q", "Add", "MatMul K", "Add", "MatMul V", "Add"],
         ["MatMul QKV", "Add", "Split"], "−36 nodes"),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.4, len(rows) * 1.25)
    ax.axis("off")
    bw, bh, step = 0.74, 0.46, 0.8

    def box(x, y, text, color, txtcolor):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=color, edgecolor="none"))
        ax.text(x + bw / 2, y, text, ha="center", va="center", fontsize=7.6, color=txtcolor)

    for r, (name, before, after, saved) in enumerate(rows):
        y = (len(rows) - 1 - r) * 1.25 + 0.25
        ax.text(0, y + 0.42, name, fontsize=10.5, fontweight="bold", color=TEXT, va="bottom")
        for i, op in enumerate(before):
            box(i * step, y, op, "#e9ecf0", TEXT)
        ax.annotate("", (8.05, y), (7.4, y), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.6))
        aw = 1.9 if len(after) == 1 else 1.15
        for i, op in enumerate(after):
            x = 8.25 + i * (aw + 0.08)
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (x, y - bh / 2), aw, bh, boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=BLUE, edgecolor="none"))
            ax.text(x + aw / 2, y, op, ha="center", va="center", fontsize=8.5, color="white",
                    fontweight="bold")
        ax.text(12, y + 0.42, saved, ha="right", fontsize=10, color=TEXT2, va="bottom")
    title(fig, "What the fusion passes do",
          "Each primitive ONNX chain on the left is replaced by the high-level node(s) on the right, in every encoder layer.")
    fig.subplots_adjust(top=0.80, left=0.01, right=0.99, bottom=0.02)
    save(fig, "fusion_patterns")


# ---------------------------------------------------------------- 8. kernel timeline
GROUP = {
    "QKV projection": ("Weight GEMMs", BLUE), "Output projection": ("Weight GEMMs", BLUE),
    "Feed-forward GEMMs": ("Weight GEMMs", BLUE),
    "Q × Kᵀ": ("Core attention", ORANGE), "Softmax": ("Core attention", ORANGE),
    "Scores × V": ("Core attention", ORANGE),
    "LayerNorm + residual": ("LayerNorm, GELU, transpose, embedding", AQUA),
    "GELU": ("LayerNorm, GELU, transpose, embedding", AQUA),
    "Transpose": ("LayerNorm, GELU, transpose, embedding", AQUA),
    "Embedding + pooler": ("LayerNorm, GELU, transpose, embedding", AQUA),
}
SHORT = {"QKV projection": "QKV", "Q × Kᵀ": "QKᵀ", "Softmax": "", "Scores × V": "S·V",
         "Transpose": "", "Output projection": "out proj", "LayerNorm + residual": "",
         "Feed-forward GEMMs": "FFN", "GELU": ""}


def chart_kernel_timeline():
    seq = nsys_sequence(ROOT / "RTX5090" / "results" / "nsys_original_b1.sqlite")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 3.9), gridspec_kw={"height_ratios": [1, 1.25]})

    x = 0
    for role, us in seq:
        a1.barh(0, us, left=x, height=0.7, color=GROUP[role][1], edgecolor="white", linewidth=0.4)
        x += us
    total = x
    a1.set_xlim(0, total)
    a1.set_yticks([])
    a1.set_xlabel("µs since first kernel (kernels drawn back to back)", fontsize=9.5)
    a1.set_title(f"One inference: 148 kernels, {total/1000:.2f} ms of GPU time", fontsize=11, pad=6)
    for s in ("top", "right", "left"):
        a1.spines[s].set_visible(False)

    layer = seq[2 + 12 * 5: 2 + 12 * 6]  # encoder layer 5, a typical layer
    x = 0
    for role, us in layer:
        a2.barh(0, us, left=x, height=0.7, color=GROUP[role][1], edgecolor="white", linewidth=1.5)
        if SHORT[role] and us > 3:
            a2.text(x + us / 2, 0, SHORT[role], ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold")
        x += us
    a2.set_xlim(0, x)
    a2.set_yticks([])
    a2.set_xlabel("µs within the layer", fontsize=9.5)
    a2.set_title(f"Zoom: encoder layer 5, 12 kernels, {x:.0f} µs. Softmax, transpose, LayerNorm and GELU are the thin slivers",
                 fontsize=11, pad=6)
    for s in ("top", "right", "left"):
        a2.spines[s].set_visible(False)

    handles = [matplotlib.patches.Patch(color=c, label=l) for l, c in dict(GROUP.values()).items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    title(fig, "RTX 5090 kernel timeline: matrix multiplies fill the GPU",
          "Nsight Systems, TensorRT engine from the original ONNX, batch 1. Gaps between kernels removed.")
    fig.subplots_adjust(top=0.76, hspace=1.0, bottom=0.2, left=0.02, right=0.98)
    save(fig, "rtx5090_kernel_timeline")


# ---------------------------------------------------------------- 9. profiler vs Nsight
def chart_profiler_vs_nsight():
    nsys = nsys_breakdown(ROOT / "RTX5090" / "results" / "nsys_original_b1.sqlite")
    # RTX5090/results/10_attention_breakdown_b1.txt (ms -> µs)
    prof = {"QKV projection": 410, "Output projection": 412, "Q × Kᵀ": 404, "Scores × V": 242, "Softmax": 159}
    cats = list(prof)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.38
    for j, (label, data, color) in enumerate([("TensorRT layer profiler", prof, MUTED),
                                               ("Nsight Systems kernel time", nsys, ORANGE)]):
        xs = [i + (j - 0.5) * w for i in range(len(cats))]
        vals = [data[c] for c in cats]
        ax.bar(xs, vals, width=w, color=color, label=label, **BAR)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, color=TEXT)
    for i, c in enumerate(cats):
        ax.text(i, -62, f"{prof[c] / nsys[c]:.1f}× over", ha="center", fontsize=9, color=TEXT2)
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylim(0, 470)
    ax.set_ylabel("µs per inference, 12 layers")
    ax.legend(loc="upper right")
    style(ax)
    title(fig, "The layer profiler overstates small layers the most",
          "RTX 5090, original-graph engine, batch 1. Softmax is 8× too large in the profiler; the large weight GEMMs 1.6–1.7×.")
    fig.subplots_adjust(top=0.80, bottom=0.17)
    save(fig, "profiler_vs_nsight")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    chart_graph_reduction()
    chart_speedup()
    chart_latency_5090()
    chart_layer_profile()
    chart_nsight()
    chart_hero()
    chart_fusion_patterns()
    chart_kernel_timeline()
    chart_profiler_vs_nsight()
