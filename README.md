# FuseRT: graph rewriting and GPU profiling for BERT inference

![FuseRT results at a glance](docs/assets/charts/hero.svg)

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="ONNX 1.23" src="https://img.shields.io/badge/ONNX-1.23-005CED?logo=onnx&logoColor=white">
  <img alt="TensorRT 11.4" src="https://img.shields.io/badge/TensorRT-11.4-76B900?logo=nvidia&logoColor=white">
  <img alt="Nsight Systems" src="https://img.shields.io/badge/Nsight_Systems-2026.5-76B900?logo=nvidia&logoColor=white">
  <img alt="GPUs" src="https://img.shields.io/badge/GPUs-RTX_3060_Laptop_%7C_RTX_5090-555">
  <img alt="Tests" src="https://img.shields.io/badge/tests-10%2F10_passing-2ea44f">
</p>

FuseRT takes BERT-base from PyTorch to a TensorRT engine and asks one question at every step: **where does the GPU time actually go, and what can still be removed?**

It rewrites the exported ONNX graph with four fusion passes, checks that the result is numerically identical, benchmarks it in ONNX Runtime and TensorRT on two NVIDIA GPUs, and then profiles the TensorRT engine layer by layer and kernel by kernel with Nsight Systems.

All numbers below are FP32, BERT-base (110M parameters), sequence length 128, and come from the logs in [`results/`](results/) (RTX 3060 Laptop) and [`RTX5090/results/`](RTX5090/results/) (RTX 5090).

## Results at a glance

| | Result |
|---|---|
| Graph size | **1,231 → 599 ONNX nodes (−51.3%)** |
| Correctness | Max absolute error **2.19e-05** across 4 input configurations (tolerance 1e-4) |
| ONNX Runtime, optimizer off, batch 1 | **2.12×** faster on RTX 3060 Laptop, **2.03×** on RTX 5090 |
| ONNX Runtime, optimizer on | 0.97×–1.22×: ORT's own optimizer already does most of this |
| TensorRT | 0.97×–1.04×: both graphs compile to the same 197-layer engine |
| RTX 5090 GPU kernel time, batch 1 (Nsight Systems) | **1.28 ms**. Weight GEMMs take 77%; core attention (Q×Kᵀ, softmax, scores×V) takes 15% |

### Main findings

1. **Graph rewriting helps only when nothing else optimizes the graph.** FuseRT doubles ONNX Runtime speed at batch 1 with ORT's optimizer disabled. Once ORT's optimizer is on, or TensorRT compiles the model, the gain disappears because those tools already perform the same LayerNorm, GELU and QKV fusions.
2. **TensorRT's layer profiler overstates small layers.** It reported core attention as 0.804 ms (21.8%) on the RTX 5090. The Nsight Systems kernel trace shows the same layers take 0.189 ms (15%). The profiler synchronizes after every layer, which adds a fixed cost to each of the 197 layers.
3. **At batch 1 the largest costs are the weight GEMMs and launch overhead, not attention.** The feed-forward, QKV and output-projection GEMMs take 77% of kernel time. With CUDA Graphs, trtexec measures 1.32 ms per inference for the FuseRT engine; the plain Python loop in `bench_trt.py` measures 2.60 ms.

## Pipeline

```mermaid
flowchart LR
    A["BERT-base<br/>(PyTorch)"] --> B["Export to ONNX<br/>1,231 nodes"]
    B --> C["FuseRT passes<br/>599 nodes"]
    C --> D["Verify outputs<br/>max err 2.19e-05"]
    D --> E["ONNX Runtime<br/>benchmark"]
    D --> F["TensorRT engine<br/>197 layers"]
    F --> G["Layer profiler"]
    F --> H["Nsight Systems<br/>kernel trace"]
    H -.-> I["Nsight Compute<br/>(next)"]
    I -.-> J["Custom TensorRT plugin<br/>(next)"]

    classDef model fill:#e9ecf0,stroke:#b8b8b8,color:#191919
    classDef fusert fill:#257de0,stroke:#1b64be,color:#ffffff
    classDef runtime fill:#76b900,stroke:#5a8f00,color:#ffffff
    classDef profile fill:#f47230,stroke:#c95a20,color:#ffffff
    classDef next fill:#ffffff,stroke:#b8b8b8,color:#666666,stroke-dasharray:4 3
    class A,B model
    class C,D fusert
    class E,F runtime
    class G,H profile
    class I,J next
```

<sub>Grey: model · Blue: FuseRT · Green: runtimes · Orange: profiling · Dashed: next steps</sub>

| Tool | Role |
|---|---|
| PyTorch + Transformers | Load BERT-base and export it to ONNX |
| ONNX GraphSurgeon | Inspect and rewrite the graph ([`fusert/optimize.py`](fusert/optimize.py)) |
| ONNX Runtime (CUDA EP) | Run the graph with the ORT optimizer off and on |
| TensorRT 11.4 | Compile ONNX into a GPU-specific engine |
| [`bench/profile_trt_layers.py`](bench/profile_trt_layers.py) | Time each of the 197 engine layers with TensorRT's `IProfiler` |
| Nsight Systems | Record the duration of every CUDA kernel |

## 1. Graph rewriting

The exported graph spells every operation out as primitive ONNX nodes: a LayerNorm is nine nodes and a GELU is five. FuseRT pattern-matches these chains and replaces them with single high-level nodes.

![What the fusion passes replace](docs/assets/charts/fusion_patterns.svg)

![Node count after each FuseRT pass](docs/assets/charts/graph_reduction.svg)

<details>
<summary><b>Pass-by-pass table</b></summary>

| Pass | What it does | Nodes |
|---|---|---:|
| `inline_constants` | Turns 348 `Constant` nodes into initializers | 1,231 → 883 |
| `remove_identity` | Removes `Identity` nodes (none in this export) | 883 → 883 |
| `fuse_layernorm` | 25 nine-node chains → `LayerNormalization` | 883 → 683 |
| `fuse_gelu` | 12 `Div → Erf → Add → Mul → Mul` chains → `Gelu` | 683 → 635 |
| `merge_qkv` | 12 × three Q/K/V `MatMul + Add` branches → one wide `MatMul` + `Split` | 635 → 599 |
| `dead_code_elimination` | Removes unreachable nodes (none left) | 599 → 599 |

</details>

Logs: [`02_optimize.txt`](RTX5090/results/02_optimize.txt), node counts by type before and after in [`01_stats_before.txt`](RTX5090/results/01_stats_before.txt) and [`03_stats_after.txt`](RTX5090/results/03_stats_after.txt).

## 2. Correctness

[`fusert/verify.py`](fusert/verify.py) runs the original and rewritten graphs in ONNX Runtime with graph optimization disabled and compares every output.

| Batch | Sequence length | Padding | Max absolute error | Result |
|---:|---:|---|---:|---|
| 1 | 128 | No | 1.57e-05 | PASS |
| 4 | 64 | No | 8.58e-06 | PASS |
| 8 | 256 | No | 2.19e-05 | PASS |
| 4 | 128 | Yes | 8.94e-06 | PASS |

The pattern matchers and reference kernels are covered by 10 unit tests in [`tests/`](tests/).

## 3. Latency

![FuseRT speedup by runtime and GPU](docs/assets/charts/fusert_speedup.svg)

<details>
<summary><b>Full latency table (p50, ms)</b></summary>

Each cell shows original graph → FuseRT graph.

| Runtime | Batch | RTX 3060 Laptop | RTX 5090 |
|---|---:|---:|---:|
| ORT, optimizer off | 1 | 15.68 → **7.39** | 7.24 → **3.56** |
| | 8 | 36.68 → **29.38** | 7.67 → **4.97** |
| | 32 | 130.32 → **106.10** | 18.07 → **13.29** |
| ORT, optimizer on | 1 | 7.15 → 6.12 | 3.80 → 3.11 |
| | 8 | 27.01 → 27.19 | 5.24 → 5.03 |
| | 32 | 96.78 → 99.52 | 13.11 → 12.61 |
| TensorRT | 1 | 3.83 → 3.93 | 2.70 → 2.60 |
| | 8 | 19.98 → 20.33 | 2.95 → 2.93 |
| | 32 | 78.17 → 77.96 | 9.17 → 9.16 |

</details>

![RTX 5090 batch-1 latency by runtime](docs/assets/charts/rtx5090_latency_b1.svg)

**Why TensorRT doesn't benefit:** both graphs compile to the same engine on the RTX 5090: 197 layers, 437.9 MB of weights, 140.5 MB of activation memory, and an engine file of 439.0 MB vs 438.9 MB. TensorRT's own optimizer already recognizes the LayerNorm, GELU and QKV patterns, so rewriting them beforehand changes nothing it can't already see. To go beyond TensorRT you have to change what the GPU executes, not how the graph is written.

Sources: [`results/baseline/`](results/baseline/) and [`RTX5090/results/07_bench_ort.txt`](RTX5090/results/07_bench_ort.txt), [`08_bench_trt.txt`](RTX5090/results/08_bench_trt.txt). TensorRT latency is measured by [`bench/bench_trt.py`](bench/bench_trt.py) as host wall time around `execute_async_v3` + `synchronize`, without CUDA Graphs.

## 4. Where TensorRT spends time: layer profiler

[`bench/profile_trt_layers.py`](bench/profile_trt_layers.py) attaches TensorRT's `IProfiler` and times each of the 197 layers at batch 1.

![TensorRT layer profile by category](docs/assets/charts/trt_layer_profile.svg)

<details>
<summary><b>Layer profile table</b></summary>

| Layer type | Count | RTX 3060 Laptop | RTX 5090 |
|---|---:|---:|---:|
| GEMM | 73 | 4.925 ms (71.4%) | 2.371 ms (64.4%) |
| Generated fused kernels (`kgen`) | 75 | 1.589 ms (23.0%) | 0.977 ms (26.5%) |
| Cast | 24 | 0.220 ms | 0.138 ms |
| Reshape | 24 | 0.149 ms | 0.191 ms |
| Shape call | 1 | 0.019 ms | 0.004 ms |
| **Sum of layer times** | **197** | **6.901 ms** | **3.681 ms** |

</details>

The sums are larger than the measured latency (3.83 ms and 2.70 ms) because the profiler synchronizes after every layer. Treat these numbers as a ranking, not as real durations. Section 5 has the real ones.

Using these numbers, [`bench/attention_breakdown.py`](bench/attention_breakdown.py) reports the core attention sequence `Q × Kᵀ → Softmax → Scores × V` as 1.586 ms (23.0%) on the RTX 3060 Laptop and 0.804 ms (21.8%) on the RTX 5090. The Nsight trace in section 5 shows how far off that is:

![Layer profiler vs Nsight Systems kernel time](docs/assets/charts/profiler_vs_nsight.svg)

## 5. Where the GPU really spends time: Nsight Systems (RTX 5090)

Nsight Systems recorded every kernel of two batch-1 inferences for each engine. Each inference launches **148 kernels**, one per GEMM and `kgen` layer (73 + 75); cast, reshape and shape layers launch no kernels. The kernels run in a fixed order: 2 embedding kernels, then 12 per encoder layer, then the pooler. That order lets [`docs/make_charts.py`](docs/make_charts.py) assign every kernel to a BERT operation and check that each GEMM lands on a GEMM role.

![RTX 5090 kernel timeline for one inference](docs/assets/charts/rtx5090_kernel_timeline.svg)

![RTX 5090 GPU kernel time per inference by operation](docs/assets/charts/rtx5090_nsight_kernel_time.svg)

<details>
<summary><b>Kernel time table</b></summary>

| Operation (12 layers) | Original engine | FuseRT engine |
|---|---:|---:|
| Feed-forward GEMMs (2 per layer) | 491 µs (38.2%) | 489 µs (41.1%) |
| QKV projection GEMM | 261 µs (20.3%) | 243 µs (20.4%) |
| Output projection GEMM | 242 µs (18.8%) | 241 µs (20.2%) |
| Q × Kᵀ GEMM | 102 µs (8.0%) | 43 µs (3.6%) |
| Scores × V GEMM | 68 µs (5.3%) | 52 µs (4.4%) |
| LayerNorm + residual | 63 µs (4.9%) | 63 µs (5.3%) |
| Softmax | 19 µs (1.5%) | 19 µs (1.6%) |
| GELU | 18 µs (1.4%) | 18 µs (1.5%) |
| Embedding + pooler | 12 µs (0.9%) | 12 µs (1.0%) |
| Transpose | 9 µs (0.7%) | 9 µs (0.8%) |
| **Total kernel time** | **1.284 ms** | **1.190 ms** |

</details>

**What this changes:**

- **Attention is a smaller target than the layer profiler suggested.** On the original engine, core attention takes 189 µs, 15% of kernel time, not 22%. Even a fused attention kernel that took zero time would save under 0.19 ms per inference.
- **The weight GEMMs are the bottleneck:** 993 µs, 77% of kernel time. Per layer, the output projection (768 → 768) takes about 20 µs, the same as the QKV projection (768 → 2,304), which does three times the work. That makes the output-projection kernel the most promising thing to examine in Nsight Compute.
- **Launch overhead is half of batch-1 latency.** trtexec with CUDA Graphs measures a 1.32 ms median for the FuseRT engine, which matches the kernel sum. `bench_trt.py`, which launches without CUDA Graphs, measures 2.60 ms for the same engine.
- **The FuseRT engine is 7% lighter on the GPU.** TensorRT chose a faster Q × Kᵀ kernel for the rewritten graph (43 µs vs 102 µs). This matches its small TensorRT latency gain (2.60 ms vs 2.70 ms).

Method notes. The trace contains two batch-1 passes per engine. For each kernel position the faster of the two passes is used, which removes a single 260 µs outlier in the FuseRT trace; the unfiltered GPU kernel summaries are in [`12_cuda_gpu_kernel_summary_optimized.txt`](RTX5090/results/12_cuda_gpu_kernel_summary_optimized.txt) and [`13_cuda_gpu_kernel_summary.csv_cuda_gpu_kern_sum.csv`](RTX5090/results/13_cuda_gpu_kernel_summary.csv_cuda_gpu_kern_sum.csv) (original engine). The two traced passes ran outside CUDA Graph replay; kernels inside graph replays are only traced with `--cuda-graph-trace=node`.

## 6. Attention pattern matching

[`fusert/fuse_attention.py`](fusert/fuse_attention.py) scans the rewritten graph for the `MatMul (Q × Kᵀ) → Softmax → MatMul (× V)` sequence. It finds all 12 attention blocks and skips no Softmax nodes ([`11_attention_pattern_matches.txt`](RTX5090/results/11_attention_pattern_matches.txt)). [`fusert/reference_fused_attention.py`](fusert/reference_fused_attention.py) is a PyTorch reference that a future fused kernel can be checked against.

An earlier candidate, a fused residual + LayerNorm plugin, is specified in [`docs/plugin_interface.md`](docs/plugin_interface.md) and [`plugins/fused_residual_layernorm.h`](plugins/fused_residual_layernorm.h), with a matcher that finds 24 sites. It was deprioritized after profiling: LayerNorm + residual is 63 µs, 5% of kernel time on the RTX 5090.

## Status and next steps

Done:

- [x] ONNX export, four fusion passes, numerical verification
- [x] ONNX Runtime and TensorRT benchmarks on the RTX 3060 Laptop and RTX 5090
- [x] Per-layer TensorRT profile and attention breakdown
- [x] Attention pattern matcher (12/12 blocks) and PyTorch reference
- [x] Nsight Systems kernel trace on the RTX 5090, attributed to BERT operations

Next, in order of expected payoff:

1. Re-trace with `nsys --cuda-graph-trace=node` over more iterations, and add CUDA Graphs to `bench_trt.py` so the benchmark measures GPU time instead of launch overhead.
2. Profile the output-projection and feed-forward GEMMs in Nsight Compute: achieved Tensor Core utilization, memory throughput, and the tactic TensorRT selected.
3. Measure FP16, the precision these GEMMs would normally run at in production, as the baseline any custom kernel must beat.
4. Build the fused attention plugin only if attention's share grows at larger batch or sequence lengths, and verify it against the reference.

## Repository layout

The repository root holds the RTX 3060 Laptop run. [`RTX5090/`](RTX5090/) holds the RTX 5090 run of the same code (the Python sources are identical) with its own results and Nsight traces.

```text
fusert/            graph passes (optimize.py), verification, pattern matchers, reference kernels
bench/             ORT/TensorRT benchmarks, engine builder, layer profiler, attention breakdown
models/            export_bert.py (the .onnx and .plan files are generated, not committed)
plugins/, docs/    residual + LayerNorm plugin interface
tests/             10 unit tests for matchers and reference kernels
results/           RTX 3060 Laptop logs (baseline/ is the frozen v1.0 snapshot)
RTX5090/           RTX 5090 copy of the code, results/ and Nsight .sqlite traces
docs/make_charts.py  regenerates every chart in docs/assets/charts/ from the results
```

## Environment

| | RTX 3060 Laptop run | RTX 5090 run |
|---|---|---|
| GPU | GeForce RTX 3060 Laptop, 6 GB | GeForce RTX 5090 |
| TensorRT | 11.4.0.106 | 11.4.0.106 |
| ONNX Runtime | onnxruntime-gpu 1.31.0 | onnxruntime-gpu (version not recorded) |
| ONNX / GraphSurgeon | 1.23.2 / 0.6.1 | not recorded |
| Profilers | TensorRT `IProfiler` | TensorRT `IProfiler`, Nsight Systems 2026.5.2 |

The full RTX 3060 Laptop environment is in [`results/baseline/environment.txt`](results/baseline/environment.txt).

## Reproduce

From the repository root (RTX 3060 Laptop) or from `RTX5090/`, with a CUDA-enabled Python environment:

```bash
python models/export_bert.py
python -m fusert.stats models/bert.onnx
python -m fusert.optimize models/bert.onnx models/bert_opt.onnx
python -m fusert.verify models/bert.onnx models/bert_opt.onnx

python bench/build_trt.py models/bert.onnx     models/bert_fp32.plan     results/trt_original_layers.json
python bench/build_trt.py models/bert_opt.onnx models/bert_opt_fp32.plan results/trt_optimized_layers.json
python bench/bench_ort.py
python bench/bench_trt.py

python bench/profile_trt_layers.py models/bert_fp32.plan results/trt_original_layers.json 1 results/profile_original_b1.json
python bench/attention_breakdown.py results/profile_original_b1.json results/trt_original_layers.json results/attention_breakdown_b1.json
python fusert/fuse_attention.py models/bert_opt.onnx results/attention_pattern_matches.json

# Nsight Systems trace (RTX 5090). The trtexec flags are from the log; the nsys flags are an example
nsys profile -o results/nsys_optimized_b1 --export=sqlite \
  trtexec --loadEngine=models/bert_opt_fp32.plan --shapes=input_ids:1x128,attention_mask:1x128 \
          --warmUp=50 --iterations=200 --profilingVerbosity=detailed --dumpProfile

pytest tests/
python docs/make_charts.py
```
