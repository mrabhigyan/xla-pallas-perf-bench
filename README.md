# `xla-pallas-perf-bench`

[![Author: Abhigyan Kumar Singh](https://img.shields.io/badge/Author-Abhigyan_Kumar_Singh-0f172a.svg?style=flat-square)](https://mrabhigyan.github.io)
[![Open In Colab (Cloud TPU v5e)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrabhigyan/xla-pallas-perf-bench/blob/main/notebooks/Colab_TPU_v5e_Benchmark.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg?style=flat-square)](https://www.python.org/)
[![JAX / XLA / Pallas](https://img.shields.io/badge/JAX-XLA%20%7C%20Pallas%20TPU-orange.svg?style=flat-square)](https://jax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

> **Created by [Abhigyan Kumar Singh](https://mrabhigyan.github.io)** ([@mrabhigyan](https://github.com/mrabhigyan)) — Founder @ **[Indratos](https://indratos.com)** · Cloud TPU / JAX / XLA & LLM Systems Engineer (`singhabhigyankumar@gmail.com`)

**JAX/XLA StableHLO Roofline Analyzer, TPU-Aligned `Pallas` `BlockSpec` Kernels, DeepSeek-V2 MLA Matrix-Absorbed Serving, and Adversarial LLM Performance Verifier Suite.**

Built for **TPU (`v5e` / `v5p` / `v6e` Trillium)** and **XLA** performance engineering as well as deterministic evaluation of frontier LLMs on low-level kernel authoring, HLO memory/compute bottlenecks, and SPMD collective optimization.

---

## Key Capabilities & Verified Results

1. **Cloud TPU Mosaic `(8, 128)`-Aligned `Pallas` Kernels (`xla_pallas_bench/kernels.py`):**
   - **`pallas_fused_rmsnorm`**: Custom `jax.experimental.pallas.pallas_call` kernel with 2D `(block_tokens, hidden_dim)` `BlockSpec` geometry divisible by TPU Mosaic's `(8, 128)` sublane/lane register layout and explicit `FP32` VMEM variance accumulation (`0.00e+00` BF16 error vs XLA reference; immune to `>256` outlier channel overflow).
   - **`pallas_block_causal_attention`**: 3D-grid `(BH, S // B_q, S // B_k)` DMA-streamed online-softmax FlashAttention (`m_i`, `l_i` running rescaling in VMEM) that never materializes the `O(S^2)` attention matrix in HBM (`5.96e-07` max abs error vs FP32 dense reference).
   - **Zero-change CPU/CI <-> Cloud TPU portability**: Automatically sets `interpret=(jax.default_backend() == "cpu")`, executing identical `BlockSpec` tile semantics in CI while lowering natively via **Mosaic / XLA** on Cloud TPU `v5e-1`.

2. **DeepSeek-V2 Multi-Head Latent Attention (MLA) Matrix-Absorbed Decode (`6.4x` KV Compression + `53.4x` HLO FLOP Reduction):**
   - Extends our [`Medical_SLM`](https://github.com/mrabhigyan/Medical_SLM) (`MedSLM-MLA`, `128` latent + `32` decoupled RoPE = `160` vs `1,024` floats/token/layer) to `JAX/XLA` autoregressive serving.
   - Algebraically absorbs `W^UK` into single-step `q_nope` and delays `W^UV` projection until after latent context aggregation so per-head `(B, S, H, D)` keys/values are **never materialized in HBM**:

| MLA Decode Variant (`B=8, S=2048, H=8, BF16`) | Compiled XLA HLO FLOPs | HLO Bytes Accessed | TPU v5e Roofline Floor | Synchronized Latency |
| :--- | :---: | :---: | :---: | :---: |
| `xla_mla_naive_decode` (Unabsorbed Up-Projection) | `4.341 GFLOPs` | `308.65 MB` | `376.86 us` | `25.68 ms` |
| **`xla_mla_absorbed_decode` (`W^UK`/`W^UV` Absorbed)** | **`0.081 GFLOPs` (`53.4x` lower)** | **`39.42 MB` (`7.8x` lower)** | **`48.14 us` (`7.8x` lower)** | **`2.37 ms` (`10.84x` faster)** |

3. **StableHLO / Post-Optimization XLA HLO Roofline Profiler (`xla_pallas_bench/hlo_profiler.py`):**
   - Extracts StableHLO and compiled XLA HLO instruction counts (`fusion`, `dot`, `custom-call`, `all-gather`, `all-reduce`, `dynamic-slice`).
   - Queries `compiled.cost_analysis()` & `compiled.memory_analysis()` to compute **Arithmetic Intensity (`FLOPs/Byte`)** and classify kernels as `HBM_MEMORY_BOUND` vs `MXU_COMPUTE_BOUND` against Cloud TPU `v5e` (`240.5 FLOP/B`), `v5p` (`166.0 FLOP/B`), and `v6e` (`573.8 FLOP/B`) ridge points.
   - Includes `measure_jit_recompilations()` (exact XLA trace-cache miss counter) and `benchmark_jax_fn()` enforcing `jax.block_until_ready()`.

4. **Adversarial JAX/XLA/Pallas LLM Evaluation Suite (`xla_pallas_bench/adversarial_tasks.py`):**
   - **6 low-level performance & kernel tasks (`18` verification runs)** pairing realistic frontier-LLM failure baselines and reward-hacking cheats against atomic binary verifiers + Python `ast` anti-cheat scanners:

| Task ID | Domain | Frontier-LLM Failure Mode Caught | Anti-Reward-Hack Trap Blocked |
| :--- | :--- | :--- | :--- |
| `tpu-01-async-dispatch-timing` | Profiling & Async Dispatch | Missing `jax.block_until_ready()` inside `perf_counter` window (measures host C++ dispatch) | `time.sleep()` / non-JIT fake timer literals |
| `tpu-02-dynamic-slice-rejit-thrash` | XLA Serving & Compilation | Dynamic `k_cache[:, :int(cur_len)]` slice causing XLA recompilation on every decode step | Ignoring `cur_len` (attending over unmasked future KV noise) |
| `tpu-03-pallas-rmsnorm-precision` | Pallas VMEM Mixed Precision | Low-precision square/mean reduction collapsing to `0/NaN` on `>256` outlier channels | Bypassing `pl.pallas_call` with high-level XLA ops |
| `tpu-04-mla-unabsorbed-hbm-blowup` | MLA Decode & HLO Roofline | Materializing full `(B, S, H, D)` K/V across sequence (`53.8x` excess HLO FLOPs) | Truncating KV cache (`[:16]`) to fake low FLOPs |
| `tpu-05-online-softmax-causal-nan` | Pallas Causal FlashAttention | Off-by-one `q_pos > k_pos` mask causing `exp(-inf - (-inf)) = NaN` on row 0 | Dense `O(S^2)` `jax.nn.softmax` bypass outside Pallas |
| `tpu-06-spmd-redundant-allgather` | SPMD Tensor Parallelism | All-gathering `4x`-wider intermediate GeLU states across TP shards (`2.5x` excess FLOPs) | Extrapolating shard `0` (`shard_0 * 4.0`) without collective `lax.psum` |

---

## Architecture

```mermaid
flowchart LR
    A["Candidate JAX / Pallas Kernel"] --> B["AST Anti-Reward-Hack Scanner"]
    A --> C["jax.jit.lower() -> StableHLO & XLA HLO"]
    C --> D["cost_analysis() & memory_analysis()"]
    D --> E["TPU v5e / v5p / v6e Roofline Classifier"]
    A --> F["Pallas BlockSpec Execution (Mosaic TPU / CPU Interpret)"]
    B & E & F --> G["Atomic Binary Rubric Verdict (Pass / Fail)"]
```

---

## Quickstart

### Run Locally (CPU / GPU / TPU)

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -e .

# Run unit tests (numerical parity, HLO lowering, re-JIT detection, 6/6 anti-cheat verifiers)
python -m unittest discover -s tests -v

# Generate full HLO Roofline & 18-run Adversarial Rubric report in artifacts/
python -m xla_pallas_bench --out-dir artifacts
```

### Run on Free Google Cloud TPU (`TPU v5e-1`) in 60 Seconds

1. Click **[Open in Colab](https://colab.research.google.com/github/mrabhigyan/xla-pallas-perf-bench/blob/main/notebooks/Colab_TPU_v5e_Benchmark.ipynb)**.
2. Select **Runtime -> Change runtime type -> `TPU v5e-1`**.
3. Run all cells to compile `pallas_fused_rmsnorm` (`interpret=False`) via **TPU Mosaic**, benchmark `xla_mla_absorbed_decode`, and capture a `jax.profiler` Perfetto trace.

---

## License

MIT © 2026 Abhigyan Kumar Singh
