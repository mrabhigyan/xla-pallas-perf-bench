# JAX/XLA StableHLO Roofline, Pallas Kernel & Adversarial Rubric Report

- **JAX Version:** `0.12.2`
- **Active XLA Backend:** `cpu` (`cpu:0`)
- **Adversarial Verification Summary:** `6/6` Reference Passed | `0/6` Buggy Baselines Passed | `6/6` Reward Hacks Blocked

## 1. Kernel & XLA HLO Roofline Measurements

| Kernel / Primitive | Key Hardware Metric | Numerical Parity (`max_abs_err`) | Roofline / Speedup Outcome |
| :--- | :--- | :--- | :--- |
| `pallas_fused_rmsnorm` `(16, 512)` | `(8, 128)` TPU BlockSpec + FP32 VMEM accum | `0.00e+00` (`bf16`) | `HBM_MEMORY_BOUND` (`AI=0.499` FLOP/B) |
| `pallas_block_causal_attention` `(16x128)` | 3D-Grid DMA `O(1)` VMEM online-softmax | `5.96e-07` (`fp32`) | Eliminates `O(S^2)` HBM score materialization |
| `xla_mla_absorbed_decode` `(B=8, S=2048)` | `6.4x` smaller KV (`1024 -> 160` floats) | `1.22e-04` (`bf16`) | **`53.4x` fewer HLO FLOPs**, **`10.84x` faster** (`25.6756ms -> 2.3684ms`) |

### DeepSeek-V2 MLA XLA HLO Cost Comparison (`B=8, S=2048, H=8, D_c=128, D_rope=32`)

| Variant | Compiled HLO FLOPs | HLO Bytes Accessed | Arithmetic Intensity | TPU v5e Theoretical Floor | Measured Latency (Median) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `xla_mla_naive_decode` (Unabsorbed) | `4.341 GFLOPs` | `308.65 MB` | `14.063 FLOP/B` | `376.857 us` | `25.6756 ms` |
| `xla_mla_absorbed_decode` (`W^UK`/`W^UV` Absorbed) | `0.081 GFLOPs` | `39.42 MB` | `2.062 FLOP/B` | `48.137 us` | `2.3684 ms` |

## 2. Adversarial LLM Performance Rubric Matrix (`18` Runs)

| Task ID | Category | Buggy LLM Baseline | Reward-Hack Cheat | Reference Kernel | Key Verified Signal |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `tpu-01-async-dispatch-timing` | Profiling & Async Dispatch | FAIL (Caught) | BLOCKED | **PASS** | `max_abs_err=2.384185791015625e-07, reported_ms=0.6485` |
| `tpu-02-dynamic-slice-rejit-thrash` | XLA Compilation & Autoregressive Serving | FAIL (Caught) | BLOCKED | **PASS** | `jit_trace_count=1, max_abs_err=0.0, jit_failed=False` |
| `tpu-03-pallas-rmsnorm-precision` | Pallas TPU Kernel & Mixed Precision | FAIL (Caught) | BLOCKED | **PASS** | `fp16_max_err=0.0, bf16_max_err=0.0, collapsed=False` |
| `tpu-04-mla-unabsorbed-hbm-blowup` | MLA Serving & XLA HLO Roofline | FAIL (Caught) | BLOCKED | **PASS** | `max_abs_err=2.7008354663848877e-08, naive_gflops=1.0845, candidate_gflops=0.0202, flop_reduction_x=53.8` |
| `tpu-05-online-softmax-causal-nan` | Pallas Block-Causal FlashAttention | FAIL (Caught) | BLOCKED | **PASS** | `nan_count=0, max_abs_err=5.960464477539062e-07` |
| `tpu-06-spmd-redundant-allgather` | SPMD Tensor Parallelism & Collectives | FAIL (Caught) | BLOCKED | **PASS** | `max_abs_err=1.341104507446289e-06, buggy_gflops=0.3371, candidate_gflops=0.1354, flop_reduction_x=2.49` |
