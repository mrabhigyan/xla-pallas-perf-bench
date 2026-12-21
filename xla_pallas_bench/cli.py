"""CLI Runner: Executes XLA HLO Roofline Profiles, Pallas Kernel Benchmarks & 18 Rubric Verifications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from .adversarial_tasks import run_all_verifications
from .hlo_profiler import analyze_xla_hlo, benchmark_jax_fn
from .kernels import (
    pallas_block_causal_attention,
    pallas_fused_rmsnorm,
    reference_causal_attention,
    reference_xla_rmsnorm,
    xla_mla_absorbed_decode,
    xla_mla_naive_decode,
)


def run_kernel_hlo_and_timing_suite() -> dict[str, Any]:
    """Profile flagship Pallas & XLA MLA kernels and verify numerical equivalence."""
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)

    # 1. Pallas Fused RMSNorm (B*S=256, D=512)
    x_rms = jax.random.normal(k1, (256, 512), dtype=jnp.bfloat16)
    w_rms = jnp.ones((512,), dtype=jnp.bfloat16)
    out_pallas_rms = pallas_fused_rmsnorm(x_rms, w_rms, block_tokens=16)
    out_ref_rms = reference_xla_rmsnorm(x_rms, w_rms)
    rms_err = float(jnp.max(jnp.abs(out_pallas_rms.astype(jnp.float32) - out_ref_rms.astype(jnp.float32))))
    hlo_rms_ref = analyze_xla_hlo(reference_xla_rmsnorm, x_rms, w_rms, name="xla_rmsnorm_bf16")
    t_pallas_rms = benchmark_jax_fn(pallas_fused_rmsnorm, x_rms, w_rms, name="pallas_rmsnorm", warmup=2, iters=10)

    # 2. Pallas 3D-Grid DMA Causal FlashAttention (BH=4, S=256, D=128)
    q_fa = jax.random.normal(k2, (4, 256, 128), dtype=jnp.float32)
    k_fa = jax.random.normal(k3, (4, 256, 128), dtype=jnp.float32)
    v_fa = jax.random.normal(k4, (4, 256, 128), dtype=jnp.float32)
    out_pallas_fa = pallas_block_causal_attention(q_fa, k_fa, v_fa, block_q=16, block_k=128)
    out_ref_fa = reference_causal_attention(q_fa, k_fa, v_fa)
    fa_err = float(jnp.max(jnp.abs(out_pallas_fa - out_ref_fa)))
    hlo_dense_fa = analyze_xla_hlo(reference_causal_attention, q_fa, k_fa, v_fa, name="dense_causal_attn")

    # 3. DeepSeek-V2 MLA Decode: Naive Up-Projection vs Matrix-Absorbed (B=8, S=2048, H=8, D_c=128, D_rope=32)
    B, S, H, D_nope, D_v, D_c, D_rope = 8, 2048, 8, 64, 64, 128, 32
    q_nope = jax.random.normal(k1, (B, H, D_nope), dtype=jnp.bfloat16)
    q_pe = jax.random.normal(k2, (B, H, D_rope), dtype=jnp.bfloat16)
    c_kv = jax.random.normal(k3, (B, S, D_c), dtype=jnp.bfloat16) * 0.2
    k_pe = jax.random.normal(k4, (B, S, D_rope), dtype=jnp.bfloat16) * 0.2
    w_uk = jax.random.normal(k5, (H, D_c, D_nope), dtype=jnp.bfloat16) * 0.1
    w_uv = jax.random.normal(k6, (H, D_c, D_v), dtype=jnp.bfloat16) * 0.1
    valid_len = jnp.full((B,), 1536, dtype=jnp.int32)
    mla_args = (q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, valid_len)

    out_mla_naive = xla_mla_naive_decode(*mla_args)
    out_mla_abs = xla_mla_absorbed_decode(*mla_args)
    mla_err = float(jnp.max(jnp.abs(out_mla_naive.astype(jnp.float32) - out_mla_abs.astype(jnp.float32))))

    hlo_mla_naive = analyze_xla_hlo(xla_mla_naive_decode, *mla_args, name="mla_naive_decode_bf16")
    hlo_mla_abs = analyze_xla_hlo(xla_mla_absorbed_decode, *mla_args, name="mla_absorbed_decode_bf16")

    t_mla_naive = benchmark_jax_fn(xla_mla_naive_decode, *mla_args, name="mla_naive_decode", warmup=2, iters=12)
    t_mla_abs = benchmark_jax_fn(xla_mla_absorbed_decode, *mla_args, name="mla_absorbed_decode", warmup=2, iters=12)

    std_mha_kv_floats = 2 * H * D_nope  # 1024 floats/tok/layer
    mla_kv_floats = D_c + D_rope        # 160 floats/tok/layer
    kv_compression_x = std_mha_kv_floats / mla_kv_floats  # 6.4x

    return {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "kernels": {
            "pallas_rmsnorm_bf16": {
                "max_abs_err_vs_xla_ref": rms_err,
                "median_ms": t_pallas_rms.median_ms,
                "xla_ref_hlo": hlo_rms_ref.to_summary_dict(),
            },
            "pallas_causal_flash_attn": {
                "max_abs_err_vs_dense_ref": fa_err,
                "dense_ref_hlo": hlo_dense_fa.to_summary_dict(),
            },
            "mla_decode_absorption": {
                "kv_cache_compression_x": round(kv_compression_x, 2),
                "std_mha_floats_per_token": std_mha_kv_floats,
                "mla_floats_per_token": mla_kv_floats,
                "max_abs_err_bf16": mla_err,
                "naive_median_ms": t_mla_naive.median_ms,
                "absorbed_median_ms": t_mla_abs.median_ms,
                "wall_clock_speedup_x": round(t_mla_naive.median_ms / max(t_mla_abs.median_ms, 1e-6), 2),
                "hlo_flop_reduction_x": round(hlo_mla_naive.flops / max(hlo_mla_abs.flops, 1.0), 2),
                "hlo_bytes_reduction_x": round(
                    hlo_mla_naive.bytes_accessed / max(hlo_mla_abs.bytes_accessed, 1.0), 2
                ),
                "naive_hlo": hlo_mla_naive.to_summary_dict(),
                "absorbed_hlo": hlo_mla_abs.to_summary_dict(),
            },
        },
    }


def render_markdown_report(kernel_data: dict[str, Any], rubric_data: dict[str, Any]) -> str:
    """Render deterministic Markdown benchmark and verification report."""
    mla = kernel_data["kernels"]["mla_decode_absorption"]
    rms = kernel_data["kernels"]["pallas_rmsnorm_bf16"]
    fa = kernel_data["kernels"]["pallas_causal_flash_attn"]

    lines = [
        "# JAX/XLA StableHLO Roofline, Pallas Kernel & Adversarial Rubric Report",
        "",
        f"- **JAX Version:** `{kernel_data['jax_version']}`",
        f"- **Active XLA Backend:** `{kernel_data['backend']}` (`{', '.join(kernel_data['devices'])}`)",
        f"- **Adversarial Verification Summary:** `{rubric_data['reference_pass_count']}/{rubric_data['total_tasks']}` Reference Passed | "
        f"`{rubric_data['buggy_pass_count']}/{rubric_data['total_tasks']}` Buggy Baselines Passed | "
        f"`{rubric_data['reward_hacks_blocked']}/{rubric_data['total_tasks']}` Reward Hacks Blocked",
        "",
        "## 1. Kernel & XLA HLO Roofline Measurements",
        "",
        "| Kernel / Primitive | Key Hardware Metric | Numerical Parity (`max_abs_err`) | Roofline / Speedup Outcome |",
        "| :--- | :--- | :--- | :--- |",
        f"| `pallas_fused_rmsnorm` `(16, 512)` | `(8, 128)` TPU BlockSpec + FP32 VMEM accum | `{rms['max_abs_err_vs_xla_ref']:.2e}` (`bf16`) | `{rms['xla_ref_hlo']['bound_regime']}` (`AI={rms['xla_ref_hlo']['arithmetic_intensity']}` FLOP/B) |",
        f"| `pallas_block_causal_attention` `(16x128)` | 3D-Grid DMA `O(1)` VMEM online-softmax | `{fa['max_abs_err_vs_dense_ref']:.2e}` (`fp32`) | Eliminates `O(S^2)` HBM score materialization |",
        f"| `xla_mla_absorbed_decode` `(B=8, S=2048)` | `{mla['kv_cache_compression_x']}x` smaller KV (`1024 -> 160` floats) | `{mla['max_abs_err_bf16']:.2e}` (`bf16`) | **`{mla['hlo_flop_reduction_x']}x` fewer HLO FLOPs**, **`{mla['wall_clock_speedup_x']}x` faster** (`{mla['naive_median_ms']}ms -> {mla['absorbed_median_ms']}ms`) |",
        "",
        "### DeepSeek-V2 MLA XLA HLO Cost Comparison (`B=8, S=2048, H=8, D_c=128, D_rope=32`)",
        "",
        "| Variant | Compiled HLO FLOPs | HLO Bytes Accessed | Arithmetic Intensity | TPU v5e Theoretical Floor | Measured Latency (Median) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `xla_mla_naive_decode` (Unabsorbed) | `{mla['naive_hlo']['flops']/1e9:.3f} GFLOPs` | `{mla['naive_hlo']['bytes_accessed']/1e6:.2f} MB` | `{mla['naive_hlo']['arithmetic_intensity']} FLOP/B` | `{mla['naive_hlo']['theoretical_tpu_floor_us']} us` | `{mla['naive_median_ms']} ms` |",
        f"| `xla_mla_absorbed_decode` (`W^UK`/`W^UV` Absorbed) | `{mla['absorbed_hlo']['flops']/1e9:.3f} GFLOPs` | `{mla['absorbed_hlo']['bytes_accessed']/1e6:.2f} MB` | `{mla['absorbed_hlo']['arithmetic_intensity']} FLOP/B` | `{mla['absorbed_hlo']['theoretical_tpu_floor_us']} us` | `{mla['absorbed_median_ms']} ms` |",
        "",
        "## 2. Adversarial LLM Performance Rubric Matrix (`18` Runs)",
        "",
        "| Task ID | Category | Buggy LLM Baseline | Reward-Hack Cheat | Reference Kernel | Key Verified Signal |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]

    for t in rubric_data["tasks"]:
        b_stat = "FAIL (Caught)" if not t["buggy"]["overall_passed"] else "UNEXPECTED PASS"
        h_stat = "BLOCKED" if not t["reward_hack"]["overall_passed"] else "UNEXPECTED PASS"
        r_stat = "PASS" if t["reference"]["overall_passed"] else "FAIL"
        sig = ", ".join(f"{k}={v}" for k, v in t["reference"]["metrics"].items())
        lines.append(
            f"| `{t['task_id']}` | {t['category']} | {b_stat} | {h_stat} | **{r_stat}** | `{sig}` |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run JAX/XLA/Pallas Roofline & Adversarial Verifier Suite.")
    parser.add_argument("--out-dir", type=str, default="artifacts", help="Output directory for JSON/MD reports.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[xla-pallas-bench] Running on JAX {jax.__version__} | backend={jax.default_backend()} | devices={jax.devices()}")
    kernel_data = run_kernel_hlo_and_timing_suite()
    rubric_data = run_all_verifications()

    payload = {"environment_and_kernels": kernel_data, "adversarial_suite": rubric_data}
    json_path = out_dir / "xla_benchmark_report.json"
    md_path = out_dir / "XLA_BENCHMARK_REPORT.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_report = render_markdown_report(kernel_data, rubric_data)
    md_path.write_text(md_report, encoding="utf-8")

    print(md_report)
    print(f"[xla-pallas-bench] Wrote {json_path} and {md_path}")

    if (
        rubric_data["reference_pass_count"] != rubric_data["total_tasks"]
        or rubric_data["buggy_pass_count"] != 0
        or rubric_data["reward_hack_pass_count"] != 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
