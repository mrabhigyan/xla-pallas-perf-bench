"""Unit tests for Pallas TPU kernels, MLA matrix absorption, and XLA HLO roofline analyzer."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp

from xla_pallas_bench.hlo_profiler import (
    analyze_xla_hlo,
    benchmark_jax_fn,
    measure_jit_recompilations,
)
from xla_pallas_bench.kernels import (
    pallas_block_causal_attention,
    pallas_fused_rmsnorm,
    reference_causal_attention,
    reference_xla_rmsnorm,
    xla_mla_absorbed_decode,
    xla_mla_naive_decode,
)


class TestKernelsAndHLOProfiler(unittest.TestCase):
    def test_pallas_fused_rmsnorm_parity_fp32_and_bf16(self) -> None:
        key = jax.random.PRNGKey(0)
        x_f32 = jax.random.normal(key, (32, 256), dtype=jnp.float32) * 3.0
        w_f32 = jnp.linspace(0.75, 1.25, 256, dtype=jnp.float32)

        out_pallas = pallas_fused_rmsnorm(x_f32, w_f32, block_tokens=16)
        out_ref = reference_xla_rmsnorm(x_f32, w_f32)
        max_diff_f32 = float(jnp.max(jnp.abs(out_pallas - out_ref)))
        self.assertLess(max_diff_f32, 1e-5)

        x_bf16 = x_f32.astype(jnp.bfloat16)
        w_bf16 = w_f32.astype(jnp.bfloat16)
        out_pallas_bf16 = pallas_fused_rmsnorm(x_bf16, w_bf16, block_tokens=16)
        out_ref_bf16 = reference_xla_rmsnorm(x_bf16, w_bf16)
        self.assertEqual(out_pallas_bf16.dtype, jnp.bfloat16)
        max_diff_bf16 = float(
            jnp.max(jnp.abs(out_pallas_bf16.astype(jnp.float32) - out_ref_bf16.astype(jnp.float32)))
        )
        self.assertLess(max_diff_bf16, 1e-3)

    def test_pallas_tile_alignment_validation(self) -> None:
        x_bad = jnp.ones((16, 100), dtype=jnp.float32)
        w_bad = jnp.ones((100,), dtype=jnp.float32)
        with self.assertRaises(ValueError):
            _ = pallas_fused_rmsnorm(x_bad, w_bad, block_tokens=16)

    def test_pallas_block_causal_attention_parity(self) -> None:
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
        q = jax.random.normal(k1, (3, 256, 128), dtype=jnp.float32)
        k = jax.random.normal(k2, (3, 256, 128), dtype=jnp.float32)
        v = jax.random.normal(k3, (3, 256, 128), dtype=jnp.float32)

        out_pallas = pallas_block_causal_attention(q, k, v, block_q=16, block_k=128)
        out_ref = reference_causal_attention(q, k, v)
        self.assertFalse(bool(jnp.any(jnp.isnan(out_pallas))))
        max_diff = float(jnp.max(jnp.abs(out_pallas - out_ref)))
        self.assertLess(max_diff, 1e-5)

    def test_mla_matrix_absorbed_decode_parity_and_hlo_savings(self) -> None:
        B, S, H, D_nope, D_v, D_c, D_rope = 4, 512, 8, 64, 64, 128, 32
        keys = jax.random.split(jax.random.PRNGKey(19), 6)
        q_nope = jax.random.normal(keys[0], (B, H, D_nope), dtype=jnp.float32) * 0.2
        q_pe = jax.random.normal(keys[1], (B, H, D_rope), dtype=jnp.float32) * 0.2
        c_kv = jax.random.normal(keys[2], (B, S, D_c), dtype=jnp.float32) * 0.2
        k_pe = jax.random.normal(keys[3], (B, S, D_rope), dtype=jnp.float32) * 0.2
        w_uk = jax.random.normal(keys[4], (H, D_c, D_nope), dtype=jnp.float32) * 0.1
        w_uv = jax.random.normal(keys[5], (H, D_c, D_v), dtype=jnp.float32) * 0.1
        valid_len = jnp.array([128, 256, 384, 512], dtype=jnp.int32)

        args = (q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, valid_len)
        out_naive = xla_mla_naive_decode(*args)
        out_absorbed = xla_mla_absorbed_decode(*args)
        max_diff = float(jnp.max(jnp.abs(out_naive - out_absorbed)))
        self.assertLess(max_diff, 1e-4)

        hlo_naive = analyze_xla_hlo(xla_mla_naive_decode, *args, name="naive_mla")
        hlo_abs = analyze_xla_hlo(xla_mla_absorbed_decode, *args, name="absorbed_mla")
        self.assertGreater(hlo_naive.flops, 0.0)
        self.assertGreater(hlo_naive.flops / hlo_abs.flops, 20.0)
        self.assertIn(hlo_abs.bound_regime, {"HBM_MEMORY_BOUND", "MXU_COMPUTE_BOUND"})

    def test_recompilation_counter_and_sync_benchmark(self) -> None:
        def add_fn(a: jax.Array, b: jax.Array) -> jax.Array:
            return a + b

        same_shape_calls = [
            (jnp.ones((16, 16), dtype=jnp.float32), jnp.ones((16, 16), dtype=jnp.float32)),
            (jnp.zeros((16, 16), dtype=jnp.float32), jnp.ones((16, 16), dtype=jnp.float32)),
            (jnp.full((16, 16), 2.0, dtype=jnp.float32), jnp.ones((16, 16), dtype=jnp.float32)),
        ]
        traces_same, _ = measure_jit_recompilations(add_fn, same_shape_calls)
        self.assertEqual(traces_same, 1)

        # Also verify detection of subtle JAX `weak_type=True` cache-key miss (untyped Python float 2.0)
        weak_type_calls = [
            (jnp.ones((16, 16), dtype=jnp.float32), jnp.ones((16, 16), dtype=jnp.float32)),
            (jnp.full((16, 16), 2.0), jnp.ones((16, 16), dtype=jnp.float32)),
        ]
        traces_weak, _ = measure_jit_recompilations(add_fn, weak_type_calls)
        self.assertEqual(traces_weak, 2)

        changing_shape_calls = [
            (jnp.ones((8, 16)), jnp.ones((8, 16))),
            (jnp.ones((16, 16)), jnp.ones((16, 16))),
            (jnp.ones((24, 16)), jnp.ones((24, 16))),
        ]
        traces_diff, _ = measure_jit_recompilations(add_fn, changing_shape_calls)
        self.assertEqual(traces_diff, 3)

        timing = benchmark_jax_fn(jax.jit(add_fn), jnp.ones((32, 32)), jnp.ones((32, 32)), warmup=1, iters=5)
        self.assertTrue(timing.synchronized)
        self.assertGreater(timing.median_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
