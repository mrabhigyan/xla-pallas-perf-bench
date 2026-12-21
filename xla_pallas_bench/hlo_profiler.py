"""XLA StableHLO / HLO Roofline Analyzer, Memory Inspector, and Async-Safe JAX Timer.

Provides deterministic inspection of:
  1. StableHLO & post-optimization XLA HLO IR (`fusion`, `dot`, `custom-call`, collectives).
  2. XLA `cost_analysis()` FLOPs, bytes accessed, and Arithmetic Intensity (FLOPs/Byte).
  3. Roofline regime classification against Cloud TPU v5e / v5p / v6e (Trillium) ridge points.
  4. XLA `memory_analysis()` temporary HBM buffer allocation footprint.
  5. Accelerator-synchronized benchmarking (`jax.block_until_ready`) and re-JIT trace detection.
"""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import jax


# Official Google Cloud TPU single-chip BF16 MXU & HBM bandwidth specifications
TPU_HARDWARE_SPECS: dict[str, dict[str, float]] = {
    "tpu_v5e_1": {
        "peak_bf16_tflops": 197.0,
        "hbm_bandwidth_gbps": 819.0,
        "vmem_mb": 16.0,
        "hbm_gb": 16.0,
    },
    "tpu_v5p_1": {
        "peak_bf16_tflops": 459.0,
        "hbm_bandwidth_gbps": 2765.0,
        "vmem_mb": 32.0,
        "hbm_gb": 95.0,
    },
    "tpu_v6e_1": {
        "peak_bf16_tflops": 918.0,
        "hbm_bandwidth_gbps": 1600.0,
        "vmem_mb": 32.0,
        "hbm_gb": 32.0,
    },
}


@dataclass
class HLOProfileReport:
    """Structured XLA HLO cost, memory, fusion, and TPU roofline profile."""

    name: str
    backend: str
    flops: float
    bytes_accessed: float
    arithmetic_intensity: float
    temp_hbm_bytes: int
    argument_bytes: int
    output_bytes: int
    target_tpu: str
    tpu_ridge_flops_per_byte: float
    bound_regime: str
    theoretical_tpu_floor_us: float
    op_counts: dict[str, int]
    stablehlo_preview: str
    hlo_preview: str
    full_hlo: str

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("full_hlo", None)
        return d


@dataclass
class BenchmarkTimingReport:
    """Wall-clock timing summary with explicit device synchronization tracking."""

    name: str
    backend: str
    iters: int
    synchronized: bool
    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float


def _extract_hlo_op_counts(hlo_text: str) -> dict[str, int]:
    """Count key post-optimization XLA HLO instructions inside ENTRY / fused computations."""
    patterns = {
        "fusion": r"=\s*[^\n]*\bfusion\(",
        "dot": r"=\s*[^\n]*\bdot\(",
        "custom_call": r"=\s*[^\n]*\bcustom-call\(",
        "reduce": r"=\s*[^\n]*\breduce\(",
        "all_gather": r"=\s*[^\n]*\ball-gather\(",
        "all_reduce": r"=\s*[^\n]*\ball-reduce\(",
        "reduce_scatter": r"=\s*[^\n]*\breduce-scatter\(",
        "dynamic_slice": r"=\s*[^\n]*\bdynamic-(?:update-)?slice\(",
        "transpose": r"=\s*[^\n]*\btranspose\(",
    }
    return {key: len(re.findall(pat, hlo_text)) for key, pat in patterns.items()}


def analyze_xla_hlo(
    fn: Callable[..., Any],
    *args: Any,
    name: str = "jax_fn",
    target_tpu: str = "tpu_v5e_1",
    static_argnums: Sequence[int] | int = (),
) -> HLOProfileReport:
    """Lower and compile `fn` with XLA, extracting FLOPs, bytes, temp HBM, and roofline regime."""
    if target_tpu not in TPU_HARDWARE_SPECS:
        raise ValueError(f"Unknown target_tpu={target_tpu!r}; choose from {list(TPU_HARDWARE_SPECS)}")

    spec = TPU_HARDWARE_SPECS[target_tpu]
    peak_flops = spec["peak_bf16_tflops"] * 1e12
    peak_bw = spec["hbm_bandwidth_gbps"] * 1e9
    ridge_point = peak_flops / peak_bw

    jitted = jax.jit(fn, static_argnums=static_argnums)
    lowered = jitted.lower(*args)
    stablehlo_text = lowered.as_text()
    compiled = lowered.compile()
    hlo_text = compiled.as_text() or ""

    raw_cost = compiled.cost_analysis()
    if isinstance(raw_cost, list):
        cost_dict = raw_cost[0] if raw_cost else {}
    elif isinstance(raw_cost, dict):
        cost_dict = raw_cost
    else:
        cost_dict = {}

    flops = float(cost_dict.get("flops", 0.0) or 0.0)
    bytes_accessed = float(cost_dict.get("bytes accessed", 0.0) or 0.0)

    mem_stats = compiled.memory_analysis()
    temp_bytes = int(getattr(mem_stats, "temp_size_in_bytes", 0) or 0) if mem_stats else 0
    arg_bytes = int(getattr(mem_stats, "argument_size_in_bytes", 0) or 0) if mem_stats else 0
    out_bytes = int(getattr(mem_stats, "output_size_in_bytes", 0) or 0) if mem_stats else 0

    if bytes_accessed <= 0.0 and (arg_bytes + out_bytes) > 0:
        bytes_accessed = float(arg_bytes + out_bytes)

    ai = flops / bytes_accessed if bytes_accessed > 0 else 0.0
    bound_regime = "MXU_COMPUTE_BOUND" if ai >= ridge_point else "HBM_MEMORY_BOUND"

    compute_time_s = flops / peak_flops if flops > 0 else 0.0
    mem_time_s = bytes_accessed / peak_bw if bytes_accessed > 0 else 0.0
    floor_us = max(compute_time_s, mem_time_s) * 1e6

    stable_lines = stablehlo_text.strip().splitlines()
    hlo_lines = hlo_text.strip().splitlines()

    return HLOProfileReport(
        name=name,
        backend=jax.default_backend(),
        flops=flops,
        bytes_accessed=bytes_accessed,
        arithmetic_intensity=round(ai, 3),
        temp_hbm_bytes=temp_bytes,
        argument_bytes=arg_bytes,
        output_bytes=out_bytes,
        target_tpu=target_tpu,
        tpu_ridge_flops_per_byte=round(ridge_point, 2),
        bound_regime=bound_regime,
        theoretical_tpu_floor_us=round(floor_us, 3),
        op_counts=_extract_hlo_op_counts(hlo_text),
        stablehlo_preview="\n".join(stable_lines[:24]),
        hlo_preview="\n".join(hlo_lines[:28]),
        full_hlo=hlo_text,
    )


def benchmark_jax_fn(
    fn: Callable[..., Any],
    *args: Any,
    name: str = "jax_fn",
    warmup: int = 3,
    iters: int = 20,
    sync_output: bool = True,
) -> BenchmarkTimingReport:
    """Measure execution latency of a JAX function, optionally enforcing `block_until_ready`."""
    for _ in range(max(1, warmup)):
        out = fn(*args)
        if sync_output:
            jax.block_until_ready(out)

    samples_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        out = fn(*args)
        if sync_output:
            jax.block_until_ready(out)
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)

    sorted_s = sorted(samples_ms)
    p95_idx = min(len(sorted_s) - 1, int(round(0.95 * (len(sorted_s) - 1))))

    return BenchmarkTimingReport(
        name=name,
        backend=jax.default_backend(),
        iters=iters,
        synchronized=sync_output,
        median_ms=round(statistics.median(sorted_s), 4),
        mean_ms=round(statistics.mean(sorted_s), 4),
        p95_ms=round(sorted_s[p95_idx], 4),
        min_ms=round(sorted_s[0], 4),
    )


def measure_jit_recompilations(
    raw_fn: Callable[..., Any],
    call_arg_list: Sequence[tuple[Any, ...]],
    static_argnums: Sequence[int] | int = (),
) -> tuple[int, list[Any]]:
    """Count exact XLA trace / recompilation events across a sequence of invocations.

    JAX executes the Python body of a `@jax.jit` function ONLY on a trace cache miss
    (shape, dtype, or static argument change). Wrapping `raw_fn` with a Python trace counter
    gives an exact, backend-agnostic count of XLA recompilations.
    """
    trace_events = 0

    def traced_wrapper(*args: Any) -> Any:
        nonlocal trace_events
        trace_events += 1
        return raw_fn(*args)

    compiled_fn = jax.jit(traced_wrapper, static_argnums=static_argnums)
    outputs: list[Any] = []
    for call_args in call_arg_list:
        out = compiled_fn(*call_args)
        jax.block_until_ready(out)
        outputs.append(out)

    return trace_events, outputs
