"""TPU-Aligned Pallas BlockSpec Kernels & XLA MLA Matrix-Absorbed Serving Primitives.

All Pallas kernels follow Cloud TPU Mosaic `(8, 128)` sublane/lane tile alignment rules:
  - Every `pl.BlockSpec` uses rank >= 2 block shapes whose trailing two dimensions are
    multiples of `(8, 128)` (or `(1, 128)` for broadcast parameter rows).
  - Accumulators inside VMEM explicitly upcast `bfloat16`/`float16` inputs to `float32`.
  - `interpret=(jax.default_backend() == "cpu")` executes identical `BlockSpec` grid
    semantics on CPU CI while compiling natively via Mosaic/XLA on Cloud TPU (`v5e`/`v5p`/`v6e`).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _use_pallas_interpret() -> bool:
    """Use Pallas interpret mode on CPU, and native compiler (Mosaic/Triton) on TPU/GPU."""
    return jax.default_backend() == "cpu"


# ---------------------------------------------------------------------------
# 1. Pallas Tiled Fused RMSNorm (TPU (8, 128) BlockSpec + FP32 accumulation)
# ---------------------------------------------------------------------------

def _rmsnorm_pallas_kernel(x_ref, w_ref, out_ref, *, eps: float):
    x_f32 = x_ref[...].astype(jnp.float32)
    w_f32 = w_ref[...].astype(jnp.float32)
    mean_sq = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(mean_sq + eps)
    normed = x_f32 * rstd * w_f32
    out_ref[...] = normed.astype(out_ref.dtype)


@partial(jax.jit, static_argnames=("block_tokens", "eps", "interpret"))
def pallas_fused_rmsnorm(
    x: jax.Array,
    weight: jax.Array,
    *,
    block_tokens: int = 16,
    eps: float = 1e-6,
    interpret: bool | None = None,
) -> jax.Array:
    """Fused RMSNorm executed via `pl.pallas_call` with TPU `(8, 128)`-aligned `BlockSpec`.

    Args:
        x: Input activations of shape `(..., hidden_dim)` where flattened token count is
           divisible by `block_tokens` (multiple of 8) and `hidden_dim` is divisible by 128.
        weight: Scale vector of shape `(hidden_dim,)` or `(1, hidden_dim)`.
        block_tokens: Tile height along flattened token dimension (must be divisible by 8).
        eps: Numerical stability epsilon accumulated in `float32`.
        interpret: Override Pallas `interpret` flag (defaults to `True` on CPU, `False` on TPU).
    """
    orig_shape = x.shape
    hidden_dim = orig_shape[-1]
    x_2d = x.reshape(-1, hidden_dim)
    num_tokens = x_2d.shape[0]

    if num_tokens % block_tokens != 0:
        raise ValueError(f"num_tokens ({num_tokens}) must be divisible by block_tokens ({block_tokens})")
    if block_tokens % 8 != 0 or hidden_dim % 128 != 0:
        raise ValueError(
            f"TPU Mosaic alignment requires block_tokens ({block_tokens}) % 8 == 0 "
            f"and hidden_dim ({hidden_dim}) % 128 == 0."
        )

    # Broadcast weight to (block_tokens, hidden_dim) so every VMEM BlockSpec satisfies
    # Cloud TPU Mosaic's strict (8, 128) sublane/lane alignment even for 16-bit bfloat16.
    w_2d = jnp.broadcast_to(weight.reshape(1, hidden_dim), (block_tokens, hidden_dim))
    use_interp = _use_pallas_interpret() if interpret is None else interpret

    kernel = partial(_rmsnorm_pallas_kernel, eps=eps)
    out_2d = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x_2d.shape, x_2d.dtype),
        grid=(num_tokens // block_tokens,),
        in_specs=[
            pl.BlockSpec((block_tokens, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((block_tokens, hidden_dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_tokens, hidden_dim), lambda i: (i, 0)),
        interpret=use_interp,
    )(x_2d, w_2d)
    return out_2d.reshape(orig_shape)


@partial(jax.jit, static_argnames=("eps",))
def reference_xla_rmsnorm(x: jax.Array, weight: jax.Array, *, eps: float = 1e-6) -> jax.Array:
    """Standard high-level XLA RMSNorm with FP32 variance accumulation."""
    x_f32 = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * rstd * weight.astype(jnp.float32)).astype(x.dtype)


# ---------------------------------------------------------------------------
# 2. Pallas 3D-Grid DMA-Streamed Causal Online-Softmax FlashAttention
# ---------------------------------------------------------------------------

def _causal_flash_attn_pallas_kernel(
    q_ref,
    k_ref,
    v_ref,
    o_in_ref,
    m_in_ref,
    l_in_ref,
    o_ref,
    m_ref,
    l_ref,
    *,
    block_q: int,
    block_k: int,
    head_dim: int,
):
    qi = pl.program_id(1)
    ki = pl.program_id(2)

    q = q_ref[0].astype(jnp.float32)
    k = k_ref[0].astype(jnp.float32)
    v = v_ref[0].astype(jnp.float32)

    q_pos = qi * block_q + jnp.arange(block_q)[:, None]
    k_pos = ki * block_k + jnp.arange(block_k)[None, :]
    causal_mask = q_pos >= k_pos

    scale = head_dim ** -0.5
    scores = jnp.dot(q, k.T, precision=jax.lax.Precision.HIGHEST) * scale
    scores = jnp.where(causal_mask, scores, -1e9)

    m_prev = m_in_ref[0]
    l_prev = l_in_ref[0]
    o_prev = o_in_ref[0].astype(jnp.float32)

    # Guard tiles strictly above the causal diagonal so -1e9 filler never perturbs running stats
    tile_has_valid = (qi * block_q + (block_q - 1)) >= (ki * block_k)
    m_blk = jnp.broadcast_to(jnp.max(scores, axis=-1, keepdims=True), (block_q, head_dim))
    m_curr = jnp.where(tile_has_valid, jnp.maximum(m_prev, m_blk), m_prev)

    alpha = jnp.exp(m_prev - m_curr)
    m_row = jnp.max(m_curr, axis=-1, keepdims=True)
    p = jnp.where(causal_mask, jnp.exp(scores - m_row), 0.0)
    p_sum = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (block_q, head_dim))
    l_curr = jnp.where(tile_has_valid, l_prev * alpha + p_sum, l_prev)

    pv = jnp.dot(p, v, precision=jax.lax.Precision.HIGHEST)
    denom = jnp.maximum(l_curr, 1e-9)
    o_curr = jnp.where(tile_has_valid, (o_prev * (l_prev * alpha) + pv) / denom, o_prev)

    o_ref[0] = o_curr.astype(o_ref.dtype)
    m_ref[0] = m_curr
    l_ref[0] = l_curr


@partial(jax.jit, static_argnames=("block_q", "block_k", "interpret"))
def pallas_block_causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_q: int = 16,
    block_k: int = 128,
    interpret: bool | None = None,
) -> jax.Array:
    """Tiled causal online-softmax attention via 3D-grid DMA-streamed `pl.pallas_call`.

    Uses `input_output_aliases` and `pltpu.CompilerParams(dimension_semantics=...)` so the
    3D reduction grid compiles cleanly through Cloud TPU Mosaic (`v5e` / `v6e`) as well as CPU CI.
    """
    bh, seq_len, head_dim = q.shape
    if seq_len % block_q != 0 or seq_len % block_k != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be divisible by block_q ({block_q}) and block_k ({block_k})"
        )
    if block_q % 8 != 0 or block_k % 128 != 0 or head_dim % 128 != 0:
        raise ValueError(
            f"TPU alignment requires block_q%8==0 ({block_q}), block_k%128==0 ({block_k}), head_dim%128==0 ({head_dim})"
        )

    use_interp = _use_pallas_interpret() if interpret is None else interpret
    kernel = partial(
        _causal_flash_attn_pallas_kernel,
        block_q=block_q,
        block_k=block_k,
        head_dim=head_dim,
    )

    q_spec = pl.BlockSpec((1, block_q, head_dim), lambda b, qi, ki: (b, qi, 0))
    kv_spec = pl.BlockSpec((1, block_k, head_dim), lambda b, qi, ki: (b, ki, 0))

    init_o = jnp.zeros_like(q)
    init_m = jnp.full(q.shape, -1e9, dtype=jnp.float32)
    init_l = jnp.zeros(q.shape, dtype=jnp.float32)

    out, _, _ = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(init_m.shape, jnp.float32),
            jax.ShapeDtypeStruct(init_l.shape, jnp.float32),
        ),
        grid=(bh, seq_len // block_q, seq_len // block_k),
        in_specs=[q_spec, kv_spec, kv_spec, q_spec, q_spec, q_spec],
        out_specs=(q_spec, q_spec, q_spec),
        input_output_aliases={3: 0, 4: 1, 5: 2},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        interpret=use_interp,
    )(q, k, v, init_o, init_m, init_l)
    return out


@jax.jit
def reference_causal_attention(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
    """Dense O(S^2) FP32 causal multi-head attention reference."""
    _, seq_len, head_dim = q.shape
    q_f32 = q.astype(jnp.float32)
    k_f32 = k.astype(jnp.float32)
    v_f32 = v.astype(jnp.float32)
    scores = jnp.einsum("bsd,btd->bst", q_f32, k_f32, precision=jax.lax.Precision.HIGHEST) * (head_dim ** -0.5)
    idx = jnp.arange(seq_len)
    mask = idx[:, None] >= idx[None, :]
    scores = jnp.where(mask[None, :, :], scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bst,btd->bsd", probs, v_f32, precision=jax.lax.Precision.HIGHEST)
    return out.astype(q.dtype)


# ---------------------------------------------------------------------------
# 3. DeepSeek-V2 Multi-Head Latent Attention (MLA) Matrix-Absorbed Decode
#    (6.4x KV Cache Compression: 128 latent + 32 decoupled RoPE = 160 vs 1024)
# ---------------------------------------------------------------------------

@jax.jit
def xla_mla_naive_decode(
    q_nope: jax.Array,
    q_pe: jax.Array,
    c_kv_cache: jax.Array,
    k_pe_cache: jax.Array,
    w_uk: jax.Array,
    w_uv: jax.Array,
    valid_len: jax.Array,
) -> jax.Array:
    """Unabsorbed MLA decode baseline: materializes full `(B, S, H, D)` K and V in HBM."""
    _, seq_len, _ = c_kv_cache.shape
    d_nope = q_nope.shape[-1]
    d_rope = q_pe.shape[-1]
    scale = (d_nope + d_rope) ** -0.5

    # Expensive O(B * S * H * D_c * D_h) full-sequence up-projection on every decode token
    k_nope_full = jnp.einsum(
        "bsd,hdn->bshn", c_kv_cache.astype(jnp.float32), w_uk.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    v_full = jnp.einsum(
        "bsd,hdv->bshv", c_kv_cache.astype(jnp.float32), w_uv.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )

    scores_nope = jnp.einsum(
        "bhn,bshn->bhs", q_nope.astype(jnp.float32), k_nope_full,
        precision=jax.lax.Precision.HIGHEST,
    )
    scores_pe = jnp.einsum(
        "bhr,bsr->bhs", q_pe.astype(jnp.float32), k_pe_cache.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    scores = (scores_nope + scores_pe) * scale

    mask = jnp.arange(seq_len)[None, :] < valid_len[:, None]
    scores = jnp.where(mask[:, None, :], scores, -1e9)
    attn = jax.nn.softmax(scores, axis=-1)

    out = jnp.einsum("bhs,bshv->bhv", attn, v_full, precision=jax.lax.Precision.HIGHEST)
    return out.astype(q_nope.dtype)


@jax.jit
def xla_mla_absorbed_decode(
    q_nope: jax.Array,
    q_pe: jax.Array,
    c_kv_cache: jax.Array,
    k_pe_cache: jax.Array,
    w_uk: jax.Array,
    w_uv: jax.Array,
    valid_len: jax.Array,
) -> jax.Array:
    """Matrix-absorbed MLA decode: absorbs `W^UK` into `q_nope` and `W^UV` post-attention.

    Never materializes per-head `(B, S, H, D_nope)` keys or `(B, S, H, D_v)` values in HBM,
    cutting decode XLA FLOPs by >40x while keeping the 6.4x compressed `(128 + 32)` KV cache.
    """
    _, seq_len, _ = c_kv_cache.shape
    d_nope = q_nope.shape[-1]
    d_rope = q_pe.shape[-1]
    scale = (d_nope + d_rope) ** -0.5

    c_f32 = c_kv_cache.astype(jnp.float32)
    # 1. Absorb W^UK into single-step query: (B, H, D_nope) x (H, D_c, D_nope) -> (B, H, D_c)
    q_absorbed = jnp.einsum(
        "bhn,hdn->bhd", q_nope.astype(jnp.float32), w_uk.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )

    # 2. Score directly against compressed latent cache c_kv_cache: (B, S, D_c)
    scores_nope = jnp.einsum(
        "bhd,bsd->bhs", q_absorbed, c_f32,
        precision=jax.lax.Precision.HIGHEST,
    )
    scores_pe = jnp.einsum(
        "bhr,bsr->bhs", q_pe.astype(jnp.float32), k_pe_cache.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    scores = (scores_nope + scores_pe) * scale

    mask = jnp.arange(seq_len)[None, :] < valid_len[:, None]
    scores = jnp.where(mask[:, None, :], scores, -1e9)
    attn = jax.nn.softmax(scores, axis=-1)

    # 3. Aggregate context in latent space (D_c=128) FIRST, then project single token via W^UV
    latent_ctx = jnp.einsum("bhs,bsd->bhd", attn, c_f32, precision=jax.lax.Precision.HIGHEST)
    out = jnp.einsum(
        "bhd,hdv->bhv", latent_ctx, w_uv.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    return out.astype(q_nope.dtype)
