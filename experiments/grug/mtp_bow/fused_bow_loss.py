# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fused bag-of-words cross-entropy for Grug MTP experiments."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from haliax.jax_utils import named_call
from jax.sharding import Mesh, NamedSharding, get_abstract_mesh, get_mesh, reshard
from jax.sharding import PartitionSpec as P
from levanter.kernels.pallas.fused_cross_entropy_loss.config import BlockSizes
from levanter.kernels.pallas.fused_cross_entropy_loss.tuned_block_sizes import (
    _largest_divisor_at_most,
    infer_block_sizes_with_tuned_match,
    infer_xla_b_block_size,
    infer_xla_v_block_size,
)

_XLA_MAX_TILE_WORDS = 2**31 - 1


def _materialize_cotangent(
    cotangent: jax.Array | jax.custom_derivatives.SymbolicZero, reference: jax.Array
) -> jax.Array:
    if isinstance(cotangent, jax.custom_derivatives.SymbolicZero):
        return jnp.zeros_like(reference)
    return jnp.asarray(cotangent, dtype=reference.dtype)


def _apply_logit_soft_cap(logits: jax.Array, logit_soft_cap: float | None) -> jax.Array:
    if logit_soft_cap is None:
        return logits
    return jnp.tanh(logits / logit_soft_cap) * logit_soft_cap


def _mask_invalid_tail_block(
    logits: jax.Array,
    *,
    block_idx: jax.Array,
    num_blocks: int,
    block_size: int,
    v_dim: int,
) -> jax.Array:
    start = block_idx * block_size

    def mask_tail(logits_to_mask):
        valid = (start + jnp.arange(block_size)) < v_dim
        return jnp.where(valid[None, :], logits_to_mask, -jnp.inf)

    return jax.lax.cond(block_idx == num_blocks - 1, mask_tail, lambda logits_to_mask: logits_to_mask, logits)


def _batch_axis_spec(x: jax.Array):
    x_type = jax.typeof(x)
    sharding = getattr(x_type, "sharding", None)
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        return spec[0]
    sharding = getattr(x, "sharding", None)
    spec = getattr(sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        return spec[0]
    return ("data",)


def _axis_names_from_spec(axis_spec) -> tuple[str, ...]:
    if axis_spec is None:
        return ()
    if isinstance(axis_spec, tuple):
        return tuple(str(name) for name in axis_spec)
    return (str(axis_spec),)


def _psum_over_axes(x: jax.Array, axis_names: tuple[str, ...]) -> jax.Array:
    if len(axis_names) == 0:
        return x
    if len(axis_names) == 1:
        return jax.lax.psum(x, axis_names[0])
    return jax.lax.psum(x, axis_names)


def _current_mesh() -> Mesh | jax.sharding.AbstractMesh:
    try:
        mesh = get_mesh()
    except ValueError:
        mesh = None
    if mesh is not None and not mesh.empty:
        return mesh
    return get_abstract_mesh()


def _reshard_for_shard_map(
    x: jax.Array,
    mesh: Mesh | jax.sharding.AbstractMesh | None,
    spec: P,
) -> jax.Array:
    if mesh is not None and not mesh.empty:
        return reshard(x, NamedSharding(mesh, spec))
    return x


def _resolve_xla_batch_block_size(
    b_dim: int,
    v_block_size: int,
    requested_b_block_size: int | None,
    *,
    strict: bool,
) -> int:
    inferred = infer_xla_b_block_size(b_dim, v_block_size)
    if requested_b_block_size is None:
        return inferred

    requested = requested_b_block_size
    if requested <= 0:
        if strict:
            raise ValueError(f"XLA batch block size must be positive, got {requested}.")
        return inferred

    if v_block_size <= 0:
        if strict:
            raise ValueError(f"XLA vocab block size must be positive, got {v_block_size}.")
        return inferred

    max_b_block_size = _XLA_MAX_TILE_WORDS // v_block_size
    if max_b_block_size <= 0:
        if strict:
            raise ValueError(
                "XLA batch/vocab tile exceeds TPU/XLA int32 word-count limit: "
                f"b_block_size={requested}, v_block_size={v_block_size}."
            )
        return 1

    if requested * v_block_size > _XLA_MAX_TILE_WORDS:
        if strict:
            raise ValueError(
                "XLA batch/vocab tile exceeds TPU/XLA int32 word-count limit: "
                f"b_block_size={requested}, v_block_size={v_block_size}."
            )
        requested = max_b_block_size

    if requested <= b_dim and b_dim % requested == 0:
        return requested

    return _largest_divisor_at_most(b_dim, min(requested, inferred))


def _infer_tuned_xla_batch_block_size(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    *,
    dtype: jnp.dtype | None,
    x_dtype: jnp.dtype,
    w_dtype: jnp.dtype,
) -> int | None:
    tuned_block_sizes, has_tuned_match = infer_block_sizes_with_tuned_match(
        b_dim,
        h_dim,
        v_dim,
        dtype=dtype,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
    )
    if not has_tuned_match:
        return None
    return tuned_block_sizes.b_block_size


def _normalized_label_weights(label_weights: jax.Array, dtype: jnp.dtype) -> jax.Array:
    label_weights = label_weights.astype(dtype)
    return label_weights / jnp.sum(label_weights)


def _linear_bow_cross_entropy_loss_streaming(
    x: jax.Array,
    labels: jax.Array,
    normalized_label_weights: jax.Array,
    w: jax.Array,
    *,
    block_size: int,
    dtype: jnp.dtype | None = jnp.float32,
    logit_soft_cap: float | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> tuple[jax.Array, jax.Array]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    b_dim = x.shape[0]
    v_dim = w.shape[1]
    out_dtype = jnp.dtype(dtype) if dtype is not None else x.dtype
    normalized_label_weights = normalized_label_weights.astype(out_dtype)

    pad = (-v_dim) % block_size
    if pad:
        w = jnp.pad(w, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    v_padded = v_dim + pad
    num_blocks = v_padded // block_size

    logsumexp_init = jnp.full_like(x.sum(-1), -jnp.inf, dtype=out_dtype)
    label_logit_init = jnp.zeros_like(x.sum(-1), dtype=out_dtype)
    row_indices = jnp.arange(b_dim)
    k_dim = labels.shape[1]

    def body(block_idx, state):
        logsumexp, label_logit = state
        start = block_idx * block_size

        w_block = jax.lax.dynamic_slice(w, (0, start), (w.shape[0], block_size))
        logits = jax.lax.dot_general(
            x,
            w_block,
            (((1,), (0,)), ((), ())),
            precision=precision,
            preferred_element_type=jnp.float32,
        )
        if dtype is not None:
            logits = logits.astype(dtype)
        logits = _apply_logit_soft_cap(logits, logit_soft_cap)

        if pad:
            logits = _mask_invalid_tail_block(
                logits,
                block_idx=block_idx,
                num_blocks=num_blocks,
                block_size=block_size,
                v_dim=v_dim,
            )

        block_lse = jax.nn.logsumexp(logits, axis=-1)
        logsumexp = jnp.logaddexp(logsumexp, block_lse)

        for k_idx in range(k_dim):
            labels_k = labels[:, k_idx]
            in_block = (labels_k >= start) & (labels_k < start + block_size)
            safe_idx = jnp.where(in_block, labels_k - start, 0)
            block_label_logits = logits[row_indices, safe_idx]
            block_label_logits = jnp.where(in_block, block_label_logits, 0.0)
            label_logit = label_logit + block_label_logits * normalized_label_weights[k_idx]
        return logsumexp, label_logit

    logsumexp, label_logit = jax.lax.fori_loop(0, num_blocks, body, (logsumexp_init, label_logit_init))
    return logsumexp - label_logit, logsumexp


def _linear_bow_cross_entropy_loss_streaming_fwd(
    x: jax.Array,
    labels: jax.Array,
    label_weights: jax.Array,
    w: jax.Array,
    *,
    block_size: int,
    dtype: jnp.dtype | None,
    batch_block_size: int,
    logit_soft_cap: float | None,
    precision: jax.lax.PrecisionLike,
) -> tuple[jax.Array, jax.Array]:
    if batch_block_size <= 0:
        raise ValueError(f"batch_block_size must be positive, got {batch_block_size}.")

    b_dim, h_dim = x.shape
    out_dtype = jnp.dtype(dtype) if dtype is not None else x.dtype
    normalized_label_weights = _normalized_label_weights(label_weights, out_dtype)
    if b_dim % batch_block_size != 0:
        raise ValueError(
            f"batch_block_size must divide batch dimension, got B={b_dim}, batch_block_size={batch_block_size}."
        )

    if batch_block_size >= b_dim:
        return _linear_bow_cross_entropy_loss_streaming(
            x,
            labels,
            normalized_label_weights,
            w,
            block_size=block_size,
            dtype=dtype,
            logit_soft_cap=logit_soft_cap,
            precision=precision,
        )

    k_dim = labels.shape[1]
    loss_init = jnp.zeros((b_dim,), dtype=out_dtype)
    lse_init = jnp.zeros((b_dim,), dtype=out_dtype)
    num_b_blocks = b_dim // batch_block_size

    def body(block_idx, state):
        loss, lse = state
        start = block_idx * batch_block_size
        x_block = jax.lax.dynamic_slice(x, (start, 0), (batch_block_size, h_dim))
        labels_block = jax.lax.dynamic_slice(labels, (start, 0), (batch_block_size, k_dim))

        loss_block, lse_block = _linear_bow_cross_entropy_loss_streaming(
            x_block,
            labels_block,
            normalized_label_weights,
            w,
            block_size=block_size,
            dtype=dtype,
            logit_soft_cap=logit_soft_cap,
            precision=precision,
        )
        loss = jax.lax.dynamic_update_slice(loss, loss_block, (start,))
        lse = jax.lax.dynamic_update_slice(lse, lse_block, (start,))
        return loss, lse

    return jax.lax.fori_loop(0, num_b_blocks, body, (loss_init, lse_init))


def _linear_bow_cross_entropy_loss_target_bwd(
    x: jax.Array,
    labels: jax.Array,
    normalized_label_weights: jax.Array,
    w: jax.Array,
    dout_loss: jax.Array,
    *,
    dtype: jnp.dtype | None,
    logit_soft_cap: float | None,
) -> tuple[jax.Array, jax.Array]:
    target_dtype = jnp.dtype(dtype) if dtype is not None else dout_loss.dtype
    normalized_label_weights = normalized_label_weights.astype(target_dtype)
    target_base = -dout_loss.astype(target_dtype)
    gx = jnp.zeros_like(x)
    gw = jnp.zeros_like(w)

    for k_idx in range(labels.shape[1]):
        labels_k = labels[:, k_idx]
        w_cols = jnp.take(w, labels_k, axis=1).T
        target_delta = target_base * normalized_label_weights[k_idx]

        if logit_soft_cap is not None:
            target_logits = jnp.sum(x.astype(jnp.float32) * w_cols.astype(jnp.float32), axis=-1)
            if dtype is not None:
                target_logits = target_logits.astype(dtype)
            tanh_val = jnp.tanh(target_logits / logit_soft_cap)
            target_delta = target_delta * (1.0 - tanh_val**2).astype(target_dtype)

        gx = gx + (target_delta[:, None] * w_cols.astype(target_dtype)).astype(gx.dtype)
        gw = gw.at[:, labels_k].add((x.astype(target_dtype).T * target_delta[None, :]).astype(gw.dtype))

    return gx, gw


def _linear_bow_cross_entropy_loss_streaming_bwd(
    x: jax.Array,
    labels: jax.Array,
    label_weights: jax.Array,
    w: jax.Array,
    lse: jax.Array,
    dout_loss: jax.Array,
    dout_lse: jax.Array,
    *,
    block_size: int,
    dtype: jnp.dtype | None,
    batch_block_size: int,
    logit_soft_cap: float | None,
    precision: jax.lax.PrecisionLike,
    include_lse_cotangent: bool,
) -> tuple[jax.Array, jax.Array]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    b_dim, h_dim = x.shape
    if batch_block_size <= 0:
        raise ValueError(f"batch_block_size must be positive, got {batch_block_size}.")
    if b_dim % batch_block_size != 0:
        raise ValueError(
            f"batch_block_size must divide batch dimension, got B={b_dim}, batch_block_size={batch_block_size}."
        )

    v_dim = w.shape[1]
    normalized_label_weights = _normalized_label_weights(label_weights, lse.dtype)

    pad = (-v_dim) % block_size
    if pad:
        w_padded = jnp.pad(w, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    else:
        w_padded = w

    v_padded = v_dim + pad
    num_blocks = v_padded // block_size
    lse_dtype = lse.dtype
    dout_loss = dout_loss.astype(lse_dtype)
    if include_lse_cotangent:
        dout_lse = dout_lse.astype(lse_dtype)
    else:
        dout_lse = None
    gx_target, gw_target = _linear_bow_cross_entropy_loss_target_bwd(
        x,
        labels,
        normalized_label_weights,
        w,
        dout_loss,
        dtype=dtype,
        logit_soft_cap=logit_soft_cap,
    )
    gx_init = jnp.zeros_like(x)
    gw_init = jnp.zeros((h_dim, v_padded), dtype=w.dtype)
    num_b_blocks = b_dim // batch_block_size

    def body(block_idx, state):
        gx, gw = state
        start = block_idx * block_size

        w_block = jax.lax.dynamic_slice(w_padded, (0, start), (h_dim, block_size))

        def batch_body(batch_block_idx, batch_state):
            gx_inner, gw_block = batch_state
            batch_start = batch_block_idx * batch_block_size
            x_block = jax.lax.dynamic_slice(x, (batch_start, 0), (batch_block_size, h_dim))
            lse_block = jax.lax.dynamic_slice(lse, (batch_start,), (batch_block_size,))
            dout_loss_block = jax.lax.dynamic_slice(dout_loss, (batch_start,), (batch_block_size,))

            logits = jax.lax.dot_general(
                x_block,
                w_block,
                (((1,), (0,)), ((), ())),
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            if dtype is not None:
                logits = logits.astype(dtype)

            cap_deriv = jnp.asarray(1.0, dtype=logits.dtype)
            if logit_soft_cap is not None:
                tanh_arg = logits / logit_soft_cap
                tanh_val = jnp.tanh(tanh_arg)
                logits = tanh_val * logit_soft_cap
                cap_deriv = (1.0 - tanh_val**2).astype(logits.dtype)

            if pad:
                logits = _mask_invalid_tail_block(
                    logits,
                    block_idx=block_idx,
                    num_blocks=num_blocks,
                    block_size=block_size,
                    v_dim=v_dim,
                )
            probs = jnp.exp(logits - lse_block[:, None].astype(logits.dtype))
            delta_scale = dout_loss_block[:, None].astype(logits.dtype)
            if include_lse_cotangent:
                dout_lse_block = jax.lax.dynamic_slice(dout_lse, (batch_start,), (batch_block_size,))
                delta_scale = delta_scale + dout_lse_block[:, None].astype(logits.dtype)
            delta = delta_scale * probs
            delta = (delta * cap_deriv).astype(logits.dtype)

            gx_block = jax.lax.dot_general(
                delta,
                w_block,
                (((1,), (1,)), ((), ())),
                precision=precision,
                preferred_element_type=jnp.float32,
            ).astype(gx.dtype)
            gw_block_update = jax.lax.dot_general(
                x_block,
                delta,
                (((0,), (0,)), ((), ())),
                precision=precision,
                preferred_element_type=jnp.float32,
            ).astype(gw.dtype)

            current_gx_block = jax.lax.dynamic_slice(gx_inner, (batch_start, 0), (batch_block_size, h_dim))
            gx_inner = jax.lax.dynamic_update_slice(gx_inner, current_gx_block + gx_block, (batch_start, 0))
            return gx_inner, gw_block + gw_block_update

        gw_block_init = jnp.zeros((h_dim, block_size), dtype=gw.dtype)
        gx, gw_block = jax.lax.fori_loop(0, num_b_blocks, batch_body, (gx, gw_block_init))
        gw = jax.lax.dynamic_update_slice(gw, gw_block, (0, start))
        return gx, gw

    gx, gw = jax.lax.fori_loop(0, num_blocks, body, (gx_init, gw_init))
    return gx + gx_target, gw[:, :v_dim] + gw_target


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _linear_bow_cross_entropy_loss_streaming_custom_vjp(
    block_size: int,
    batch_block_size: int,
    dtype: jnp.dtype | None,
    logit_soft_cap: float | None,
    precision: jax.lax.PrecisionLike,
    x: jax.Array,
    labels: jax.Array,
    label_weights: jax.Array,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return _linear_bow_cross_entropy_loss_streaming_fwd(
        x,
        labels,
        label_weights,
        w,
        block_size=block_size,
        dtype=dtype,
        batch_block_size=batch_block_size,
        logit_soft_cap=logit_soft_cap,
        precision=precision,
    )


def _linear_bow_cross_entropy_loss_streaming_custom_vjp_fwd(
    block_size: int,
    batch_block_size: int,
    dtype: jnp.dtype | None,
    logit_soft_cap: float | None,
    precision: jax.lax.PrecisionLike,
    x: jax.Array,
    labels: jax.Array,
    label_weights: jax.Array,
    w: jax.Array,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    loss, lse = _linear_bow_cross_entropy_loss_streaming_fwd(
        x,
        labels,
        label_weights,
        w,
        block_size=block_size,
        dtype=dtype,
        batch_block_size=batch_block_size,
        logit_soft_cap=logit_soft_cap,
        precision=precision,
    )
    return (loss, lse), (x, labels, label_weights, w, lse)


def _linear_bow_cross_entropy_loss_streaming_custom_vjp_bwd(
    block_size: int,
    batch_block_size: int,
    dtype: jnp.dtype | None,
    logit_soft_cap: float | None,
    precision: jax.lax.PrecisionLike,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    cotangents: tuple[jax.Array | jax.custom_derivatives.SymbolicZero, jax.Array | jax.custom_derivatives.SymbolicZero],
) -> tuple[jax.Array, None, None, jax.Array]:
    x, labels, label_weights, w, lse = residuals
    dout_loss, dout_lse = cotangents
    include_lse_cotangent = not isinstance(dout_lse, jax.custom_derivatives.SymbolicZero)
    dout_loss_arr = _materialize_cotangent(dout_loss, lse)
    if include_lse_cotangent:
        dout_lse_arr = _materialize_cotangent(dout_lse, lse)
    else:
        dout_lse_arr = jnp.zeros((), dtype=lse.dtype)
    gx, gw = _linear_bow_cross_entropy_loss_streaming_bwd(
        x,
        labels,
        label_weights,
        w,
        lse,
        dout_loss_arr,
        dout_lse_arr,
        block_size=block_size,
        dtype=dtype,
        batch_block_size=batch_block_size,
        logit_soft_cap=logit_soft_cap,
        precision=precision,
        include_lse_cotangent=include_lse_cotangent,
    )
    return gx, None, None, gw


_linear_bow_cross_entropy_loss_streaming_custom_vjp.defvjp(
    _linear_bow_cross_entropy_loss_streaming_custom_vjp_fwd,
    _linear_bow_cross_entropy_loss_streaming_custom_vjp_bwd,
)


def _linear_bow_cross_entropy_loss_xla(
    x: jax.Array,
    labels: jax.Array,
    label_weights: jax.Array,
    w: jax.Array,
    *,
    block_sizes: BlockSizes | None = None,
    dtype: jnp.dtype | None = jnp.float32,
    logit_soft_cap: float | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> tuple[jax.Array, jax.Array]:
    if block_sizes is None:
        v_block_size = infer_xla_v_block_size(x.shape[0], x.shape[1], w.shape[1], dtype=dtype)
        b_block_size = _resolve_xla_batch_block_size(
            x.shape[0],
            v_block_size,
            _infer_tuned_xla_batch_block_size(
                x.shape[0],
                x.shape[1],
                w.shape[1],
                dtype=dtype,
                x_dtype=x.dtype,
                w_dtype=w.dtype,
            ),
            strict=False,
        )
    else:
        v_block_size = block_sizes.v_block_size
        b_block_size = _resolve_xla_batch_block_size(x.shape[0], v_block_size, block_sizes.b_block_size, strict=True)

    return _linear_bow_cross_entropy_loss_streaming_custom_vjp(
        v_block_size,
        b_block_size,
        dtype,
        logit_soft_cap,
        precision,
        x,
        labels,
        label_weights,
        w,
    )


def _validate_inputs(hidden: jax.Array, lm_head: jax.Array, labels: jax.Array, label_weights: jax.Array) -> None:
    if lm_head.ndim != 2:
        raise ValueError(f"lm_head must be 2D (hidden_dim, vocab), got shape={lm_head.shape}")
    if hidden.ndim < 2:
        raise ValueError(f"hidden must have shape (..., hidden_dim), got shape={hidden.shape}")
    hidden_dim = hidden.shape[-1]
    if lm_head.shape[0] != hidden_dim:
        raise ValueError(f"hidden_dim mismatch: hidden={hidden_dim}, lm_head={lm_head.shape[0]}")
    if labels.ndim < 2:
        raise ValueError(f"labels must have shape (..., K), got shape={labels.shape}")
    if labels.shape[:-1] != hidden.shape[:-1]:
        raise ValueError(
            f"labels prefix shape must match hidden prefix shape: labels={labels.shape}, hidden={hidden.shape}"
        )
    if label_weights.ndim != 1:
        raise ValueError(f"label_weights must have shape (K,), got shape={label_weights.shape}")
    if label_weights.shape[0] != labels.shape[-1]:
        raise ValueError(
            f"label_weights length must match labels K dimension: {label_weights.shape[0]} != {labels.shape[-1]}"
        )


@named_call
def fused_bow_cross_entropy_loss(
    hidden: jax.Array,
    lm_head: jax.Array,
    labels: jax.Array,
    *,
    label_weights: jax.Array,
    weight: jax.Array | None = None,
    reduction: str = "mean",
    logsumexp_weight: float | None = None,
    dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    block_sizes: BlockSizes | None = None,
) -> jax.Array:
    """Compute fused weighted bag-of-words cross-entropy.

    Args:
        hidden: Array with shape (..., hidden_dim).
        lm_head: Array with shape (hidden_dim, vocab_size).
        labels: Integer target ids with shape (..., K).
        label_weights: Per-target weights with shape (K,).
        weight: Optional per-example weights with shape labels.shape[:-1].
        reduction: One of {"mean", "sum", "none"}.
        logsumexp_weight: Optional z-loss weight (logsumexp^2 term).
        dtype: Accumulator dtype for logits/logsumexp.
        precision: Optional matmul precision override.
        block_sizes: Optional XLA streaming tile sizes.

    Returns:
        If reduction=="none": array with shape labels.shape[:-1].
        Else: scalar array.
    """
    _validate_inputs(hidden, lm_head, labels, label_weights)
    if weight is not None and weight.shape != labels.shape[:-1]:
        raise ValueError(f"weight shape must match labels prefix shape: weight={weight.shape}, labels={labels.shape}")

    if reduction == "none":
        reduction_mode = None
    elif reduction in ("sum", "mean"):
        reduction_mode = reduction
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    hidden_dim = hidden.shape[-1]
    mesh = _current_mesh()
    has_mesh = mesh is not None and not mesh.empty
    weight_array = weight if weight is not None else jnp.ones(labels.shape[:-1], dtype=dtype)
    batch_axis_spec = _batch_axis_spec(hidden) if has_mesh else None
    batch_axis_names = _axis_names_from_spec(batch_axis_spec) if has_mesh else ()

    def _loss_shard(
        shard_hidden: jax.Array,
        shard_lm_head: jax.Array,
        shard_labels: jax.Array,
        shard_label_weights: jax.Array,
        shard_weight: jax.Array,
    ) -> jax.Array:
        flat_hidden = shard_hidden.reshape((-1, hidden_dim))
        flat_labels = shard_labels.reshape((-1, shard_labels.shape[-1])).astype(jnp.int32)
        flat_weight = shard_weight.reshape((-1,)).astype(dtype)

        loss, lse = _linear_bow_cross_entropy_loss_xla(
            flat_hidden,
            flat_labels,
            shard_label_weights,
            shard_lm_head,
            block_sizes=block_sizes,
            dtype=dtype,
            logit_soft_cap=None,
            precision=precision,
        )
        if logsumexp_weight is not None:
            loss = loss + jnp.asarray(logsumexp_weight, dtype=loss.dtype) * (lse**2)
        loss = loss * flat_weight

        if reduction_mode is None:
            return loss.reshape(shard_labels.shape[:-1])

        local_sum = jnp.sum(loss)
        local_denom = jnp.sum(flat_weight)
        total_sum = _psum_over_axes(local_sum, batch_axis_names)
        if reduction_mode == "sum":
            return total_sum
        total_denom = _psum_over_axes(local_denom, batch_axis_names)
        return jnp.where(total_denom != 0, total_sum / total_denom, jnp.zeros_like(total_denom))

    if not has_mesh:
        return _loss_shard(hidden, lm_head, labels, label_weights, weight_array)

    hidden_spec = P(batch_axis_spec)
    lm_head_spec = P(None, None)
    label_spec = P(batch_axis_spec)
    label_weight_spec = P(None)
    hidden = _reshard_for_shard_map(hidden, mesh, hidden_spec)
    lm_head = _reshard_for_shard_map(lm_head, mesh, lm_head_spec)
    labels = _reshard_for_shard_map(labels, mesh, label_spec)
    label_weights = _reshard_for_shard_map(label_weights, mesh, label_weight_spec)
    weight_array = _reshard_for_shard_map(weight_array, mesh, label_spec)

    out_specs = label_spec if reduction_mode is None else P()
    return jax.shard_map(
        _loss_shard,
        mesh=mesh,
        in_specs=(hidden_spec, lm_head_spec, label_spec, label_weight_spec, label_spec),
        out_specs=out_specs,
        check_vma=False,
    )(hidden, lm_head, labels, label_weights, weight_array)


fused_linear_softmax_cross_entropy_loss_multilabel = fused_bow_cross_entropy_loss


def _naive_bow_cross_entropy_loss(
    hidden: jax.Array,
    lm_head: jax.Array,
    labels: jax.Array,
    *,
    label_weights: jax.Array,
    weight: jax.Array | None = None,
    reduction: str = "mean",
    logsumexp_weight: float | None = None,
    dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
) -> jax.Array:
    logits = jax.lax.dot_general(
        hidden,
        lm_head,
        (((hidden.ndim - 1,), (0,)), ((), ())),
        precision=precision,
    ).astype(dtype)
    lse = jax.nn.logsumexp(logits, axis=-1)
    flat_logits = logits.reshape((-1, logits.shape[-1]))
    flat_labels = labels.reshape((-1, labels.shape[-1]))
    target_logits = flat_logits[jnp.arange(flat_logits.shape[0])[:, None], flat_labels].reshape(labels.shape)
    normalized_weights = _normalized_label_weights(label_weights, dtype)
    target_logit = jnp.sum(target_logits * normalized_weights, axis=-1)
    loss = lse - target_logit
    if logsumexp_weight is not None:
        loss = loss + jnp.asarray(logsumexp_weight, dtype=loss.dtype) * (lse**2)
    if weight is not None:
        weight = weight.astype(loss.dtype)
        loss = loss * weight
    if reduction == "none":
        return loss
    if reduction == "sum":
        return jnp.sum(loss)
    if reduction == "mean":
        if weight is None:
            return jnp.mean(loss)
        denom = jnp.sum(weight)
        return jnp.where(denom != 0, jnp.sum(loss) / denom, jnp.zeros_like(denom))
    raise ValueError(f"Unknown reduction: {reduction}")


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    hidden_key, lm_head_key, labels_key = jax.random.split(key, 3)
    hidden = jax.random.normal(hidden_key, (2, 3, 7), dtype=jnp.float32)
    lm_head = jax.random.normal(lm_head_key, (7, 17), dtype=jnp.float32)
    labels = jax.random.randint(labels_key, (2, 3, 4), minval=0, maxval=17, dtype=jnp.int32)
    label_weights = jnp.asarray([1.0, 0.5, 1.0 / 3.0, 0.25], dtype=jnp.float32)
    weight = jnp.asarray([[1.0, 1.0, 0.0], [0.5, 1.0, 1.0]], dtype=jnp.float32)
    block_sizes = BlockSizes(b_block_size=2, h_block_size=7, v_block_size=5)

    loss = fused_bow_cross_entropy_loss(
        hidden,
        lm_head,
        labels,
        label_weights=label_weights,
        weight=weight,
        reduction="mean",
        logsumexp_weight=1.0e-4,
        block_sizes=block_sizes,
    )
    loss_ref = _naive_bow_cross_entropy_loss(
        hidden,
        lm_head,
        labels,
        label_weights=label_weights,
        weight=weight,
        reduction="mean",
        logsumexp_weight=1.0e-4,
    )
    np.testing.assert_allclose(loss, loss_ref, rtol=2.0e-5, atol=2.0e-5)

    loss_none = jax.jit(fused_bow_cross_entropy_loss, static_argnames=("reduction", "block_sizes"))(
        hidden,
        lm_head,
        labels,
        label_weights=label_weights,
        weight=weight,
        reduction="none",
        logsumexp_weight=1.0e-4,
        block_sizes=block_sizes,
    )
    loss_none_ref = _naive_bow_cross_entropy_loss(
        hidden,
        lm_head,
        labels,
        label_weights=label_weights,
        weight=weight,
        reduction="none",
        logsumexp_weight=1.0e-4,
    )
    np.testing.assert_allclose(loss_none, loss_none_ref, rtol=2.0e-5, atol=2.0e-5)

    def fused_scalar(hidden_arg, lm_head_arg):
        return fused_bow_cross_entropy_loss(
            hidden_arg,
            lm_head_arg,
            labels,
            label_weights=label_weights,
            weight=weight,
            reduction="mean",
            logsumexp_weight=1.0e-4,
            block_sizes=block_sizes,
        )

    def naive_scalar(hidden_arg, lm_head_arg):
        return _naive_bow_cross_entropy_loss(
            hidden_arg,
            lm_head_arg,
            labels,
            label_weights=label_weights,
            weight=weight,
            reduction="mean",
            logsumexp_weight=1.0e-4,
        )

    fused_value, fused_grads = jax.value_and_grad(fused_scalar, argnums=(0, 1))(hidden, lm_head)
    naive_value, naive_grads = jax.value_and_grad(naive_scalar, argnums=(0, 1))(hidden, lm_head)
    np.testing.assert_allclose(fused_value, naive_value, rtol=2.0e-5, atol=2.0e-5)
    np.testing.assert_allclose(fused_grads[0], naive_grads[0], rtol=2.0e-5, atol=2.0e-5)
    np.testing.assert_allclose(fused_grads[1], naive_grads[1], rtol=2.0e-5, atol=2.0e-5)

    def fused_scalar_no_z_loss(hidden_arg, lm_head_arg):
        return fused_bow_cross_entropy_loss(
            hidden_arg,
            lm_head_arg,
            labels,
            label_weights=label_weights,
            weight=weight,
            reduction="mean",
            logsumexp_weight=None,
            block_sizes=block_sizes,
        )

    def naive_scalar_no_z_loss(hidden_arg, lm_head_arg):
        return _naive_bow_cross_entropy_loss(
            hidden_arg,
            lm_head_arg,
            labels,
            label_weights=label_weights,
            weight=weight,
            reduction="mean",
            logsumexp_weight=None,
        )

    fused_value_no_z_loss, fused_grads_no_z_loss = jax.value_and_grad(fused_scalar_no_z_loss, argnums=(0, 1))(
        hidden, lm_head
    )
    naive_value_no_z_loss, naive_grads_no_z_loss = jax.value_and_grad(naive_scalar_no_z_loss, argnums=(0, 1))(
        hidden, lm_head
    )
    np.testing.assert_allclose(fused_value_no_z_loss, naive_value_no_z_loss, rtol=2.0e-5, atol=2.0e-5)
    np.testing.assert_allclose(fused_grads_no_z_loss[0], naive_grads_no_z_loss[0], rtol=2.0e-5, atol=2.0e-5)
    np.testing.assert_allclose(fused_grads_no_z_loss[1], naive_grads_no_z_loss[1], rtol=2.0e-5, atol=2.0e-5)
    print("fused_bow_loss self-test passed")
