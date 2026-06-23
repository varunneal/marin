# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Correctness tests for the DeepSeek sequential MTP loss.

The MTP semantics (per-depth embedding/label offsets, valid-position masking, and
the ``L_NTP + (lambda/D) * sum_k L_k`` aggregation) are checked against a transparent
full-logits ``log_softmax`` reference that is independent of the fused CE kernel.
"""

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import Pbatch

from experiments.grug.mtp_deepseek.model import GrugModelConfig, Transformer

VOCAB = 64
SEQ = 16
BATCH = 2


@pytest.fixture(scope="module")
def mesh():
    return jax.make_mesh((1, 1), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))


def _shift_left(x: jax.Array, k: int) -> jax.Array:
    return jnp.concatenate([x[:, k:], x[:, :k] * 0], axis=1)


def _build(depth: int) -> tuple[Transformer, jax.Array, jax.Array]:
    cfg = GrugModelConfig(
        vocab_size=VOCAB,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        max_seq_len=SEQ,
        num_mtp_modules=depth,
    )
    model = Transformer.init(cfg, key=jax.random.PRNGKey(0))
    tokens = jax.random.randint(jax.random.PRNGKey(1), (BATCH, SEQ), 0, VOCAB).astype(jnp.int32)
    loss_weight = jnp.ones((BATCH, SEQ), dtype=jnp.float32)
    return model, tokens, loss_weight


def _reference_loss(model: Transformer, tokens: jax.Array, loss_weight: jax.Array, mtp_lambda: float):
    """Independent full-logits reference; returns (total, ntp)."""
    mask = AttentionMask.causal()
    raw = model._trunk(tokens, mask=mask)
    embeds = model.token_embed.at[tokens].get(out_sharding=Pbatch)

    def ce_mean(hidden, labels, weight):
        logits = jnp.einsum("bsh,hv->bsv", hidden, model.output_proj).astype(jnp.float32)
        logits = jax.sharding.reshard(logits, jax.P(Pbatch[0], None, None))
        logp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.sum(logp * jax.nn.one_hot(labels, VOCAB, dtype=jnp.float32), axis=-1)
        return jnp.sum(nll * weight) / jnp.maximum(jnp.sum(weight), 1.0)

    ntp = ce_mean(model.final_norm(raw), _shift_left(tokens, 1), loss_weight)

    carried = raw
    depth_losses = []
    for k in range(1, model.config.num_mtp_modules + 1):
        carried = model.mtp_modules[k - 1](carried, _shift_left(embeds, k), mask)
        labels_k = _shift_left(tokens, k + 1)
        valid_k = _shift_left(jnp.ones_like(loss_weight), k + 1)
        depth_losses.append(ce_mean(model.final_norm(carried), labels_k, loss_weight * valid_k))

    mtp = sum(depth_losses) / model.config.num_mtp_modules
    return ntp + mtp_lambda * mtp, ntp


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_deepseek_mtp_matches_reference(mesh, depth: int):
    """Sequential MTP loss must equal the independent reference for configurable D."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(depth)
        got = model.next_token_loss(tokens, loss_weight, mtp_lambda=0.3)
        expected, _ = _reference_loss(model, tokens, loss_weight, 0.3)

    assert jnp.isfinite(got)
    assert float(jnp.abs(got - expected)) < 1e-4


@pytest.mark.parametrize("depth", [1, 2])
def test_zero_lambda_reduces_to_next_token_loss(mesh, depth: int):
    """With lambda=0 the MTP modules must not affect the loss (pure NTP)."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(depth)
        ntp_only = model.next_token_loss(tokens, loss_weight, mtp_lambda=0.0)
        _, ntp_ref = _reference_loss(model, tokens, loss_weight, 0.3)

    assert float(jnp.abs(ntp_only - ntp_ref)) < 1e-4


def test_mtp_modules_receive_gradients(mesh):
    """The depth-specific projection must get a non-zero gradient from the MTP loss."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(2)

        def loss_fn(m: Transformer) -> jax.Array:
            return m.next_token_loss(tokens, loss_weight, mtp_lambda=0.3)

        grads = jax.grad(loss_fn)(model)
        proj_grad_norm = float(jnp.linalg.norm(grads.mtp_modules[0].proj))

    assert proj_grad_norm > 0.0


def test_reduction_none_returns_per_position_next_token_loss(mesh):
    """Eval path (reduction='none') yields per-position NTP losses with shape [B, S]."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(1)
        per_pos = model.next_token_loss(tokens, loss_weight, reduction="none", mtp_lambda=0.3)

    assert per_pos.shape == (BATCH, SEQ)


@pytest.mark.parametrize("depth", [1, 2])
def test_return_depth_losses(mesh, depth: int):
    """return_depth_losses=True yields per-depth scalars consistent with the total."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(depth)
        total, depth_dict = model.next_token_loss(tokens, loss_weight, mtp_lambda=0.3, return_depth_losses=True)

    assert "ntp" in depth_dict
    for k in range(1, depth + 1):
        assert f"mtp_{k}" in depth_dict
        assert depth_dict[f"mtp_{k}"].shape == ()
        assert jnp.isfinite(depth_dict[f"mtp_{k}"])

    # Verify total = ntp + 0.3 * mean(mtp depths)
    mtp_mean = sum(float(depth_dict[f"mtp_{k}"]) for k in range(1, depth + 1)) / depth
    expected = float(depth_dict["ntp"]) + 0.3 * mtp_mean
    assert abs(float(total) - expected) < 1e-4


@pytest.mark.parametrize("depth", [1, 2])
def test_mtp_losses_method(mesh, depth: int):
    """mtp_losses() returns per-depth scalars matching the reference."""
    with jax.set_mesh(mesh):
        model, tokens, loss_weight = _build(depth)
        losses = model.mtp_losses(tokens, loss_weight)

    assert "ntp" in losses
    for k in range(1, depth + 1):
        assert f"mtp_{k}" in losses
        assert losses[f"mtp_{k}"].shape == ()
        assert jnp.isfinite(losses[f"mtp_{k}"])

    # Should match return_depth_losses values (both compute the same thing)
    with jax.set_mesh(mesh):
        _, depth_dict = model.next_token_loss(tokens, loss_weight, mtp_lambda=0.3, return_depth_losses=True)
    for key in losses:
        assert abs(float(losses[key]) - float(depth_dict[key])) < 1e-4
