# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from haliax.jax_utils import named_call
from jax import random
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from jaxtyping import Array, Float, Int, PRNGKeyArray
from levanter.analysis.backward_flow import (
    is_backward_flow_active,
    log_backward_activation,
    trace_backward_activation,
    trace_grads,
)
from levanter.grug.attention import AttentionMask, RotaryConfig, apply_rotary_embedding, attention
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import Pbatch, Pembed_vocab, Plm_head, Plogits, unshard


@dataclass(frozen=True)
class GrugModelConfig:
    """Hyperparameters for the Grug Llama-style transformer."""

    vocab_size: int
    hidden_dim: int = 2048
    intermediate_dim: int = 5632
    num_layers: int = 24
    num_heads: int = 16
    num_kv_heads: int = 16
    head_dim: int | None = None
    max_seq_len: int = 4096
    layer_norm_eps: float = 1e-5
    initializer_std: float = 0.02
    rope: RotaryConfig = dataclasses.field(default_factory=RotaryConfig)
    num_mtp_heads: int = 2  # Auxiliary MTP heads predicting offsets 2..K+1

    def __post_init__(self) -> None:
        _ = self.inferred_head_dim
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

    @property
    def inferred_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} is not divisible by num_heads={self.num_heads}; set head_dim explicitly"
            )
        return self.hidden_dim // self.num_heads


class CausalSelfAttention(eqx.Module):
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    cfg: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_o = random.split(key, 4)
        d_model, n_heads, n_kv_heads, head_dim = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d_model, n_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_k=reshard(_init_weight(k_k, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_v=reshard(_init_weight(k_v, (d_model, n_kv_heads * head_dim), cfg.initializer_std), P("data", "model")),
            w_o=reshard(_init_weight(k_o, (n_heads * head_dim, d_model), cfg.initializer_std), P("model", "data")),
            cfg=cfg,
        )

    @trace_grads
    @named_call
    def __call__(self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array) -> Float[Array, "B S D"]:
        head_dim = self.cfg.inferred_head_dim
        seq_len = x.shape[1]

        q = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_q), "... (n d) -> ... n d", d=head_dim)
        k = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_v), "... (m d) -> ... m d", d=head_dim)
        q, k = apply_rotary_embedding(q, k, seq_len=seq_len, head_dim=head_dim, rope=self.cfg.rope)
        attn_out = attention(q, k, v, mask)
        attn_out = rearrange(attn_out, "... n d -> ... (n d)")
        return jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=Pbatch)


class MLP(eqx.Module):
    mlp_up: jax.Array
    mlp_down: jax.Array

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "MLP":
        k_up, k_down = random.split(key, 2)
        d_model, d_ff = cfg.hidden_dim, cfg.intermediate_dim
        return MLP(
            mlp_up=reshard(_init_weight(k_up, (d_model, d_ff), cfg.initializer_std), P("data", "model")),
            mlp_down=reshard(_init_weight(k_down, (d_ff, d_model), cfg.initializer_std), P("model", "data")),
        )

    @trace_grads
    @named_call
    def __call__(self, x: Float[Array, "B S D"]) -> Float[Array, "B S D"]:
        up = jnp.einsum("bsh,hm->bsm", x, self.mlp_up)
        activated = jax.nn.relu(up)
        return jnp.einsum("bsm,mh->bsh", activated, self.mlp_down, out_sharding=Pbatch)


class RMSNorm(eqx.Module):
    weight: jax.Array
    eps: float = eqx.field(static=True)

    @staticmethod
    def init(dim: int, eps: float) -> "RMSNorm":
        return RMSNorm(weight=jnp.ones((dim,), dtype=jnp.float32), eps=eps)

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        weight = unshard(self.weight)
        dtype = x.dtype
        x = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        normed = x * jax.lax.rsqrt(variance + self.eps)
        return (normed * weight).astype(dtype)


class Block(eqx.Module):
    rms_attn: RMSNorm
    attn: CausalSelfAttention
    rms_mlp: RMSNorm
    mlp: MLP

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Block":
        attn_key, mlp_key = random.split(key, 2)
        return Block(
            rms_attn=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            attn=CausalSelfAttention.init(cfg, key=attn_key),
            rms_mlp=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            mlp=MLP.init(cfg, key=mlp_key),
        )

    @named_call
    def __call__(self, x: Float[Array, "B S D"], mask: AttentionMask | jax.Array) -> Float[Array, "B S D"]:
        x = trace_backward_activation(x, "resid_in")
        x = x + self.attn(self.rms_attn(x), mask)
        x = trace_backward_activation(x, "resid_post_attn")
        x = x + self.mlp(self.rms_mlp(x))
        return trace_backward_activation(x, "resid_out")


class Transformer(eqx.Module):
    token_embed: jax.Array
    output_proj: jax.Array  # [D, V] — shared unembedding (NTP + aux heads)
    blocks: tuple[Block, ...]
    final_norm: RMSNorm
    mtp_blocks: tuple[Block, ...] | None  # K independent transformer blocks, one per MTP head
    mtp_norms: tuple[RMSNorm, ...] | None  # K independent RMSNorms, one per MTP head
    config: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Transformer":
        num_keys = cfg.num_layers + 2 + cfg.num_mtp_heads
        keys = random.split(key, num_keys)
        embed_key, out_key = keys[0], keys[1]
        block_keys = keys[2 : cfg.num_layers + 2]

        token_embed = reshard(
            _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std), Pembed_vocab
        )
        output_proj = reshard(_init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std), Plm_head)
        blocks = tuple(Block.init(cfg, key=layer_key) for layer_key in block_keys)
        final_norm = RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps)

        mtp_blocks = None
        mtp_norms = None
        if cfg.num_mtp_heads > 0:
            mtp_keys = keys[cfg.num_layers + 2:]
            mtp_blocks = tuple(Block.init(cfg, key=k) for k in mtp_keys)
            mtp_norms = tuple(RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps) for _ in range(cfg.num_mtp_heads))

        return Transformer(
            token_embed=token_embed,
            output_proj=output_proj,
            blocks=blocks,
            final_norm=final_norm,
            mtp_blocks=mtp_blocks,
            mtp_norms=mtp_norms,
            config=cfg,
        )

    @named_call
    def __call__(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S D"]:
        if mask is None:
            mask = AttentionMask.causal()

        with jax.named_scope("token_embed"):
            hidden = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
            hidden = log_backward_activation(hidden)
        for i, block in enumerate(self.blocks):
            with jax.named_scope(f"block_{i}"):
                block_fn = block if is_backward_flow_active() else eqx.filter_checkpoint(block)
                hidden = block_fn(hidden, mask)
        with jax.named_scope("final_norm"):
            hidden = self.final_norm(hidden)
            return log_backward_activation(hidden)

    @named_call
    def logits(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S V"]:
        hidden = self(token_ids, mask=mask)
        return jnp.einsum("bsh,hd->bsd", hidden, self.output_proj, out_sharding=Plogits)

    def next_token_loss(
        self,
        token_ids: Int[Array, "B S"],
        loss_weight: Float[Array, "B S"],
        *,
        mask: AttentionMask | jax.Array | None = None,
        reduction: str = "mean",
        logsumexp_weight: float | None = None,
        loss_dtype: jnp.dtype = jnp.float32,
        mtp_lambda: float = 0.0,
    ) -> jax.Array:
        """Compute NTP loss + optional Gloeckle MTP head losses.

        Each MTP head is a full transformer block that transforms the trunk's
        final hidden state, then decodes through the shared output_proj.
        Head k predicts offset k+2. Total = L_ntp + mtp_lambda * mean(aux_losses).
        """
        hidden = self(token_ids, mask=mask)
        if mask is None:
            mask = AttentionMask.causal()
        labels = jnp.concatenate([token_ids[:, 1:], token_ids[:, :1] * 0], axis=1).astype(jnp.int32)
        loss_weight_f = loss_weight.astype(loss_dtype)

        if reduction == "none":
            return fused_linear_softmax_cross_entropy_loss(
                hidden,
                self.output_proj,
                labels,
                weight=loss_weight_f,
                reduction="none",
                logsumexp_weight=logsumexp_weight,
                dtype=loss_dtype,
            )

        if mtp_lambda == 0.0 or self.mtp_blocks is None:
            return fused_linear_softmax_cross_entropy_loss(
                hidden,
                self.output_proj,
                labels,
                weight=loss_weight_f,
                reduction=reduction,
                logsumexp_weight=logsumexp_weight,
                dtype=loss_dtype,
            )

        # Compute all MTP head hidden states, then do one batched CE pass.
        K = self.config.num_mtp_heads
        all_hidden = [hidden]
        all_labels = [labels]
        all_weights = [loss_weight_f]

        for k in range(K):
            offset = k + 2
            with jax.named_scope(f"mtp_head_{k}"):
                head_hidden = self.mtp_blocks[k](hidden, mask)
                head_hidden = self.mtp_norms[k](head_hidden)
            all_hidden.append(head_hidden)

            labels_k = jnp.concatenate(
                [token_ids[:, offset:], token_ids[:, :offset] * 0], axis=1
            ).astype(jnp.int32)
            mask_k = jnp.concatenate(
                [loss_weight_f[:, offset:] * 0 + 1.0, loss_weight_f[:, :offset] * 0], axis=1
            )
            all_labels.append(labels_k)
            all_weights.append(loss_weight_f * mask_k)

        # Single fused CE over [NTP + K heads] concatenated along batch dim.
        cat_hidden = jnp.concatenate(all_hidden, axis=0)   # [(1+K)*B, S, D]
        cat_labels = jnp.concatenate(all_labels, axis=0)   # [(1+K)*B, S]
        cat_weights = jnp.concatenate(all_weights, axis=0) # [(1+K)*B, S]

        cat_loss = fused_linear_softmax_cross_entropy_loss(
            cat_hidden,
            self.output_proj,
            cat_labels,
            weight=cat_weights,
            reduction="none",
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
        )  # [(1+K)*B, S]

        B = hidden.shape[0]
        ntp_loss_per_pos = cat_loss[:B]
        aux_loss_per_pos = cat_loss[B:]

        # NTP: weighted mean
        ntp_weight_sum = jnp.sum(all_weights[0])
        ntp_loss = jnp.sum(ntp_loss_per_pos) / jnp.where(ntp_weight_sum != 0, ntp_weight_sum, 1.0)

        # Aux: weighted mean across all K heads
        aux_weight_cat = jnp.concatenate(all_weights[1:], axis=0)
        aux_weight_sum = jnp.sum(aux_weight_cat)
        aux_loss = jnp.sum(aux_loss_per_pos) / jnp.where(aux_weight_sum != 0, aux_weight_sum, 1.0)

        return ntp_loss + mtp_lambda * aux_loss


def _init_weight(key: PRNGKeyArray, shape: tuple[int, ...], std: float) -> Float[Array, "..."]:
    return std * random.truncated_normal(key, -3, 3, shape)


def debug_mesh_and_token_pspec(num_devices: int, model_axis_size: int = 1) -> tuple[jax.sharding.AbstractMesh, P]:
    """Return a small abstract mesh and token sharding for lowering contract tests."""
    if num_devices <= 0:
        raise ValueError(f"num_devices must be positive, got {num_devices}")
    if model_axis_size <= 0:
        raise ValueError(f"model_axis_size must be positive, got {model_axis_size}")
    if num_devices % model_axis_size != 0:
        raise ValueError(f"num_devices ({num_devices}) must be divisible by model_axis_size ({model_axis_size})")
    data_axis_size = num_devices // model_axis_size
    mesh = jax.sharding.AbstractMesh(
        axis_sizes=(data_axis_size, model_axis_size),
        axis_names=("data", "model"),
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Explicit,
        ),
    )
    return mesh, P(("data",), None)


__all__ = [
    "MLP",
    "Block",
    "CausalSelfAttention",
    "GrugModelConfig",
    "RMSNorm",
    "Transformer",
    "debug_mesh_and_token_pspec",
]
