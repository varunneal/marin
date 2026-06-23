# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-style Multi-Token Prediction (MTP).

Faithful to the DeepSeek-V3 technical report. Unlike the Gloeckle heads variant
(``mtp_heads``), which predicts ``D`` additional tokens in parallel from the same
trunk hidden state, this variant uses ``D`` *sequential* MTP modules and keeps the
complete causal chain at each prediction depth (EAGLE-style).

The ``k``-th MTP module (1-indexed) consists of:
  - a shared embedding ``Emb`` (the main model's ``token_embed``),
  - a shared output head ``OutHead`` (the main model's ``final_norm`` + ``output_proj``),
  - two RMSNorms (applied to the carried hidden state and to the input embedding),
  - a projection ``M_k`` of shape ``[2d, d]``,
  - a Transformer block ``TRM_k``.

For input token ``t_i`` at depth ``k`` we combine the depth-``(k-1)`` representation
``h_i^{k-1}`` with the embedding of the ``(i+k)``-th token:

    h'_i^k = M_k [RMSNorm(h_i^{k-1}) ; RMSNorm(Emb(t_{i+k}))]
    h_i^k  = TRM_k(h'_i^k)
    P_{i+k+1}^k = OutHead(h_i^k)

where ``h_i^0`` is the main model's (pre-final-norm) residual-stream output. Each
depth contributes a cross-entropy loss against ``t_{i+k+1}``; the total objective is

    L = L_NTP + (lambda / D) * sum_k L_MTP^k.
"""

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
    num_mtp_modules: int = 1  # D: number of sequential DeepSeek MTP modules. 0 disables MTP.

    def __post_init__(self) -> None:
        _ = self.inferred_head_dim
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.num_mtp_modules < 0:
            raise ValueError("num_mtp_modules must be non-negative")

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


class MTPModule(eqx.Module):
    """A single DeepSeek MTP module (depth ``k``).

    Owns the depth-specific parameters: two RMSNorms, the ``[2d, d]`` projection
    ``M_k``, and a Transformer block ``TRM_k``. The embedding and output head are
    shared with the main model and therefore live on the parent ``Transformer``.
    """

    hidden_norm: RMSNorm  # RMSNorm applied to the carried representation h^{k-1}
    embed_norm: RMSNorm  # RMSNorm applied to Emb(t_{i+k})
    proj: jax.Array  # M_k: [2d, d], maps the concatenated [h_norm ; emb_norm] back to d
    block: Block

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "MTPModule":
        proj_key, block_key = random.split(key, 2)
        proj = reshard(
            _init_weight(proj_key, (2 * cfg.hidden_dim, cfg.hidden_dim), cfg.initializer_std), P("model", "data")
        )
        return MTPModule(
            hidden_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            embed_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            proj=proj,
            block=Block.init(cfg, key=block_key),
        )

    @named_call
    def __call__(
        self,
        carried_hidden: Float[Array, "B S D"],
        next_embed: Float[Array, "B S D"],
        mask: AttentionMask | jax.Array,
    ) -> Float[Array, "B S D"]:
        """Run one MTP depth, returning the raw (pre-output-head) residual h^k."""
        combined = jnp.concatenate(
            [self.hidden_norm(carried_hidden), self.embed_norm(next_embed)], axis=-1
        )  # [B, S, 2D]
        projected = jnp.einsum("bst,td->bsd", combined, self.proj, out_sharding=Pbatch)
        return self.block(projected, mask)


class Transformer(eqx.Module):
    token_embed: jax.Array
    output_proj: jax.Array  # [D, V] — shared unembedding (main NTP + all MTP depths)
    blocks: tuple[Block, ...]
    final_norm: RMSNorm  # shared pre-head norm (main NTP + all MTP depths)
    mtp_modules: tuple[MTPModule, ...] | None  # D sequential DeepSeek MTP modules
    config: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Transformer":
        num_keys = cfg.num_layers + 2 + cfg.num_mtp_modules
        keys = random.split(key, num_keys)
        embed_key, out_key = keys[0], keys[1]
        block_keys = keys[2 : cfg.num_layers + 2]

        token_embed = reshard(
            _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std), Pembed_vocab
        )
        output_proj = reshard(_init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std), Plm_head)
        blocks = tuple(Block.init(cfg, key=layer_key) for layer_key in block_keys)
        final_norm = RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps)

        mtp_modules = None
        if cfg.num_mtp_modules > 0:
            mtp_keys = keys[cfg.num_layers + 2 :]
            mtp_modules = tuple(MTPModule.init(cfg, key=k) for k in mtp_keys)

        return Transformer(
            token_embed=token_embed,
            output_proj=output_proj,
            blocks=blocks,
            final_norm=final_norm,
            mtp_modules=mtp_modules,
            config=cfg,
        )

    def _trunk(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S D"]:
        """Run the main transformer, returning the pre-final-norm residual stream."""
        if mask is None:
            mask = AttentionMask.causal()

        with jax.named_scope("token_embed"):
            hidden = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
            hidden = log_backward_activation(hidden)
        for i, block in enumerate(self.blocks):
            with jax.named_scope(f"block_{i}"):
                block_fn = block if is_backward_flow_active() else eqx.filter_checkpoint(block)
                hidden = block_fn(hidden, mask)
        return hidden

    @named_call
    def __call__(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S D"]:
        hidden = self._trunk(token_ids, mask=mask)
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
        return_depth_losses: bool = False,
    ) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
        """Compute the NTP loss plus the DeepSeek sequential MTP loss.

        The main model predicts ``t_{i+1}``. MTP module ``k`` (1-indexed) carries the
        depth-``(k-1)`` residual, mixes in ``Emb(t_{i+k})``, runs ``TRM_k``, and predicts
        ``t_{i+k+1}`` through the shared output head. The total objective is
        ``L_NTP + (mtp_lambda / D) * sum_k L_MTP^k``.

        When ``return_depth_losses=True``, returns ``(total_loss, depth_dict)`` where
        ``depth_dict`` maps ``"ntp"`` and ``"mtp_1"``, ..., ``"mtp_D"`` to per-depth
        scalar losses (stop-gradiented, safe for use as aux in value_and_grad).
        """
        if mask is None:
            mask = AttentionMask.causal()

        raw_hidden = self._trunk(token_ids, mask=mask)  # h^0 (pre-final-norm)
        with jax.named_scope("final_norm"):
            normed_hidden = self.final_norm(raw_hidden)
        labels = jnp.concatenate([token_ids[:, 1:], token_ids[:, :1] * 0], axis=1).astype(jnp.int32)
        loss_weight_f = loss_weight.astype(loss_dtype)

        if reduction == "none":
            result = fused_linear_softmax_cross_entropy_loss(
                normed_hidden,
                self.output_proj,
                labels,
                weight=loss_weight_f,
                reduction="none",
                logsumexp_weight=logsumexp_weight,
                dtype=loss_dtype,
            )
            if return_depth_losses:
                return result, {}
            return result

        if mtp_lambda == 0.0 or self.mtp_modules is None:
            loss = fused_linear_softmax_cross_entropy_loss(
                normed_hidden,
                self.output_proj,
                labels,
                weight=loss_weight_f,
                reduction=reduction,
                logsumexp_weight=logsumexp_weight,
                dtype=loss_dtype,
            )
            if return_depth_losses:
                return loss, {"ntp": jax.lax.stop_gradient(loss)}
            return loss

        # Sequential MTP: carry the raw residual through D modules, decoding each
        # depth through the shared output head. One fused CE over [NTP + D depths].
        token_embeds = self.token_embed.at[token_ids].get(out_sharding=Pbatch)  # shared Emb(t_i)
        depth = self.config.num_mtp_modules

        all_hidden = [normed_hidden]
        all_labels = [labels]
        all_weights = [loss_weight_f]

        carried = raw_hidden
        for k in range(1, depth + 1):
            # Depth k mixes in Emb(t_{i+k}) and predicts t_{i+k+1}.
            next_embed = jnp.concatenate([token_embeds[:, k:], token_embeds[:, :k] * 0], axis=1)
            with jax.named_scope(f"mtp_module_{k}"):
                carried = self.mtp_modules[k - 1](carried, next_embed, mask)
                depth_hidden = self.final_norm(carried)
            all_hidden.append(depth_hidden)

            labels_k = jnp.concatenate([token_ids[:, k + 1 :], token_ids[:, : k + 1] * 0], axis=1).astype(jnp.int32)
            valid_k = jnp.concatenate([loss_weight_f[:, k + 1 :] * 0 + 1.0, loss_weight_f[:, : k + 1] * 0], axis=1)
            all_labels.append(labels_k)
            all_weights.append(loss_weight_f * valid_k)

        cat_hidden = jnp.concatenate(all_hidden, axis=0)  # [(1+D)*B, S, D]
        cat_labels = jnp.concatenate(all_labels, axis=0)  # [(1+D)*B, S]
        cat_weights = jnp.concatenate(all_weights, axis=0)  # [(1+D)*B, S]

        cat_loss = fused_linear_softmax_cross_entropy_loss(
            cat_hidden,
            self.output_proj,
            cat_labels,
            weight=cat_weights,
            reduction="none",
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
        )  # [(1+D)*B, S]

        batch = raw_hidden.shape[0]

        def _depth_mean(index: int) -> jax.Array:
            numerator = jnp.sum(cat_loss[index * batch : (index + 1) * batch])
            denom = jnp.sum(all_weights[index])
            return numerator / jnp.where(denom != 0, denom, 1.0)

        ntp_loss = _depth_mean(0)
        depth_losses = [_depth_mean(k) for k in range(1, depth + 1)]
        # (1 / D) * sum_k L_MTP^k, faithful to the DeepSeek averaging over depths.
        mtp_loss = sum(depth_losses) / depth
        total_loss = ntp_loss + mtp_lambda * mtp_loss

        if return_depth_losses:
            depth_dict: dict[str, jax.Array] = {"ntp": jax.lax.stop_gradient(ntp_loss)}
            for k, dl in enumerate(depth_losses, 1):
                depth_dict[f"mtp_{k}"] = jax.lax.stop_gradient(dl)
            return total_loss, depth_dict

        return total_loss

    @named_call
    def mtp_losses(
        self,
        token_ids: Int[Array, "B S"],
        loss_weight: Float[Array, "B S"],
        *,
        mask: AttentionMask | jax.Array | None = None,
        loss_dtype: jnp.dtype = jnp.float32,
    ) -> dict[str, jax.Array]:
        """Compute per-depth losses for monitoring MTP module health.

        Returns a dict with keys "ntp", "mtp_1", ..., "mtp_D" mapping to scalar
        mean CE losses at each depth. Does not apply mtp_lambda weighting.
        """
        if mask is None:
            mask = AttentionMask.causal()

        raw_hidden = self._trunk(token_ids, mask=mask)
        normed_hidden = self.final_norm(raw_hidden)
        labels = jnp.concatenate([token_ids[:, 1:], token_ids[:, :1] * 0], axis=1).astype(jnp.int32)
        loss_weight_f = loss_weight.astype(loss_dtype)

        ntp_loss = fused_linear_softmax_cross_entropy_loss(
            normed_hidden,
            self.output_proj,
            labels,
            weight=loss_weight_f,
            reduction="mean",
            logsumexp_weight=None,
            dtype=loss_dtype,
        )
        result: dict[str, jax.Array] = {"ntp": ntp_loss}

        if self.mtp_modules is None:
            return result

        token_embeds = self.token_embed.at[token_ids].get(out_sharding=Pbatch)
        carried = raw_hidden
        for k in range(1, self.config.num_mtp_modules + 1):
            next_embed = jnp.concatenate([token_embeds[:, k:], token_embeds[:, :k] * 0], axis=1)
            with jax.named_scope(f"mtp_module_{k}"):
                carried = self.mtp_modules[k - 1](carried, next_embed, mask)
                depth_hidden = self.final_norm(carried)

            labels_k = jnp.concatenate([token_ids[:, k + 1 :], token_ids[:, : k + 1] * 0], axis=1).astype(jnp.int32)
            valid_k = jnp.concatenate([loss_weight_f[:, k + 1 :] * 0 + 1.0, loss_weight_f[:, : k + 1] * 0], axis=1)

            depth_loss = fused_linear_softmax_cross_entropy_loss(
                depth_hidden,
                self.output_proj,
                labels_k,
                weight=loss_weight_f * valid_k,
                reduction="mean",
                logsumexp_weight=None,
                dtype=loss_dtype,
            )
            result[f"mtp_{k}"] = depth_loss

        return result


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
    "MTPModule",
    "RMSNorm",
    "Transformer",
    "debug_mesh_and_token_pspec",
]
