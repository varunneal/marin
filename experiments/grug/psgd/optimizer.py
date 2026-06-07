# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""
PSGD-Kron optimizer with Hyperball projection for grug models (raw JAX arrays).

Routes 2D hidden weight matrices to PSGD, everything else to AdamW.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from optax import tree_utils as otu

from levanter.optim.config import OptimizerConfig
from levanter.utils.jax_utils import leaf_key_paths


class PsgdState(NamedTuple):
    Q0: optax.Updates  # left Kron factor (upper triangular), per-param
    Q1: optax.Updates  # right Kron factor (upper triangular), per-param
    exp_avg: optax.Updates  # momentum buffer
    count: jax.Array  # step counter (scalar)
    key: jax.Array  # PRNG key


def _spectral_norm(A: jax.Array) -> jax.Array:
    """Approximate spectral norm via 1.5 power iterations on symmetric PSD matrix."""
    scale = jnp.max(jnp.abs(A))
    safe_scale = jnp.maximum(scale, 1e-30)
    A_s = A / safe_scale
    col_norms = jnp.sum(A_s * A_s, axis=0)
    x = A_s[:, jnp.argmax(col_norms)]
    x = A_s @ x
    x = x / jnp.maximum(jnp.linalg.norm(x), 1e-30)
    return safe_scale * jnp.linalg.norm(A_s @ x)


def _psgd_update_precond(Q0, Q1, U, v, precond_lr):
    """Update Kronecker preconditioner factors Q0, Q1 in-place style (returns new Q0, Q1)."""
    # balance max absolute values
    rescale = jnp.sqrt(jnp.maximum(Q1_amax := jnp.max(jnp.abs(Q1)), 1e-30) /
                       jnp.maximum(jnp.max(jnp.abs(Q0)), 1e-30))
    Q0 = Q0 * rescale
    Q1 = Q1 / rescale

    # A = Q0 @ U @ Q1^T
    A = Q0 @ U @ Q1.T
    # B = Q0^{-T} @ v @ Q1^{-1}  (via triangular solves)
    B = jax.scipy.linalg.solve_triangular(Q0.T, v, lower=True)
    B = jax.scipy.linalg.solve_triangular(Q1.T, B.T, lower=True).T

    AAt = A @ A.T
    BBt = B @ B.T
    ell0 = _spectral_norm(AAt + BBt)
    Q0 = Q0 - (precond_lr / jnp.maximum(ell0, 1e-30)) * jnp.triu(AAt - BBt) @ Q0

    AtA = A.T @ A
    BtB = B.T @ B
    ell1 = _spectral_norm(AtA + BtB)
    Q1 = Q1 - (precond_lr / jnp.maximum(ell1, 1e-30)) * jnp.triu(AtA - BtB) @ Q1

    return Q0, Q1


def scale_by_psgd_kron(beta: float = 0.95, precond_lr: float = 1.0, learning_rate=0.025):
    """PSGD-Kron gradient transformation with Hyperball projection.

    Maintains Kronecker-factored preconditioner (Q0, Q1) per 2D parameter.
    Applies hyperball: update on the sphere, preserve param norm.

    Returns a GradientTransformation that outputs *deltas* (new_p - p).
    """

    def init_fn(params):
        def _init_Q0(p):
            if p.ndim == 2:
                return jnp.eye(p.shape[0], dtype=jnp.float32)
            return jnp.zeros((), dtype=jnp.float32)

        def _init_Q1(p):
            if p.ndim == 2:
                return jnp.eye(p.shape[1], dtype=jnp.float32)
            return jnp.zeros((), dtype=jnp.float32)

        Q0 = jax.tree.map(_init_Q0, params)
        Q1 = jax.tree.map(_init_Q1, params)
        exp_avg = otu.tree_zeros_like(params)
        return PsgdState(
            Q0=Q0,
            Q1=Q1,
            exp_avg=exp_avg,
            count=jnp.zeros([], dtype=jnp.int32),
            key=jax.random.PRNGKey(0),
        )

    def update_fn(updates, state, params=None):
        Q0, Q1, exp_avg, count, key = state
        count = count + 1

        # momentum with bias correction
        exp_avg = jax.tree.map(
            lambda m, g: beta * m + (1 - beta) * g if g is not None else m,
            exp_avg, updates, is_leaf=lambda x: x is None,
        )
        bc = 1.0 - beta ** count

        def _update_one(p, m, q0, q1, subkey):
            if p is None or p.ndim != 2:
                return m / bc, q0, q1

            m_hat = m / bc

            # split key for nu and v
            k1, k2 = jax.random.split(subkey)
            nu = jax.random.normal(k1, m_hat.shape, dtype=jnp.float32)
            v = jax.random.normal(k2, m_hat.shape, dtype=jnp.float32)

            # damping
            damping = jnp.finfo(jnp.float32).eps * jnp.abs(m_hat)

            # update preconditioner
            q0_new, q1_new = _psgd_update_precond(q0, q1, m_hat + damping * nu, v, precond_lr)

            # apply preconditioner: u = (Q0^T Q0) @ m_hat @ (Q1^T Q1)
            u = (q0_new.T @ q0_new) @ m_hat @ (q1_new.T @ q1_new)

            # hyperball: step on sphere, preserve param norm
            p_norm = jnp.linalg.norm(p)
            u_norm = jnp.maximum(jnp.linalg.norm(u), 1e-10)
            new_p = p - learning_rate * u * (p_norm / u_norm)
            new_p_norm = jnp.maximum(jnp.linalg.norm(new_p), 1e-10)
            new_p = new_p / new_p_norm * p_norm

            # return delta (optax applies as p += delta)
            delta = new_p - p
            return delta, q0_new, q1_new

        # generate per-leaf keys
        leaves, treedef = jax.tree.flatten(params)
        key, *subkeys = jax.random.split(key, len(leaves) + 1)
        subkeys_tree = treedef.unflatten(subkeys)

        results = jax.tree.map(_update_one, params, exp_avg, Q0, Q1, subkeys_tree)
        new_updates = jax.tree.map(lambda x: x[0], results)
        new_Q0 = jax.tree.map(lambda x: x[1], results)
        new_Q1 = jax.tree.map(lambda x: x[2], results)

        new_state = PsgdState(Q0=new_Q0, Q1=new_Q1, exp_avg=exp_avg, count=count, key=key)
        return new_updates, new_state

    return optax.GradientTransformation(init_fn, update_fn)


@OptimizerConfig.register_subclass("grug_psgd_kron")
@dataclass(frozen=True)
class GrugPsgdKronConfig(OptimizerConfig):
    """PSGD-Kron + Hyperball for 2D weight matrices, AdamW for embed/head/scalars."""

    beta: float = 0.95
    precond_lr: float = 1.0

    # Adam params for embed/head/scalars
    adam_lr: float = 6e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float | None = 1.0

    def build(self, num_train_steps):
        psgd_lr_schedule = self.lr_scheduler(num_train_steps)
        adam_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=self.adam_lr)

        def optimizer(psgd_lr, adam_lr):
            def psgd_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(
                    scale_by_psgd_kron(
                        beta=self.beta,
                        precond_lr=self.precond_lr,
                        learning_rate=psgd_lr,
                    )
                )
                return optax.chain(*components)

            def adam_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(optax.scale_by_adam(self.adam_beta1, self.adam_beta2, self.adam_epsilon))
                if self.weight_decay > 0:
                    components.append(optax.add_decayed_weights(self.weight_decay, self.build_weight_decay_mask()))
                components.append(optax.scale(-adam_lr))
                return optax.chain(*components)

            transformations = {
                "psgd": psgd_transform(),
                "adam": adam_transform(),
            }
            return optax.multi_transform(transformations, self.create_mask)

        return optax.inject_hyperparams(optimizer)(psgd_lr=psgd_lr_schedule, adam_lr=adam_lr_schedule)

    def create_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
            path_lower = path_str.lower()
            if "embed" in path_lower or "lm_head" in path_lower or "output" in path_lower:
                return "adam"
            elif hasattr(param, "ndim") and param.ndim == 2:
                return "psgd"
            else:
                return "adam"

        return jax.tree.map(mask_fn, params, paths)
