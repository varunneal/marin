# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-style MTP variant: D sequential MTP modules with a full causal chain.

Copied from experiments/grug/base/. Adds D sequential DeepSeek MTP modules (each a
projection + transformer block sharing the embedding and output head with the main
model). Predicts offsets 2..D+1 sequentially. Total loss:
L_ntp + (lambda / D) * sum_k L_mtp^k.

The number of modules D is configured via ``GrugModelConfig.num_mtp_modules``.
"""

import dataclasses
import os
from dataclasses import dataclass, field
from datetime import timedelta

import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text import LmDataConfig
from levanter.optim import AdamConfig, OptimizerConfig
from levanter.tracker import TrackerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from marin.execution.executor import compute_output_path, materialize, resolve_local_placeholders, unwrap_versioned_value
from marin.execution.types import this_output_path, versioned
from marin.processing.tokenize import add_validation_sets_to_mixture
from marin.training.training import temporary_checkpoint_base_path

from experiments.defaults import _submit_train_job, default_validation_sets
from experiments.grug.mtp_deepseek.model import GrugModelConfig
from experiments.grug.mtp_deepseek.train import (
    GrugEvalConfig,
    GrugRunConfig,
    GrugTrainerConfig,
    _run_grug_local,
)
from experiments.pretraining_datasets import nemotron_mix


@dataclass(frozen=True)
class GrugBaseLaunchConfig:
    """Last-mile run config for the base grug template.

    Keep this as the main entry point for day-to-day edits (model/data/optimizer/trainer/eval knobs).
    """

    model: GrugModelConfig
    data: LmDataConfig
    output_path: str
    run_id: str
    resources: ResourceConfig
    steps: int
    batch_size: int
    seed: int
    mp: str  # jmp policy string, e.g. "params=float32,compute=bfloat16,output=bfloat16".
    tracker: TrackerConfig
    optimizer: OptimizerConfig
    grug_trainer: GrugTrainerConfig = field(default_factory=GrugTrainerConfig)
    eval: GrugEvalConfig | None = field(default_factory=GrugEvalConfig)


def _model_config(*, hidden_dim: int, intermediate_dim: int, num_layers: int, heads: int, num_mtp_modules: int):
    return GrugModelConfig(
        vocab_size=128_256,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_layers=num_layers,
        num_heads=heads,
        num_kv_heads=heads,
        max_seq_len=4096,
        head_dim=None,
        num_mtp_modules=num_mtp_modules,
    )


# 130M trunk; baseline has no MTP modules so inference cost matches the MTP variants.
GRUG_130M_BASELINE = _model_config(hidden_dim=512, intermediate_dim=1792, num_layers=6, heads=8, num_mtp_modules=0)
GRUG_130M_MTP_D1 = _model_config(hidden_dim=512, intermediate_dim=1792, num_layers=6, heads=8, num_mtp_modules=1)
GRUG_130M_MTP_D2 = _model_config(hidden_dim=512, intermediate_dim=1792, num_layers=6, heads=8, num_mtp_modules=2)

# 500M trunk.
GRUG_500M_BASELINE = _model_config(hidden_dim=1024, intermediate_dim=4096, num_layers=12, heads=16, num_mtp_modules=0)
GRUG_500M_MTP_D1 = _model_config(hidden_dim=1024, intermediate_dim=4096, num_layers=12, heads=16, num_mtp_modules=1)

NEMOTRON_MIX_WITH_DEFAULT_VALIDATION = add_validation_sets_to_mixture(
    nemotron_mix,
    default_validation_sets(tokenizer=nemotron_mix.tokenizer),
)


def _resolve_run_id(default_run_id: str) -> str:
    """Resolve run id and append `FERRY_DATE` when launching from ferry workflows."""
    run_id = os.environ.get("GRUG_RUN_ID", default_run_id)
    ferry_date = os.environ.get("FERRY_DATE")
    if ferry_date:
        run_id = f"{run_id}-{ferry_date}"
    return run_id


def _resolve_tracker(tracker: TrackerConfig, run_id: str) -> TrackerConfig:
    if isinstance(tracker, WandbConfig):
        return dataclasses.replace(tracker, name=run_id)
    return tracker


def _build_grug_run_config(
    launch: GrugBaseLaunchConfig,
    *,
    output_path: str,
) -> GrugRunConfig:
    """Map launch-knobs into the trainer's full ``GrugRunConfig``."""
    trainer = TrainerConfig(
        id=launch.run_id,
        seed=launch.seed,
        train_batch_size=launch.batch_size,
        num_train_steps=launch.steps,
        profiler=ProfilerConfig(enabled=False, start_step=5, num_steps=100, perfetto_link=False),
        mp=jmp.get_policy(launch.mp),
        tracker=_resolve_tracker(launch.tracker, launch.run_id),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        checkpointer=CheckpointerConfig(
            base_path=os.path.join(output_path, "checkpoints"),
            temporary_base_path=temporary_checkpoint_base_path(output_path),
            append_run_id_to_base_path=False,
            save_interval=timedelta(minutes=10),
            keep=None,
        ),
    )

    grug_trainer = dataclasses.replace(launch.grug_trainer, trainer=trainer)

    return GrugRunConfig(
        model=launch.model,
        data=launch.data,
        resources=launch.resources,
        output_path=output_path,
        optimizer=launch.optimizer,
        trainer=grug_trainer,
        eval=launch.eval,
    )


def resolve_grug_run_config(
    name: str,
    raw_launch: GrugBaseLaunchConfig,
    override_output_path: str | None = None,
) -> GrugRunConfig:
    """Resolve a placeholder-bearing ``GrugBaseLaunchConfig`` into a runnable
    ``GrugRunConfig`` under the *current* region.

    Designed to be invoked on the Iris worker so ``marin_prefix()`` reflects
    the worker's region after a cross-region preemption — putting checkpoint
    paths in the worker's region, not the submitter's.
    """
    output_path = compute_output_path(name, raw_launch, override_output_path=override_output_path)

    # Substitute OutputName placeholders in the launch config and unwrap
    # VersionedValue wrappers. Upstream InputName / ExecutorStep references
    # (data placeholders) are preserved for the `materialize` call below.
    launch = resolve_local_placeholders(raw_launch, output_path)

    run_config = _build_grug_run_config(launch, output_path=output_path)
    return materialize(run_config)


def _run_grug_on_worker(
    name: str,
    raw_launch: GrugBaseLaunchConfig,
    override_output_path: str | None,
) -> None:
    """Grug training entrypoint: resolve under worker region, then run locally.

    Top-level so Fray can pickle it as a JobRequest entrypoint.
    """
    run_config = resolve_grug_run_config(name, raw_launch, override_output_path)
    _run_grug_local(run_config)


def train_grug(
    name: str,
    launch: GrugBaseLaunchConfig,
    *,
    override_output_path: str | None = None,
    env_vars: dict[str, str] | None = None,
) -> None:
    """Build and immediately submit a grug training job to Iris.

    Path baking (output path computation, checkpointer paths) is deferred to
    the worker so a job preempted across regions resolves under the new region.
    Blocks until the Iris job completes.

    Args:
        name: Human-readable identifier; forms the basis of the output path.
        launch: Fully-specified launch config for the grug-base template.
        override_output_path: Optional explicit output path, bypassing the hash-based one.
        env_vars: Env vars to inject into the Iris worker at startup.
    """
    resources = unwrap_versioned_value(launch.resources)
    _submit_train_job(
        name=name,
        entrypoint_callable=_run_grug_on_worker,
        args=[name, launch, override_output_path],
        resources=resources,
        env_vars=dict(env_vars or {}),
    )


# Shared between the launch config (where the trainer reads it to build the
# Levanter mesh) and the _submit_train_job call (where the worker is
# scheduled). Same object on both sides avoids drift.
_GRUG_MTP_DEEPSEEK_RESOURCES = ResourceConfig.with_tpu("v5p-8")

# --- Variants: (model_config, mtp_lambda, run_id_suffix) ---

_VARIANTS: dict[str, tuple[GrugModelConfig, float, str]] = {
    "baseline": (GRUG_130M_BASELINE, 0.0, "grug-mtp-deepseek-baseline"),
    "d1": (GRUG_130M_MTP_D1, 0.3, "grug-mtp-deepseek-d1"),
    "d2": (GRUG_130M_MTP_D2, 0.3, "grug-mtp-deepseek-d2"),
    "500m_baseline": (GRUG_500M_BASELINE, 0.0, "grug-mtp-deepseek-500m-baseline"),
    "500m_d1": (GRUG_500M_MTP_D1, 0.3, "grug-mtp-deepseek-500m-d1"),
}


def _build_launch_for_variant(variant: str) -> GrugBaseLaunchConfig:
    model_cfg, mtp_lambda, run_id_base = _VARIANTS[variant]
    is_500m = variant.startswith("500m")
    steps = 1_000 if is_500m else 2_000
    batch_size = 256 if is_500m else 512
    lr = 1.5e-3 if is_500m else 3e-3
    warmup = 200 if is_500m else 1000
    return GrugBaseLaunchConfig(
        model=versioned(model_cfg),
        data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
        output_path=this_output_path(),
        run_id=_resolve_run_id(run_id_base),
        resources=versioned(_GRUG_MTP_DEEPSEEK_RESOURCES),
        steps=versioned(steps),
        batch_size=versioned(batch_size),
        seed=versioned(2),
        mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
        tracker=WandbConfig(
            project="marin",
            tags=["grug", "mtp-deepseek", variant],
            group="grug-mtp-deepseek",
            name=None,
            replicate_path=this_output_path(),
        ),
        optimizer=versioned(
            AdamConfig(
                learning_rate=lr,
                weight_decay=0.1,
                lr_schedule="cosine",
                decay=0.2,
                min_lr_ratio=0.1,
                warmup=warmup,
            )
        ),
        grug_trainer=versioned(
            GrugTrainerConfig(
                z_loss_weight=1e-4,
                ema_beta=None,
                log_every=1,
                mtp_lambda=mtp_lambda,
            )
        ),
        eval=versioned(
            GrugEvalConfig(
                eval_batch_size=256 if is_500m else 512,
                steps_per_eval=500 if is_500m else 1000,
                max_eval_batches=8,
                eval_current=True,
                eval_ema=False,
            )
        ),
    )


if __name__ == "__main__":
    variant = os.environ.get("MTP_VARIANT", "d1")
    if variant not in _VARIANTS:
        raise ValueError(f"Unknown MTP_VARIANT={variant!r}. Choose from: {list(_VARIANTS.keys())}")
    launch = _build_launch_for_variant(variant)
    train_grug(name=f"grug/mtp-deepseek-{variant}", launch=launch)
