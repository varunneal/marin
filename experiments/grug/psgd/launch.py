# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Template: grug-psgd trial run.

Dense transformer with PSGD optimizer. Model: 768 hidden dim, 12 layers.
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
from levanter.optim import OptimizerConfig

from experiments.grug.psgd.optimizer import GrugPsgdKronConfig
from levanter.tracker import TrackerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from marin.execution.executor import compute_output_path, materialize, resolve_local_placeholders, unwrap_versioned_value
from marin.execution.types import this_output_path, versioned
from marin.processing.tokenize import add_validation_sets_to_mixture
from marin.training.training import temporary_checkpoint_base_path

from experiments.defaults import _submit_train_job, default_validation_sets
from experiments.grug.psgd.model import GrugModelConfig
from experiments.grug.psgd.train import (
    GrugEvalConfig,
    GrugRunConfig,
    GrugTrainerConfig,
    _run_grug_local,
)
from experiments.pretraining_datasets import nemotron_mix


@dataclass(frozen=True)
class GrugPsgdLaunchConfig:
    """Last-mile run config for the psgd grug variant."""

    model: GrugModelConfig
    data: LmDataConfig
    output_path: str
    run_id: str
    resources: ResourceConfig
    steps: int
    batch_size: int
    seed: int
    mp: str
    tracker: TrackerConfig
    optimizer: OptimizerConfig
    grug_trainer: GrugTrainerConfig = field(default_factory=GrugTrainerConfig)
    eval: GrugEvalConfig | None = field(default_factory=GrugEvalConfig)


GRUG_PSGD_MODEL = GrugModelConfig(
    vocab_size=128_256,
    hidden_dim=768,
    intermediate_dim=3072,
    num_layers=12,
    num_heads=12,
    num_kv_heads=12,
    max_seq_len=4096,
    head_dim=None,
)

NEMOTRON_MIX_WITH_DEFAULT_VALIDATION = add_validation_sets_to_mixture(
    nemotron_mix,
    default_validation_sets(tokenizer=nemotron_mix.tokenizer),
)


def _resolve_run_id(default_run_id: str) -> str:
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
    launch: GrugPsgdLaunchConfig,
    *,
    output_path: str,
) -> GrugRunConfig:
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
        optimizer=launch.optimizer,
        trainer=grug_trainer,
        eval=launch.eval,
    )


def resolve_grug_run_config(
    name: str,
    raw_launch: GrugPsgdLaunchConfig,
    override_output_path: str | None = None,
) -> GrugRunConfig:
    output_path = compute_output_path(name, raw_launch, override_output_path=override_output_path)
    launch = resolve_local_placeholders(raw_launch, output_path)
    run_config = _build_grug_run_config(launch, output_path=output_path)
    return materialize(run_config)


def _run_grug_on_worker(
    name: str,
    raw_launch: GrugPsgdLaunchConfig,
    override_output_path: str | None,
) -> None:
    run_config = resolve_grug_run_config(name, raw_launch, override_output_path)
    _run_grug_local(run_config)


def train_grug_psgd(
    name: str,
    launch: GrugPsgdLaunchConfig,
    *,
    override_output_path: str | None = None,
    env_vars: dict[str, str] | None = None,
) -> None:
    resources = unwrap_versioned_value(launch.resources)
    _submit_train_job(
        name=name,
        entrypoint_callable=_run_grug_on_worker,
        args=[name, launch, override_output_path],
        resources=resources,
        env_vars=dict(env_vars or {}),
    )


_GRUG_PSGD_RESOURCES = ResourceConfig.with_tpu("v5p-8", regions=["us-central1"])


grug_psgd_launch = GrugPsgdLaunchConfig(
    model=versioned(GRUG_PSGD_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=_resolve_run_id("grug-psgd-trial"),
    resources=versioned(_GRUG_PSGD_RESOURCES),
    steps=versioned(200),
    batch_size=versioned(512),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "psgd"],
        group="grug-psgd-trial",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(
        GrugPsgdKronConfig(
            learning_rate=0.025,
            weight_decay=0.0,
            lr_schedule="cosine",
            min_lr_ratio=0.0,
            warmup=0.01,
            beta=0.95,
            precond_lr=1.0,
            adam_lr=0.01,
            adam_beta1=0.9,
            adam_beta2=0.95,
        )
    ),
    grug_trainer=versioned(
        GrugTrainerConfig(
            z_loss_weight=1e-4,
            ema_beta=None,
            log_every=1,
        )
    ),
    eval=versioned(
        GrugEvalConfig(
            eval_batch_size=512,
            steps_per_eval=50,
            max_eval_batches=8,
            eval_current=True,
            eval_ema=False,
        )
    ),
)


if __name__ == "__main__":
    _unwrap = unwrap_versioned_value

    _launch = GrugPsgdLaunchConfig(
        model=_unwrap(grug_psgd_launch.model),
        data=grug_psgd_launch.data,
        output_path="gs://marin-us-central1/experiments/grug/psgd-trial",
        run_id=_resolve_run_id("grug-psgd-trial"),
        resources=_unwrap(grug_psgd_launch.resources),
        steps=_unwrap(grug_psgd_launch.steps),
        batch_size=_unwrap(grug_psgd_launch.batch_size),
        seed=_unwrap(grug_psgd_launch.seed),
        mp=_unwrap(grug_psgd_launch.mp),
        tracker=grug_psgd_launch.tracker,
        optimizer=_unwrap(grug_psgd_launch.optimizer),
        grug_trainer=_unwrap(grug_psgd_launch.grug_trainer),
        eval=_unwrap(grug_psgd_launch.eval),
    )
    run_config = _build_grug_run_config(_launch, output_path=_launch.output_path)
    _run_grug_local(run_config)
