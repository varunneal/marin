# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MTP BoW variant: bag-of-words multi-token prediction loss.

Copied from experiments/grug/base/. Changes only the loss: predicts offsets
1..k from the same hidden state, weighted by 1/i^power. Offsets decay over
training via MtpSchedule. Three variants selected via MTP_VARIANT env var.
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
from experiments.grug.mtp_bow.model import GrugModelConfig
from experiments.grug.mtp_bow.train import (
    GrugEvalConfig,
    GrugRunConfig,
    GrugTrainerConfig,
    MtpSchedule,
    MtpSchedulePhase,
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


GRUG_130M_MODEL = GrugModelConfig(
    vocab_size=128_256,
    hidden_dim=512,
    intermediate_dim=1792,
    num_layers=6,
    num_heads=8,
    num_kv_heads=8,
    max_seq_len=4096,
    head_dim=None,
)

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
_GRUG_MTP_BOW_RESOURCES = ResourceConfig.with_tpu("v5p-8")

# --- MTP schedule variants ---
# Schedule: 30% offsets (1,2,3) | 30% offsets (1,2) | 40% offsets (1,) NTP recovery


def _mtp_decay_schedule(steps: int) -> MtpSchedule:
    p1 = int(steps * 0.3)
    p2 = int(steps * 0.6)
    return MtpSchedule(
        phases=(
            MtpSchedulePhase(until_step=p1, offsets=(1, 2, 3), weight_power=1.0),
            MtpSchedulePhase(until_step=p2, offsets=(1, 2), weight_power=1.0),
            MtpSchedulePhase(until_step=-1, offsets=(1,), weight_power=1.0),
        )
    )


_BASELINE_ID = "grug-mtp-bow-baseline"
_DECAY_ID = "grug-mtp-bow-decay"
_FLAT_ID = "grug-mtp-bow-flat"


def _build_launch_for_variant(variant: str, steps: int = 5_000) -> GrugBaseLaunchConfig:
    if variant == "baseline":
        run_id_base = _BASELINE_ID
        mtp_schedule = MtpSchedule(phases=(MtpSchedulePhase(until_step=-1, offsets=(1,), weight_power=1.0),))
    elif variant == "decay":
        run_id_base = _DECAY_ID
        mtp_schedule = _mtp_decay_schedule(steps)
    elif variant == "flat":
        run_id_base = _FLAT_ID
        mtp_schedule = MtpSchedule(phases=(MtpSchedulePhase(until_step=-1, offsets=(1, 2, 3), weight_power=1.0),))
    else:
        raise ValueError(f"Unknown MTP_VARIANT={variant!r}. Choose from: baseline, decay, flat")
    return GrugBaseLaunchConfig(
        model=versioned(GRUG_130M_MODEL),
        data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
        output_path=this_output_path(),
        run_id=_resolve_run_id(run_id_base),
        resources=versioned(_GRUG_MTP_BOW_RESOURCES),
        steps=versioned(steps),
        batch_size=versioned(512),
        seed=versioned(1),
        mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
        tracker=WandbConfig(
            project="marin",
            tags=["grug", "mtp-bow", variant],
            group="grug-mtp-bow",
            name=None,
            replicate_path=this_output_path(),
        ),
        optimizer=versioned(
            AdamConfig(
                learning_rate=3e-3,
                weight_decay=0.1,
                lr_schedule="cosine",
                decay=0.2,
                min_lr_ratio=0.1,
                warmup=1000,
            )
        ),
        grug_trainer=versioned(
            GrugTrainerConfig(
                z_loss_weight=1e-4,
                ema_beta=None,
                log_every=1,
                mtp=mtp_schedule,
            )
        ),
        eval=versioned(
            GrugEvalConfig(
                eval_batch_size=512,
                steps_per_eval=1000,
                max_eval_batches=8,
                eval_current=True,
                eval_ema=False,
            )
        ),
    )


if __name__ == "__main__":
    variant = os.environ.get("MTP_VARIANT", "decay")
    steps = int(os.environ.get("MTP_STEPS", "5000"))
    launch = _build_launch_for_variant(variant, steps=steps)
    train_grug(name=f"grug/mtp-bow-{variant}", launch=launch)
