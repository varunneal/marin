# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grug-Dion: validate the Dion optimizer on the base grug transformer.

Three runs:
  1. GrugMuon baseline — the proper comparison (same orthonormal update family).
  2. Dion full rank (rank_fraction=1.0) — should match Muon loss curve.
  3. Dion low rank (rank_fraction=0.25) — test the cheap approximation.
"""

import os
from dataclasses import dataclass, field

from fray.cluster import ResourceConfig
from levanter.data.text import LmDataConfig
from levanter.optim import DionConfig, OptimizerConfig
from levanter.optim.grugmuon import GrugMuonConfig
from levanter.tracker import TrackerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.executor import ExecutorStep, executor_main, this_output_path, versioned
from marin.processing.tokenize import add_validation_sets_to_mixture

from experiments.defaults import default_validation_sets
from experiments.grug.base.launch import (
    GrugBaseLaunchConfig,
    _resolve_run_id,
    train_grug,
)
from experiments.grug.base.model import GrugModelConfig
from experiments.grug.base.train import GrugEvalConfig, GrugTrainerConfig
from experiments.pretraining_datasets import nemotron_mix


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

_RESOURCES = ResourceConfig.with_tpu("v5p-8")

_SHARED_TRAINER = GrugTrainerConfig(
    z_loss_weight=1e-4,
    ema_beta=None,
    log_every=1,
)

_SHARED_EVAL = GrugEvalConfig(
    eval_batch_size=512,
    steps_per_eval=200,
    max_eval_batches=8,
    eval_current=True,
    eval_ema=False,
)


# --- Muon baseline (proper comparison target) ---

GRUG_MUON_OPTIMIZER = GrugMuonConfig(
    learning_rate=0.02,
    momentum=0.95,
    nesterov=True,
    backend_steps=5,
    adam_lr=6e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.1,
    warmup=0.1,
    lr_schedule="linear",
    min_lr_ratio=0.0,
)

RESOLVED_RUN_ID_MUON = _resolve_run_id("grug-dion-muon-baseline")

grug_muon_baseline_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_130M_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_MUON,
    resources=versioned(_RESOURCES),
    steps=versioned(2_000),
    batch_size=versioned(512),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "muon", "dion-comparison"],
        group="grug-dion",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(GRUG_MUON_OPTIMIZER),
    grug_trainer=versioned(_SHARED_TRAINER),
    eval=versioned(_SHARED_EVAL),
)


# --- Dion full rank (rank_fraction=1.0) ---

DION_FULL_RANK_OPTIMIZER = DionConfig(
    learning_rate=0.02,
    mu=0.95,
    rank_fraction=1.0,
    power_iters=1,
    adam_lr=6e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.1,
    warmup=0.1,
    lr_schedule="linear",
    min_lr_ratio=0.0,
)

RESOLVED_RUN_ID_FULL = _resolve_run_id("grug-dion-full-rank")

grug_dion_full_rank_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_130M_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_FULL,
    resources=versioned(_RESOURCES),
    steps=versioned(2_000),
    batch_size=versioned(512),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "dion", "full-rank"],
        group="grug-dion",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(DION_FULL_RANK_OPTIMIZER),
    grug_trainer=versioned(_SHARED_TRAINER),
    eval=versioned(_SHARED_EVAL),
)


# --- Low rank (rank_fraction=0.25) ---

DION_LOW_RANK_OPTIMIZER = DionConfig(
    learning_rate=0.02,
    mu=0.95,
    rank_fraction=0.25,
    power_iters=1,
    adam_lr=6e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.1,
    warmup=0.1,
    lr_schedule="linear",
    min_lr_ratio=0.0,
)

RESOLVED_RUN_ID_LOW = _resolve_run_id("grug-dion-low-rank")

grug_dion_low_rank_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_130M_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_LOW,
    resources=versioned(_RESOURCES),
    steps=versioned(2_000),
    batch_size=versioned(512),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "dion", "low-rank"],
        group="grug-dion",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(DION_LOW_RANK_OPTIMIZER),
    grug_trainer=versioned(_SHARED_TRAINER),
    eval=versioned(_SHARED_EVAL),
)


# --- TP test configs (data=2, model=4 on v5p-8) ---

GRUG_TP_MODEL = GrugModelConfig(
    vocab_size=128_256,
    hidden_dim=1024,
    intermediate_dim=2816,
    num_layers=6,
    num_heads=8,
    num_kv_heads=8,
    max_seq_len=2048,
    head_dim=None,
)

_TP_MESH = MeshConfig(axes={"data": 2, "model": 2, "replica": 1})
_MESH_4x1 = MeshConfig(axes={"data": 4, "model": 1, "replica": 1})
_MESH_2x2 = MeshConfig(axes={"data": 2, "model": 2, "replica": 1})
_MESH_1x4 = MeshConfig(axes={"data": 1, "model": 4, "replica": 1})

_TP_TRAINER = GrugTrainerConfig(
    z_loss_weight=1e-4,
    ema_beta=None,
    log_every=1,
)

_TP_EVAL = GrugEvalConfig(
    eval_batch_size=32,
    steps_per_eval=200,
    max_eval_batches=8,
    eval_current=True,
    eval_ema=False,
)

# Muon TP baseline
RESOLVED_RUN_ID_MUON_TP = _resolve_run_id("grug-dion-muon-tp")

grug_muon_tp_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_TP_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_MUON_TP,
    resources=versioned(_RESOURCES),
    steps=versioned(500),
    batch_size=versioned(32),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    mesh=versioned(_TP_MESH),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "muon", "tp-test"],
        group="grug-dion-tp",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(GRUG_MUON_OPTIMIZER),
    grug_trainer=versioned(_TP_TRAINER),
    eval=versioned(_TP_EVAL),
)

# Dion full-rank TP
RESOLVED_RUN_ID_DION_TP = _resolve_run_id("grug-dion-full-rank-tp")

grug_dion_tp_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_TP_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_DION_TP,
    resources=versioned(_RESOURCES),
    steps=versioned(500),
    batch_size=versioned(32),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    mesh=versioned(_TP_MESH),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "dion", "tp-test", "full-rank"],
        group="grug-dion-tp",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(DION_FULL_RANK_OPTIMIZER),
    grug_trainer=versioned(_TP_TRAINER),
    eval=versioned(_TP_EVAL),
)

# Dion low-rank TP
RESOLVED_RUN_ID_DION_LOW_TP = _resolve_run_id("grug-dion-low-rank-tp")

grug_dion_low_tp_launch = GrugBaseLaunchConfig(
    model=versioned(GRUG_TP_MODEL),
    data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
    output_path=this_output_path(),
    run_id=RESOLVED_RUN_ID_DION_LOW_TP,
    resources=versioned(_RESOURCES),
    steps=versioned(500),
    batch_size=versioned(32),
    seed=versioned(0),
    mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
    mesh=versioned(_TP_MESH),
    tracker=WandbConfig(
        project="marin",
        tags=["grug", "dion", "tp-test", "low-rank"],
        group="grug-dion-tp",
        name=None,
        replicate_path=this_output_path(),
    ),
    optimizer=versioned(DION_LOW_RANK_OPTIMIZER),
    grug_trainer=versioned(_TP_TRAINER),
    eval=versioned(_TP_EVAL),
)


def _mesh_diag_launch(mesh_cfg: MeshConfig, tag: str) -> GrugBaseLaunchConfig:
    """Diagnostic: identical Muon run with only mesh changed. 50 steps."""
    return GrugBaseLaunchConfig(
        model=versioned(GRUG_TP_MODEL),
        data=NEMOTRON_MIX_WITH_DEFAULT_VALIDATION,
        output_path=this_output_path(),
        run_id=_resolve_run_id(f"grug-mesh-diag-{tag}"),
        resources=versioned(_RESOURCES),
        steps=versioned(50),
        batch_size=versioned(32),
        seed=versioned(0),
        mp=versioned("params=float32,compute=bfloat16,output=bfloat16"),
        mesh=versioned(mesh_cfg),
        tracker=WandbConfig(
            project="marin",
            tags=["grug", "muon", "mesh-diag", tag],
            group="grug-mesh-diag",
            name=None,
            replicate_path=this_output_path(),
        ),
        optimizer=versioned(GRUG_MUON_OPTIMIZER),
        grug_trainer=versioned(_TP_TRAINER),
        eval=versioned(_TP_EVAL),
    )


if __name__ == "__main__":
    variant = os.environ.get("DION_VARIANT", "full-rank")

    if variant == "muon":
        train_grug(name="grug/dion-muon-baseline", launch=grug_muon_baseline_launch)
    elif variant == "low-rank":
        train_grug(name="grug/dion-low-rank", launch=grug_dion_low_rank_launch)
    elif variant == "muon-tp":
        train_grug(name="grug/dion-muon-tp", launch=grug_muon_tp_launch)
    elif variant == "dion-tp":
        train_grug(name="grug/dion-full-rank-tp", launch=grug_dion_tp_launch)
    elif variant == "dion-low-tp":
        train_grug(name="grug/dion-low-rank-tp", launch=grug_dion_low_tp_launch)
    elif variant == "mesh-4x1":
        train_grug(name="grug/mesh-diag-4x1", launch=_mesh_diag_launch(_MESH_4x1, "4x1"))
    elif variant == "mesh-2x2":
        train_grug(name="grug/mesh-diag-2x2", launch=_mesh_diag_launch(_MESH_2x2, "2x2"))
    elif variant == "mesh-1x4":
        train_grug(name="grug/mesh-diag-1x4", launch=_mesh_diag_launch(_MESH_1x4, "1x4"))
    else:
        train_grug(name="grug/dion-full-rank", launch=grug_dion_full_rank_launch)
