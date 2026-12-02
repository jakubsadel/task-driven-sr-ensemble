#!/usr/bin/env bash
# Train one RESTORE run on a cluster machine whose disk is lost with the job: a Ray worker
# (tools/ray/job.sh) or a fleet pod (fleet/restore-train.yaml). Run from the repository root.
#
#   tools/cluster/train.sh <model>:<variant> [overrides...]
#
# Environment: RESTORE_BUNDLE_DIR (extracted bundle of tools/cluster/build_bundle.sh),
# RESTORE_WORK (run directories) and WANDB_API_KEY. Every epoch goes to W&B.
# RESTORE_RUN_ID fixes the W&B run ID. If that run already has epoch uploads, training
# continues from the latest one. Resubmitting the same command or restarting a managed
# fleet job therefore resumes the run.
# RESTORE_INIT_FROM=<W&B run id>:<epoch> starts a run without uploads from that epoch of another
# run (weights, optimizer and RNG state), e.g. an LR cooldown (schedule=cooldown) branched from a
# constant-LR run. It needs RESTORE_RUN_ID, so that a restarted job continues its own uploads.
set -euo pipefail
spec=${1:?usage: $0 <model>:<variant> [overrides...]}
shift
model=${spec%%:*} variant=${spec#*:}
[ "$model" != "$spec" ] && [ -n "$variant" ] || { echo "expected <model>:<variant>, got $spec" >&2; exit 2; }
data=${RESTORE_BUNDLE_DIR:?set RESTORE_BUNDLE_DIR}
work=${RESTORE_WORK:?set RESTORE_WORK}
: "${WANDB_API_KEY:?set WANDB_API_KEY}"
export WANDB_MODE=online PYTHONUNBUFFERED=1 PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
    RESTORE_DATA_ROOT=$data/datasets RESTORE_OUTPUT_ROOT=$work TORCH_HOME=$data/torch \
    PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

output=$work/$model/$variant/seed-42
if [ "$variant" != 01_rlprr ]; then
    # Stage 2 starts from the bundled RLPRR weights, found through the pretraining path.
    mkdir -p "$work/$model/01_rlprr/seed-42"
    ln -sfn "$data/rlprr/${model}_last.pth" "$work/$model/01_rlprr/seed-42/${model}_last.pth"
fi
if [ -e "$output" ]; then
    # An earlier run on this machine; its epochs are in W&B.
    mv "$output" "$output.previous-$(date +%Y%m%dT%H%M%S)"
fi
resume=() tracking=()
if [ -n "${RESTORE_RUN_ID:-}" ]; then
    tracking=("paths.tracking.run_id=$RESTORE_RUN_ID")
    python -m task_driven_sr.training.wandb_epochs restore --allow-missing --architecture "$model" \
        --run "task-driven-misr/xtreme-lpr/$RESTORE_RUN_ID" --output "$output"
    if [ ! -f "$output/checkpoint_last.pth" ] && [ -n "${RESTORE_INIT_FROM:-}" ]; then
        python -m task_driven_sr.training.wandb_epochs restore --architecture "$model" \
            --run "task-driven-misr/xtreme-lpr/${RESTORE_INIT_FROM%%:*}" --epoch "${RESTORE_INIT_FROM#*:}" \
            --output "$output"
    fi
    if [ -f "$output/checkpoint_last.pth" ]; then
        resume=(--resume "$output/checkpoint_last.pth")
    fi
elif [ -n "${RESTORE_INIT_FROM:-}" ]; then
    echo "RESTORE_INIT_FROM needs RESTORE_RUN_ID" >&2; exit 2
fi
echo "RESTORE_RUN_START $model $variant ${RESTORE_RUN_ID:-new} $(date -Iseconds)"
python -u -m task_driven_sr.training.train --config configs/restore/train.yaml \
    ${resume[@]+"${resume[@]}"} "model=$model" "variant=$variant" paths.tracking.enabled=true \
    paths.archive_root=null "paths.checkpoints=$data/checkpoints" \
    checkpoint_hook.params.upload_epochs=true ${tracking[@]+"${tracking[@]}"} "$@"
echo "RESTORE_RUN_DONE $model $variant $(date -Iseconds)"
