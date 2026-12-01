#!/usr/bin/env bash
# Pack everything a cluster job reads besides the code: the Stage 1/2 datasets, the registration
# of the real LRLPR HR3 targets, the frozen checkpoints, the AlexNet weights of LPIPS and the
# final RLPRR weights of each architecture.
# Copy the tar and its .sha256 to the NAS directories read by tools/ray/job.sh (RESTORE_NAS)
# and fleet/restore-train.yaml (restorenas-superresolution/xlpsr).
#
#   bash tools/cluster/build_bundle.sh [name] [output directory]
set -euo pipefail
name=${1:-restore-bundle-$(date +%Y%m%d)}
out=${2:-/mnt/d/RESTORE/cluster}
data=${RESTORE_DATA_ROOT:-$HOME/datasets}
repo=$(cd "$(dirname "$0")/../.." && pwd)
torch_cache=${TORCH_HOME:-$HOME/.cache/torch}

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
link() {  # link <source> <path inside the bundle>
    [ -e "$1" ] || { echo "missing: $1" >&2; exit 1; }
    mkdir -p "$stage/$(dirname "$2")"
    ln -s "$(realpath "$1")" "$stage/$2"
}
link "$data/RLPR-v2" datasets/RLPR-v2
link "$data/LRLPR-26" datasets/LRLPR-26
link "$data/RESTORE_LRLPR26/splits/v1" datasets/RESTORE_LRLPR26/splits/v1
link "$data/RESTORE_LRLPR26/registration/v1" datasets/RESTORE_LRLPR26/registration/v1
link "$data/RESTORE_LRLPR26/synth/v5" datasets/RESTORE_LRLPR26/synth/v5
link "$data/RESTORE_LRLPR26/synth/ukr-v5" datasets/RESTORE_LRLPR26/synth/ukr-v5
link "$data/elp_europe_stage4_xlpsr_like_gated_rams9" datasets/elp_europe_stage4_xlpsr_like_gated_rams9
link "$repo/checkpoints/pwc" checkpoints/pwc
link "$repo/checkpoints/parseq" checkpoints/parseq
link "$repo/checkpoints/fastplate/cct-s-v2-global-model" checkpoints/fastplate/cct-s-v2-global-model
link "$torch_cache/hub/checkpoints/alexnet-owt-7be5be79.pth" torch/hub/checkpoints/alexnet-owt-7be5be79.pth
for model in rams sbfburst fastmagnat; do
    run=$repo/outputs/restore/$model/01_rlprr/seed-42
    link "$run/${model}_last.pth" "rlprr/${model}_last.pth"
    link "$run/wandb-run.json" "rlprr/${model}-wandb-run.json"
done
(cd "$stage" && find -L . -type f ! -name sha256.txt -print0 | sort -z | xargs -0 sha256sum) > "$stage/sha256.txt"

mkdir -p "$out"
tar -chf "$out/$name.tar.partial" -C "$stage" .
mv "$out/$name.tar.partial" "$out/$name.tar"
(cd "$out" && sha256sum "$name.tar" > "$name.tar.sha256")
du -h "$out/$name.tar"
cat "$out/$name.tar.sha256"
