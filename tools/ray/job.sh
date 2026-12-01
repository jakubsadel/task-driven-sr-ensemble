#!/usr/bin/env bash
# RESTORE training on the KP Labs Ray cluster, submitted with rayrun from the repository root.
# The untracked runtime_env.yaml (it holds the rayrun token) copies the repository and installs
# the packages of tools/cluster/requirements.txt plus rayrun. See docs/restore-cluster.md.
#
#   rayrun --node-group kp-desktops13 -- bash tools/ray/job.sh probe
#   rayrun --node-group kp-desktops13 --num-gpus 1 -- \
#       bash tools/ray/job.sh train <sealed W&B key> <model>:<variant> [<model>:<variant> ...] [-- overrides]
#
# Jobs can land on different pods, each with its own key. Pass one sealed copy per pod,
# separated by commas; each pod uses the copy it can open.
# probe creates the worker's RSA key and prints its public half. Everything on a job's
# command line is visible on the dashboard, so the W&B key travels sealed with that key
# (tools/ray/seal_wandb_key.py). The NAS share is read-only. The bundle comes from it once
# per worker pod, and /tmp keeps it and the private key between jobs on the same pod.
#
# The pod's disk dies with the job, so tools/cluster/train.sh uploads every epoch to W&B. To
# continue a lost run, prefix the command with env RESTORE_RUN_ID=<W&B run id> and pass its
# single <model>:<variant>.
set -euo pipefail
BUNDLE=${RESTORE_BUNDLE:-restore-bundle-20261201-reg}
NAS=${RESTORE_NAS:-/media/ml_projects/Deforestration/xlpsr}
WS=/tmp/jsadel-restore
KEY=$WS/wandb-key.pem
mkdir -p "$WS"

fetch() {  # copy the bundle from the NAS, verify it, extract it once
    local target=$WS/$BUNDLE
    [ -f "$target/.complete" ] && return
    rsync -a "$NAS/$BUNDLE.tar" "$NAS/$BUNDLE.tar.sha256" "$WS/"
    (cd "$WS" && sha256sum -c "$BUNDLE.tar.sha256")
    rm -rf "$target" && mkdir -p "$target" && tar -xf "$WS/$BUNDLE.tar" -C "$target"
    (cd "$target" && sha256sum --quiet -c sha256.txt) && touch "$target/.complete"
    rm -f "$WS/$BUNDLE.tar"
}

decrypt() {  # decrypt <ciphertext>[,<ciphertext>...]: the copy sealed with this pod's public key
    KEY=$KEY python - "$1" <<'PY'
import base64, os, sys
from pathlib import Path
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
key = Path(os.environ["KEY"])
if not key.is_file():
    sys.exit(f"No worker key in {key}: run `job.sh probe` on this pod and reseal the W&B key")
private = serialization.load_pem_private_key(key.read_bytes(), password=None)
oaep = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
for sealed in sys.argv[1].split(","):
    try:
        print(private.decrypt(base64.b64decode(sealed), oaep).decode())
        break
    except ValueError:
        continue
else:
    sys.exit("None of the sealed W&B keys belongs to this pod: run `job.sh probe` here and reseal")
PY
}

case "${1:-}" in
probe)
    KEY=$KEY NAS=$NAS BUNDLE=$BUNDLE python - <<'PY'
import importlib, os, platform, subprocess
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

key = Path(os.environ["KEY"])
if not key.exists():
    private = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    key.chmod(0o600)
private = serialization.load_pem_private_key(key.read_bytes(), password=None)
print(private.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo).decode())
import socket
import torch
print("host", socket.gethostname())
print("python", platform.python_version(), "torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
for module in ("cupy", "torch_geometric", "torch_spline_conv", "torch_cluster", "onnxruntime", "lpips",
               "srforge", "wandb"):
    try:
        print(module, getattr(importlib.import_module(module), "__version__", "ok"))
    except Exception as error:
        print(module, "FAILED", repr(error))
bundle = Path(os.environ["NAS"]) / (os.environ["BUNDLE"] + ".tar")
print("bundle on NAS:", bundle, "present" if bundle.is_file() else "MISSING")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
PY
    python -c "import task_driven_sr.training.train; print('task_driven_sr imports ok')"
    ;;
train)
    [ $# -ge 3 ] || { echo "usage: $0 train <sealed W&B key> <model>:<variant>... [-- overrides]" >&2; exit 2; }
    sealed=$2
    shift 2
    runs=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do runs+=("$1"); shift; done
    [ "${1:-}" = "--" ] && shift
    if [ -n "${RESTORE_RUN_ID:-}" ] && [ ${#runs[@]} -ne 1 ]; then
        echo "RESTORE_RUN_ID continues exactly one <model>:<variant>" >&2; exit 2
    fi
    fetch
    WANDB_API_KEY=$(decrypt "$sealed")
    export WANDB_API_KEY RESTORE_BUNDLE_DIR=$WS/$BUNDLE RESTORE_WORK=$WS/runs
    for spec in "${runs[@]}"; do
        bash tools/cluster/train.sh "$spec" "$@"
    done
    ;;
*)
    echo "usage: $0 probe | train <sealed W&B key> <model>:<variant>... [-- overrides]" >&2
    exit 2
    ;;
esac
