#!/usr/bin/env bash
# Pack the committed code (HEAD) for fleet jobs. The fleet API answers uploads with 502, so
# fleet/restore-train.yaml reads the code from the NAS storage, like the data bundle.
#
#   bash tools/cluster/build_code.sh [output directory]
set -euo pipefail
out=${1:-/mnt/d/RESTORE/cluster}
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "warning: uncommitted changes are not packed; the tar holds HEAD only" >&2
fi
name=restore-code-$(git rev-parse --short=10 HEAD)
mkdir -p "$out"
git archive --format=tar -o "$out/$name.tar.partial" HEAD
mv "$out/$name.tar.partial" "$out/$name.tar"
(cd "$out" && sha256sum "$name.tar" > "$name.tar.sha256")
echo "$name"
