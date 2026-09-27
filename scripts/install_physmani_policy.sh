#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="$repo_root/packages/physmani_policy"

export TMPDIR="$repo_root/.git/runtime-tmp"
export MAX_JOBS="${MAX_JOBS:-2}"
mkdir -p "$TMPDIR"

echo "Installing FPS CUDA extension from outer package sources"
conda run --no-capture-output -n 3d_diffuser_actor \
  python -m pip install \
    --force-reinstall \
    --no-deps \
    --no-build-isolation \
    --no-cache-dir \
    "$package_dir/third_party/fps"

echo "Installing physmani_policy into 3d_diffuser_actor"
conda run --no-capture-output -n 3d_diffuser_actor \
  python -m pip install --no-deps -e "$package_dir"

conda run --no-capture-output -n 3d_diffuser_actor \
  python -c "from physmani_policy.models.foresight_diffuser_actor_v6 import ForesightDiffuserActorV6; print(ForesightDiffuserActorV6.__module__)"
