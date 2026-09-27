#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="$repo_root/packages/physmani_policy"

if ! conda run --no-capture-output -n 3d_diffuser_actor \
  python -c "import torch; import fps_cuda"; then
  echo "Installing FPS CUDA extension into 3d_diffuser_actor"
  conda run --no-capture-output -n 3d_diffuser_actor \
    python -m pip install --no-deps --no-build-isolation \
    "$package_dir/third_party/fps"
fi

echo "Installing physmani_policy into 3d_diffuser_actor"
conda run --no-capture-output -n 3d_diffuser_actor \
  python -m pip install --no-deps -e "$package_dir"
conda run --no-capture-output -n 3d_diffuser_actor \
  python -c "from physmani_policy.models.foresight_diffuser_actor_v6 import ForesightDiffuserActorV6; print(ForesightDiffuserActorV6.__module__)"
