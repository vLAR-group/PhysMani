#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="$repo_root/third_party/updated_3d_diffuser_actor/packages/physmani_wm"

for conda_env in 3d_diffuser_actor lerobot; do
  echo "Installing physmani_wm into $conda_env"
  conda run --no-capture-output -n "$conda_env" \
    python -m pip install --no-deps -e "$package_dir"
  conda run --no-capture-output -n "$conda_env" \
    python -c "import physmani_wm; print(physmani_wm.__file__)"
done
