#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/install_physmani_bench.sh [--check] [ENV_NAME ...]

Default environments: 3d_diffuser_actor lerobot
Run inside the container where these Conda environments exist.
Installs this checkout in editable mode with --no-deps, then checks its import.
Runtime dependencies such as h5py, RLBench and PyRep must already be provided.
--check verifies prerequisites without installing anything.
EOF
}

check_only=false
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
if [[ "${1:-}" == "--check" ]]; then
  check_only=true
  shift
fi
if [[ "$#" -eq 0 ]]; then
  set -- 3d_diffuser_actor lerobot
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="$repo_root/third_party/updated_3d_diffuser_actor/packages/physmani_bench"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is not on PATH. Run inside the configured container." >&2
  exit 1
fi
if [[ ! -f "$package_dir/pyproject.toml" ]]; then
  echo "ERROR: package not found: $package_dir" >&2
  exit 1
fi

# Check every environment before changing any environment.
for env_name in "$@"; do
  if [[ "$env_name" == -* ]]; then
    echo "ERROR: unknown option: $env_name" >&2
    exit 1
  fi
  echo "[check] $env_name"
  conda run --no-capture-output -n "$env_name" python -c \
    'import pip, sys; print("Python:", sys.executable)'
done
if [[ "$check_only" == true ]]; then
  echo "PASS: prerequisites checked; no installation performed."
  exit 0
fi

for env_name in "$@"; do
  echo "[install] $env_name: $package_dir"
  conda run --no-capture-output -n "$env_name" \
    python -m pip install --no-deps -e "$package_dir"
  conda run --no-capture-output -n "$env_name" python -c '
from pathlib import Path
import sys
import physmani_bench
from physmani_bench import contracts

expected = Path(sys.argv[1]) / "physmani_bench" / "__init__.py"
actual = Path(physmani_bench.__file__).resolve()
assert actual == expected.resolve(), (actual, expected)
assert contracts.ACTION_DIM == 8, contracts.ACTION_DIM
print("Package:", actual)
print("ACTION_DIM:", contracts.ACTION_DIM)
print("PASS: editable package import; runtime dependencies were not checked.")
' "$package_dir"
done
