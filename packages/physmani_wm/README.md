# physmani_wm

Online FreeGave world model and WebSocket server for PhysMani.

The simulator and policy supply observations through the client-server
interface. This package provides world-model initialization, updates, and
prediction. It does not include the separate ngv_robot offline data generator.

## Runtime

Run the online world-model server in the existing lerobot environment.

The pre-migration GPU baseline used Python 3.10, PyTorch 2.7.1+cu126,
and NumPy 2.2.6. The dependency list in pyproject.toml is not an
environment lockfile.

Preserve the existing PyTorch and CUDA extension builds during this
refactor. In the checked lerobot environment, functorch is bundled
with PyTorch and does not require a separate installation.

## External prerequisites

Install physmani_bench from the same PhysMani checkout. It supplies
benchmark utilities, logging, and IPC, including websockets==13.1.

The following dependencies use local source builds in the current runtime.
Paths below are relative to the top-level PhysMani checkout.

Import                         Source directory
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
pytorch3d.ops                  third_party/pytorch3d
─────────────────────────────  ───────────────────────────────────────────────────────────
diff_gaussian_rasterization    third_party/diff-gaussian-rasterization-extentions
─────────────────────────────  ───────────────────────────────────────────────────────────
simple_knn._C                  third_party/Deformable-3D-Gaussians/submodules/simple-knn
─────────────────────────────  ───────────────────────────────────────────────────────────
gsplat.rendering               third_party/gsplat

Use the project's existing source builds and matching CUDA/PyTorch
environment. Do not substitute packages downloaded by these names from
PyPI.

RLBench and PyRep also use the project's local source installations for
simulator integration. They are not declared as PyPI dependencies here.

Installing physmani_wm alone does not install these external prerequisites.

## Install into the existing environments

Run these commands from third_party/updated_3d_diffuser_actor after
preparing the external prerequisites:

conda run -n lerobot python -m pip install --no-deps -e packages/physmani_bench -e packages/physmani_wm
conda run -n 3d_diffuser_actor python -m pip install --no-deps -e packages/physmani_bench -e packages/physmani_wm

--no-deps preserves the existing runtime. It does not install missing
dependencies or prove that the environment is complete.

The world-model server runs in lerobot. Installation into
3d_diffuser_actor also supports existing imports and compatibility tests.

## Data and log paths

Set PHYSMANI_PROJECT_ROOT before starting the server to choose the base
directory explicitly.

Without this variable:

- An editable checkout under packages/physmani_wm/physmani_wm uses the
directory containing packages as its default root.

The existing evaluation launchers explicitly set PHYSMANI_PROJECT_ROOT
to updated_3d_diffuser_actor so data, checkpoint and log paths retain
their R4 locations.

- Other installation layouts use the process working directory.

The root is selected when physmani_wm.world_server is imported.

Relative episode paths are first checked under this root. If the candidate
does not exist, the existing working-directory fallback applies. Explicit
relative log paths are resolved under the selected root.

## Validation boundaries

Import checks and CPU unit tests do not validate CUDA execution.

Final migration acceptance also requires a fresh Python process that
blocks imports of the legacy utils and diffuser_actor packages,
followed by a real init -> update -> predict comparison against the
saved pre-migration baseline.