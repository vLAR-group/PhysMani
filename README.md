# PhysMani: Physics-principled 3D World Model for Dynamic Object Manipulation

**ECCV 2026**

[License: CC BY-NC-SA 4.0](./LICENSE)

## 📢 Release Notes

### 🚀 v1.0 — Refactored Release

PhysMani gets a ground-up refactor: cleaner code, more baselines, and the full data pipeline, from collecting demonstrations to training the world model and policy.

- 🧩 **Refactored, modular codebase.** PhysMani is now organized into three independent, installable packages:
  - `physmani_bench`: the PhysMani-Bench simulation environment and episode I/O.
  - `physmani_policy`: future-aware action policy training and inference.
  - `physmani_wm`: the physics-principled 3D Gaussian world model.

  The legacy `updated_3d_diffuser_actor` submodule is gone. Training, evaluation, and data tools all run from this repository.
- 🤖 **3DFA baseline: train and evaluate.** Reproduce the 3DFA baseline end to end with `scripts/exp/3dfa_train/` and the 8-GPU evaluation launcher in `scripts/exp/3dfa_eval/`. Released 3DFA checkpoints are downloaded by `scripts/download_physmani_checkpoints.sh`.
- 🎥 **Data collection.** Collect expert demonstrations on PhysMani-Bench in parallel with `scripts/exp/physmani_data/collect_expert_4proc.py`, then package them for training with `package_data.py`.
- 🌐 **World-model data generation.** Generate world-model predictions for policy training across multiple GPUs with `scripts/exp/physmani_data/generate_wm_data.py`.

### 🌱 v0.0 — Initial Release

- PhysMani training and simulation evaluation code, Docker environment, and data and checkpoint download scripts.

## Overview

PhysMani is a framework for manipulating fast and dynamically moving targets in unstructured 3D environments. It couples a physics-principled 3D Gaussian world model (inspired by [FreeGave](https://github.com/vLAR-group/FreeGave) with a future-aware action policy, enabling physically grounded future-dynamics prediction and low-latency action generation.

![PhysMani framework overview](./assets/framework_overview.png)

*Figure 1. PhysMani framework: the physics-principled 3D Gaussian world model (top right) and the future-aware action policy (bottom right). The world model is optimized online and predicts a divergence-free Gaussian velocity field as future dynamics; the policy fuses the predicted future dynamics into action prediction through a learnable cross-attention.*

This release provides the code, Docker environment, data links, and scripts needed to collect data, generate world-model data, and train and evaluate PhysMani and the 3DFA baseline on PhysMani-Bench.

![PhysMani-Bench examples](./assets/physmani_bench.webp)

*Figure 2. PhysMani-Bench examples. Eight task groups, each with a normal-speed and a high-speed variant, giving 16 tasks in total.*

## Release Scope

Included in this release:

- Refactored PhysMani packages: `physmani_bench`, `physmani_policy`, and `physmani_wm`.
- PhysMani training and evaluation code.
- 3DFA baseline training and evaluation code.
- Data collection and world-model data generation scripts.
- PhysMani-Bench data and checkpoint download scripts.

Not included yet:

- 3DDA / ManiGaussian / Pi0.5 baselines.

## Clone

```bash
git clone --recursive https://github.com/vLAR-group/PhysMani.git
cd PhysMani
export PHYSMANI_ROOT_DIR="$(pwd)"
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```



## Docker

Build the image from the PhysMani repository root:

```bash
cd ${PHYSMANI_ROOT_DIR}
docker build -t physmani:v0.1 .
```

Create a GPU container from the PhysMani repository root. Set `PHYS_MANI_CUDA_ARCH_LIST` to the target GPU architecture to reduce CUDA extension compilation time. Keep `--shm-size=16g` (or larger) for PyTorch dataloaders and distributed training; the Docker default 64 MB shared memory can cause `SIGBUS` failures.

```bash
docker run -dit --gpus all \
  --name physmani_v01 \
  --shm-size=16g \
  -v "$PWD":/usr/app/Code/PhysMani \
  -e PHYS_MANI_REPO_ROOT=/usr/app/Code/PhysMani \
  -e PHYS_MANI_CUDA_ARCH_LIST="8.6" \
  physmani:v0.1
```

Common CUDA arch values:


| GPU            | `PHYS_MANI_CUDA_ARCH_LIST` |
| -------------- | -------------------------- |
| RTX 3090       | `8.6`                      |
| RTX 4090 / L20 | `8.9`                      |
| A100 / A800    | `8.0`                      |


Enter the container:

```bash
docker exec -it physmani_v01 bash
```

Inside the container, run the runtime setup script from the mounted PhysMani repository:

```bash
cd ${PHYS_MANI_REPO_ROOT}
bash ${PHYS_MANI_REPO_ROOT}/docker/setup-runtime.sh
```

The runtime setup installs the mounted runtime repositories and compiles CUDA extensions for the selected architecture. It is expected to take several minutes on first run.

Then install the three PhysMani packages from this repository in editable mode. `physmani_bench` must be installed before `physmani_wm`:

```bash
cd ${PHYS_MANI_REPO_ROOT}
bash scripts/install_physmani_bench.sh
bash scripts/install_physmani_wm.sh
bash scripts/install_physmani_policy.sh 
```



## Data

PhysMani scripts expect the dataset under:

```text
data/rmt/physmani_bench/
```

Run data download commands on the host from the PhysMani repository root, not inside the Docker container. The download script prefers Hugging Face CLI/Xet for faster public downloads. If `hf` is not available, it asks whether to install it; if installation is skipped or unavailable, it falls back to slower `curl`. 

Download the data archives from Hugging Face (https://huggingface.co/datasets/vLAR/PhysMani-Bench):

```bash
cd ${PHYSMANI_ROOT_DIR}
bash scripts/download_physmani_bench.sh default
```

The default group downloads only the test set, validation packaged data, validation world-model data, and instructions. This keeps bandwidth low for environment and evaluation checks.

Available groups:

```bash
bash scripts/download_physmani_bench.sh test
bash scripts/download_physmani_bench.sh val
bash scripts/download_physmani_bench.sh train
bash scripts/download_physmani_bench.sh wm
bash scripts/download_physmani_bench.sh instructions
bash scripts/download_physmani_bench.sh all
```

Add `--extract` to download and extract archives into the dataset root. If the archives have already been downloaded, use `--extract-only` to skip downloading and only extract existing files:

```bash
bash scripts/download_physmani_bench.sh default --extract
bash scripts/download_physmani_bench.sh default --extract-only
```

Rebuild the RLBench-style test indices after extracting the test set:

```bash
# Inside the container
conda activate 3d_diffuser_actor
cd ${PHYS_MANI_REPO_ROOT}
rm -rf data/rmt/physmani_bench/test/*/variation*
python scripts/exp/physmani_data/rearrange_rlbench_demos.py \
  --root_dir $(pwd)/data/rmt/physmani_bench/test
```

After extraction, verify the expected paths:

```bash
cd ${PHYSMANI_ROOT_DIR}
# default group
test -d data/rmt/physmani_bench/test
test -d data/rmt/physmani_bench/val_package_compressed
test -f instructions/rmt/rmt_instructions_v5_rldyna19task_genvel_withstr.pkl
# train / all groups only
test -d data/rmt/physmani_bench/train_package_compressed
```

The test set is now distributed as `physmani_bench_test_v1.0.tar.gz`. The original `physmani_bench_test.tar.gz` remains on Hugging Face for older code; existing legacy test data can be converted with `scripts/exp/physmani_data/migrate_test_pickles.py`.

## Checkpoints

Run checkpoint download commands on the host from the PhysMani repository root, not inside the Docker container. The checkpoint script uses the same Hugging Face CLI/Xet fast path and `curl` fallback as the data script.

Download the release checkpoints from Hugging Face (https://huggingface.co/datasets/vLAR/PhysMani-Bench):

```bash
cd ${PHYSMANI_ROOT_DIR}
bash scripts/download_physmani_checkpoints.sh --extract
```

With `--extract`, the script places all checkpoints under `train_logs/`:

```text
train_logs/
├── diffuser_actor_peract.pth                          # PerAct initialization for Stage 1
├── 3darf_pretrain/
│   └── diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/
│       └── epoch_99999.pth                            # PhysMani Stage 1
├── physmani/
│   └── diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/
│       └── epoch_79999.pth ... epoch_99999.pth        # PhysMani (Stage 2)
└── 3dfa/
    └── diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/
        └── epoch_79999.pth ... epoch_99999.pth        # 3DFA baseline
```

The Stage 1 asset is [`checkpoints/physmani_stage1_ckpt.pth`](https://huggingface.co/datasets/vLAR/PhysMani-Bench/blob/main/checkpoints/physmani_stage1_ckpt.pth). An existing Stage 1 checkpoint at that path is preserved.

## Train PhysMani

Full training requires the training package, validation package, world-model predictions, instructions, and the checkpoints above. Prepare them on the host from the PhysMani repository root:

```bash
cd ${PHYSMANI_ROOT_DIR}
bash scripts/download_physmani_bench.sh all --extract
bash scripts/download_physmani_checkpoints.sh --extract
```

Training has two stages. Each stage runs 100k steps on 3 GPUs (`ngpus=3`) by default:

| Stage | Script | Initialized from | Output |
| --- | --- | --- | --- |
| 1. Pretrain | `scripts/exp/physmani_train/train_3darf.sh` | `train_logs/diffuser_actor_peract.pth` | `train_logs/3darf_pretrain/` |
| 2. PhysMani | `scripts/exp/physmani_train/train_3dafdprf+velattn.sh` | `train_logs/3darf_pretrain/diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/epoch_99999.pth` (output of Stage 1, or the downloaded Stage 1 checkpoint) | `train_logs/physmani/` |

Inside the container:

```bash
conda activate 3d_diffuser_actor
cd ${PHYS_MANI_REPO_ROOT}
# Stage 1: pretrain (skip this if you use the downloaded Stage 1 checkpoint)
bash scripts/exp/physmani_train/train_3darf.sh
# Stage 2: train PhysMani
bash scripts/exp/physmani_train/train_3dafdprf+velattn.sh
```

> **Note:** Stage 1 writes to the same path as the downloaded Stage 1 checkpoint. Running `train_3darf.sh` overwrites it. To start from the released Stage 1 checkpoint, run Stage 2 only.

## Evaluate PhysMani

Evaluation uses three processes in the container: a policy server, a world-model server, and a client. Open three terminals and start them in this order.

Terminal 1, policy server:

```bash
cd ${PHYS_MANI_REPO_ROOT}
bash scripts/exp/physmani_eval/eval_sim_3dafdprf_policy_server.sh 0 0.0.0.0 8765
```

Terminal 2, world-model server:

```bash
cd ${PHYS_MANI_REPO_ROOT}
bash scripts/exp/physmani_eval/eval_sim_3dafdprf_world_server.sh 0 0.0.0.0 8866
```

Terminal 3, client. It prints the two server commands and waits for Enter before connecting:

```bash
conda activate 3d_diffuser_actor
cd ${PHYS_MANI_REPO_ROOT}
bash scripts/exp/physmani_eval/gpu0.sh
```

`gpu0.sh` evaluates checkpoint 99999 on `beat_the_rotating_buzz`. Edit `CKPT_LIST` and the task name in `gpu0.sh` to evaluate other checkpoints or tasks. Evaluation logs are written under `eval_logs/`.

For the full 16-task, 640-episode evaluation on 8 GPUs, use `scripts/exp/physmani_eval/start_eval_8gpu.py`:

```bash
python scripts/exp/physmani_eval/start_eval_8gpu.py --check --expect-outer-head "$(git rev-parse HEAD)"
python scripts/exp/physmani_eval/start_eval_8gpu.py --expect-outer-head "$(git rev-parse HEAD)"
```

> **Note:** The 8-GPU launcher pins each lane to fixed CPU cores and NUMA nodes that match our 8-GPU servers, and `--check` fails on other topologies. On other machines, run the evaluation with `gpu0.sh`, one task at a time.

## 3DFA Baseline

3DFA is fine-tuned from the same Stage 1 checkpoint, `train_logs/3darf_pretrain/diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/epoch_99999.pth`, so download the checkpoints (or run Stage 1) first. Training writes to `train_logs/3dfa/`:

```bash
conda activate 3d_diffuser_actor
cd ${PHYS_MANI_REPO_ROOT}
bash scripts/exp/3dfa_train/train_3dfa.sh
```

Evaluation does not use a world-model server. Start the policy server in one terminal, then run the client in another:

```bash
bash scripts/exp/3dfa_eval/eval_sim_3dafdprf_policy_server.sh 0 0.0.0.0 8765
bash scripts/exp/3dfa_eval/gpu0.sh
```

The 8-GPU launcher `scripts/exp/3dfa_eval/start_eval_8gpu.py` follows the same usage and topology requirements as the PhysMani launcher.

## Data Collection and World-Model Data

- `scripts/exp/physmani_data/collect_expert_4proc.py` collects expert demonstrations on PhysMani-Bench in parallel. It runs a preflight check by default; add `--start` to launch.
- `scripts/exp/physmani_data/package_data.py` packages collected episodes for training.
- `scripts/exp/physmani_data/generate_wm_data.py` generates world-model predictions for policy training across multiple GPUs, for example:

```bash
python scripts/exp/physmani_data/generate_wm_data.py \
  --data-dir data/rmt/<your_dataset> --splits train --gpus 0,1,2 --num-processes 3
```

Run any script with `--help` for all options.



## TODO

- Release 3DDA / ManiGaussian / Pi0.5 baselines.



## Acknowledgements

This release builds on the following open-source projects.

Adapted into the `physmani_wm` and `physmani_policy` packages:

- [FreeGave](https://github.com/vLAR-group/FreeGave)
- [3D Diffuser Actor](https://github.com/nickgkan/3d_diffuser_actor)

Included as submodules under `third_party/`:

- [RLBench](https://github.com/stepjam/RLBench)
- [PyRep](https://github.com/stepjam/PyRep)
- [Deformable-3D-Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians)
- [diff-gaussian-rasterization-extentions](https://github.com/ingra14m/diff-gaussian-rasterization-extentions)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d)

We thank the authors and contributors of these projects for making their code publicly available.


## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{yun2026physmani,
  title     = {{PhysMani}: Physics-principled 3D World Model for Dynamic Object Manipulation},
  author    = {Yun, Peng and Huang, Shouwang and Li, Hao and Li, Jinxi and Wang, Jianan and Yang, Bo},
  booktitle = {European Conference on Computer Vision},
  year      = {2026}
}
```



## License

This project is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](./LICENSE).
