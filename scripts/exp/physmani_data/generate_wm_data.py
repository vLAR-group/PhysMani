'''
python scripts/exp/physmani_data/generate_wm_data.py \
  --data-dir data/rmt/20260928_physmani_data_dev \
  --splits train \
  --gpus 0,1,2 \
  --num-processes 3 \
  --cores-per-process 4 \
  --visualize
'''
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading


def collect_jobs(data_dir, splits):
    jobs = []
    for split in splits:
        episodes = sorted((data_dir / split).glob(
            "*/all_variations/episodes/episode*"
        ))
        if not episodes:
            raise ValueError(f"No episodes in {data_dir / split}")
        for episode in episodes:
            if not episode.is_dir():
                raise ValueError(f"Invalid episode: {episode}")
            task = episode.parents[2].name
            save_dir = data_dir / f"{split}_wm_predictions"
            output = save_dir / task / "all_variations/episodes" / episode.name
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Output already exists: {output}")
            if not (episode / "low_dim_obs.pkl").is_file():
                raise FileNotFoundError(episode / "low_dim_obs.pkl")
            frames = len(list((episode / "front_rgb").glob("*.png")))
            if frames < 2:
                raise ValueError(f"Too few frames: {episode}")
            jobs.append({
                "episode": str(episode), "save_dir": str(save_dir),
                "output": str(output), "frames": frames,
                "name": f"{split}_{task}_{episode.name}",
            })
    return jobs


def allocate_lanes(gpus, num_processes, cores_per_process):
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=120)
    devices = {}
    for row in rows.splitlines():
        index, uuid, bus = [value.strip() for value in row.split(",")]
        domain, remainder = bus.lower().split(":", 1)
        pci = f"{int(domain, 16):04x}:{remainder}"
        node = int(Path(f"/sys/bus/pci/devices/{pci}/numa_node").read_text())
        devices[int(index)] = (uuid, node)

    allowed = os.sched_getaffinity(0)
    cores = {}
    topology = subprocess.check_output([
        "lscpu", "-p=CPU,CORE,SOCKET,NODE",
    ], text=True)
    for row in topology.splitlines():
        if row.startswith("#") or not row.strip():
            continue
        cpu, core, socket, node = map(int, row.split(","))
        if cpu in allowed:
            cores.setdefault((node, socket, core), []).append(cpu)

    lanes = []
    for index in range(num_processes):
        gpu = gpus[index % len(gpus)]
        if gpu not in devices:
            raise ValueError(f"GPU {gpu} is unavailable")
        uuid, node = devices[gpu]
        candidates = sorted(key for key in cores if node < 0 or key[0] == node)
        if len(candidates) < cores_per_process:
            raise ValueError(f"Not enough unused physical cores for GPU {gpu}")
        cpus = []
        for key in candidates[:cores_per_process]:
            cpus.extend(cores.pop(key))
        lanes.append({
            "index": index, "gpu": gpu, "uuid": uuid, "node": node,
            "cpus": sorted(cpus), "jobs": [],
        })
    return lanes


def generation_command(job, log_dir):
    return [
        sys.executable, "-m", "physmani_wm.offline.run",
        "track_gaussian_representation",
        f"--episode_dir={job['episode']}",
        f"--save_dir={job['save_dir']}", f"--log_dir={log_dir}",
        "--cano_frame_id=0", "--num_update_ids=-1",
        "--max_iter_cano_gaussian=3500", "--max_iter_network=50",
        "--max_iter_gaussian=7", "--num_init_gaussian=25000",
        "--cam_names=front,8,16,36", "--cam_names_eval=front,8,16,36",
    ]


def run_lane(lane, run_dir, visualize, cores_per_process, stop):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = lane["uuid"]
    env["OMP_NUM_THREADS"] = str(cores_per_process)
    env["MKL_NUM_THREADS"] = str(cores_per_process)
    env["PYTHONUNBUFFERED"] = "1"
    affinity = ["taskset", "-c", ",".join(map(str, lane["cpus"]))]
    lane_log = run_dir / f"lane{lane['index']}.log"
    with lane_log.open("w") as stream:
        for job in lane["jobs"]:
            if stop.is_set():
                return
            log_dir = run_dir / job["name"]
            log_dir.mkdir()
            print(f"START lane={lane['index']} {job['name']}", flush=True)
            try:
                commands = [generation_command(job, log_dir)]
                if visualize:
                    commands.append([
                        sys.executable, "-m", "physmani_wm.offline.visualize",
                        "visualize_world_model_update", str(log_dir),
                        "--num_cam=4", "--num_future_frames=10",
                    ])
                for command in commands:
                    print(" ".join(map(shlex.quote, command)), file=stream, flush=True)
                    subprocess.run(
                        affinity + command, env=env, check=True,
                        stdout=stream, stderr=subprocess.STDOUT,
                    )
                if not (Path(job["output"]) / ".success").is_file():
                    raise RuntimeError(f"Missing WM success marker: {job['name']}")
                if visualize and not list((log_dir / "analysis").glob("*.gif")):
                    raise RuntimeError(f"No GIF generated: {job['name']}")
            except Exception:
                stop.set()
                print(f"FAILED {job['name']}; see {lane_log}", flush=True)
                raise
            finally:
                for pattern in ("data_dict_cur_t*.pkl", "eval_dict_cur_t*.pkl"):
                    for path in log_dir.glob(pattern):
                        path.unlink()
            print(f"DONE lane={lane['index']} {job['name']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--num-processes", type=int)
    parser.add_argument("--cores-per-process", type=int, default=4)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(",")]
    num_processes = args.num_processes if args.num_processes is not None else len(gpus)
    if len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        parser.error("GPU IDs must be distinct nonnegative integers")
    if num_processes < 1 or args.cores_per_process < 1:
        parser.error("Process and core counts must be positive")
    if len(set(args.splits)) != len(args.splits):
        parser.error("Splits must be distinct")

    data_dir = args.data_dir.resolve()
    jobs = collect_jobs(data_dir, args.splits)
    if num_processes > len(jobs):
        parser.error("Process count exceeds episode count")
    lanes = allocate_lanes(gpus, num_processes, args.cores_per_process)
    for index, job in enumerate(jobs):
        lanes[index % num_processes]["jobs"].append(job)
    for lane in lanes:
        print(f"lane={lane['index']} GPU={lane['gpu']} NUMA={lane['node']} "
              f"CPUs={lane['cpus']} episodes={len(lane['jobs'])} "
              f"frames={sum(job['frames'] for job in lane['jobs'])}", flush=True)
    print(f"TOTAL episodes={len(jobs)} visualize={args.visualize}", flush=True)
    if args.check:
        print("CHECK PASSED: no jobs launched; no files created.")
        return

    repo_root = Path(__file__).resolve().parents[3]
    run_dir = repo_root / "eval_logs" / "wm_generation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "data_dir": str(data_dir), "visualize": args.visualize,
        "cores_per_process": args.cores_per_process, "lanes": lanes,
    }, indent=2) + "\n")
    print(f"RUN_DIR={run_dir}", flush=True)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=num_processes) as pool:
        futures = [pool.submit(run_lane, lane, run_dir, args.visualize,
                               args.cores_per_process, stop) for lane in lanes]
        for future in futures:
            future.result()
    print(f"COMPLETED {len(jobs)} episodes. RUN_DIR={run_dir}", flush=True)


if __name__ == "__main__":
    main()
