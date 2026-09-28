#!/usr/bin/env python3
"""Four concurrent expert collectors on eez179; no policy/world servers."""

import argparse
import contextlib
import datetime
import fcntl
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time


EPISODES = 2
CAMERAS = ("front", "8", "16", "36")
BASE_TASKS = (
    "beat_the_rotating_buzz", "insert_onto_rotating_peg",
    "pick_moving_target_on_the_table", "place_cups_on_rotating_frame",
    "remove_cups_from_rotating_frame", "put_rubbish_in_moving_bin",
    "push_moving_button", "moving_basketball_in_hoop",
)
GPU_PCI = ("0000:18:00.0", "0000:3b:00.0", "0000:af:00.0")
BLOCKED = {"utils", "datasets_module", "diffuser_actor", "diffusers", "flash_attn", "dgl"}


def lanes():
    result = []
    for index, (gpu, start) in enumerate(((0, 0), (1, 8), (2, 20), (2, 28))):
        physical = list(range(start, start + 8))
        tasks = [name + suffix for name in BASE_TASKS[2*index:2*index+2]
                 for suffix in ("", "_high_speed")]
        result.append(dict(lane=index, gpu=gpu, node=0 if gpu < 2 else 1,
                           cpus=physical + [cpu + 40 for cpu in physical], tasks=tasks))
    return result


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "safe.directory=" + str(root), "-C", str(root), *args],
        text=True, timeout=30).strip()


def configure_source_paths(root):
    # Use the same project forks as the verified expert smoke launcher.
    sources = [root, root.parent / "RLBench", root.parent / "PyRep"]
    for path in reversed(sources):
        sys.path.insert(0, str(path))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(path) for path in sources] + [os.environ.get("PYTHONPATH", "")])


def rollout_kwargs(task, task_dir):
    # The existing public API adds one demo for a single variation.
    return dict(task_str=task, max_steps=20, num_variations=1,
                num_demos=EPISODES - 1, max_tries=5, verbose=True,
                dense_interpolation=True, interpolation_length=11,
                num_history=3, num_future_frames=10,
                vis_save_dir=str(task_dir / "episodes"),
                bool_future_info=False, bool_use_ground_truth_action=False,
                bool_world_server=False)


def validate_task(task_dir, task):
    """Validate persisted data without requiring successful task reward."""
    import numpy as np
    from physmani_bench.io_utils import read_pkl

    base = Path(task_dir) / "episodes" / task / "variation0"
    expected = {"episode%d" % i for i in range(EPISODES)}
    actual = {p.name for p in base.glob("episode*") if p.is_dir()}
    if actual != expected:
        raise RuntimeError("Expected %s; got %s" % (sorted(expected), sorted(actual)))
    summary = []
    for index in range(EPISODES):
        episode = base / ("episode%d" % index)
        metrics = json.loads((episode / "metric_dict.json").read_text())
        reward = metrics["%s_variation0_epi%d_reward" % (task, index)]
        if not isinstance(reward, list) or len(reward) != 1 or reward[0] not in (0, 1):
            raise RuntimeError("Invalid reward record: %s" % episode)
        data = episode / "demo" / episode.name
        required = ["low_dim_obs.pkl", "variation_number.pkl",
                    "variation_descriptions.pkl", "target_state.pkl"]
        for name in required:
            if not (data / name).is_file() or not (data / name).stat().st_size:
                raise RuntimeError("Missing data file: %s" % (data / name))
        frames = sorted(int(p.stem) for p in (data / "front_rgb").glob("*.png"))
        if not frames or frames != list(range(len(frames))):
            raise RuntimeError("Missing/non-contiguous image frames: %s" % data)
        observations = read_pkl(data / "low_dim_obs.pkl")
        # Preserve the known extra terminal observation; do not rewrite data.
        if len(observations) not in (len(frames), len(frames) + 1):
            raise RuntimeError("Unexpected observation/image counts: %s" % data)
        for obs in observations:
            for field in ("gripper_pose", "gripper_open", "joint_positions"):
                if not np.isfinite(np.asarray(getattr(obs, field))).all():
                    raise RuntimeError("Non-finite observation: " + field)
            for field in ("front_camera_intrinsics", "front_camera_extrinsics",
                          "front_camera_near", "front_camera_far"):
                if field not in obs.misc or not np.isfinite(np.asarray(obs.misc[field])).all():
                    raise RuntimeError("Missing/non-finite front calibration: " + field)
        for frame in frames:
            files = [data / folder / ("%d.png" % frame)
                     for folder in ("front_rgb", "front_depth", "front_mask")]
            files.append(data / "expert_info" / ("%d.pkl" % frame))
            for camera in CAMERAS[1:]:
                for folder, suffix in (("images", "png"), ("depths", "png"),
                                       ("masks", "png"), ("poses", "pkl")):
                    files.append(data / "nerf_data" / str(frame) / folder /
                                 (camera + "." + suffix))
            if any(not p.is_file() or not p.stat().st_size for p in files):
                raise RuntimeError("Missing frame output: %s frame%d" % (data, frame))
            expert = read_pkl(data / "expert_info" / ("%d.pkl" % frame))
            trajectory = expert["trajectory"]
            if hasattr(trajectory, "detach"):
                trajectory = trajectory.detach().cpu().numpy()
            trajectory = np.asarray(trajectory)
            if ("stage" not in expert or trajectory.size == 0 or
                    trajectory.shape[-1] != 8 or not np.isfinite(trajectory).all()):
                raise RuntimeError("Invalid expert trajectory: %s frame%d" % (data, frame))
        if not any((data / "vis").glob("*.png")):
            raise RuntimeError("Missing debug images: %s" % data)
        summary.append(dict(episode=index, reward=reward[0], image_frames=len(frames),
                            low_dim_frames=len(observations), data=str(data)))
    return summary


class RejectModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError("Collection must not import: " + fullname)


def collect_task(task, task_dir, seed):
    sys.meta_path.insert(0, RejectModelImports())
    import numpy as np
    import torch
    from physmani_bench.collect import ExpertActioner
    from physmani_bench.rlbench_env import RLBenchEnv

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    task_dir = Path(task_dir)
    (task_dir / "input_data").mkdir()
    env = RLBenchEnv(data_path=str(task_dir / "input_data"), image_size=(256, 256),
                     apply_rgb=True, apply_depth=True, apply_pc=True, headless=True,
                     apply_cameras=CAMERAS, collision_checking=False,
                     bool_expert_actioner=True)
    actioner = ExpertActioner(apply_cameras=CAMERAS, action_dim=8, device="cuda:0")
    try:
        rates = env.evaluate_task_on_multiple_variations(
            actioner=actioner, **rollout_kwargs(task, task_dir))
    except BaseException:
        with contextlib.suppress(Exception):
            env.env.shutdown()
        raise
    episodes = validate_task(task_dir, task)
    loaded = sorted(name for name in sys.modules if name.split(".")[0] in BLOCKED)
    if loaded:
        raise RuntimeError("Forbidden modules loaded: %s" % loaded)
    save_json(task_dir / "result.json", dict(task=task, episodes=episodes,
              success_rate=float(rates["mean"]), reward_is_acceptance_gate=False,
              forbidden_modules=loaded))


def child_environment(lane, run, gpu_uuid):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=gpu_uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    cache = run / ("lane%d" % lane["lane"]) / "cache"
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "torchinductor")
    env["TRITON_CACHE_DIR"] = str(cache / "triton")
    return env


def child_command(script, lane, task, task_dir, seed):
    return ["taskset", "-c", ",".join(map(str, lane["cpus"])), "xvfb-run", "-a",
            sys.executable, "-u", str(script), "--worker", task,
            "--task-dir", str(task_dir), "--seed", str(seed)]


def preflight(root, expected_head, expected_outer_head):
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("Run in the existing Python 3.8 3d_diffuser_actor environment")

    outer_root = root.parents[1]
    head = git(root, "rev-parse", "HEAD")
    outer_head = git(outer_root, "rev-parse", "HEAD")
    if head != expected_head:
        raise RuntimeError("Expected inner HEAD %s; got %s" % (expected_head, head))
    if outer_head != expected_outer_head:
        raise RuntimeError(
            "Expected outer HEAD %s; got %s" % (expected_outer_head, outer_head)
        )
    if git(
        outer_root, "status", "--porcelain", "--untracked-files=all", "--",
        "packages/physmani_bench",
        "scripts/exp/physmani_data/collect_expert_4proc.py",
    ):
        raise RuntimeError("Benchmark package or collection script has uncommitted changes")
    for tool in ("taskset", "xvfb-run", "nvidia-smi"):
        if not shutil.which(tool):
            raise RuntimeError("Missing tool: " + tool)
    for name in ("COPPELIASIM_ROOT", "LD_LIBRARY_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        if not os.environ.get(name):
            raise RuntimeError("Simulator environment variable is missing: " + name)
    import physmani_bench
    from physmani_bench import contracts
    if contracts.ACTION_DIM != 8:
        raise RuntimeError("ACTION_DIM must be 8")
    expected = outer_root / "packages/physmani_bench/physmani_bench/__init__.py"
    if Path(physmani_bench.__file__).resolve() != expected.resolve():
        raise RuntimeError("Editable package points to a different checkout")
    blocker = RejectModelImports()
    sys.meta_path.insert(0, blocker)
    try:
        from physmani_bench.rlbench_env import RLBenchEnv
        from physmani_bench.collect import ExpertActioner
    finally:
        sys.meta_path.remove(blocker)
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                    "--format=csv,noheader"], text=True, timeout=30)
    devices = {}
    for row in rows.strip().splitlines():
        index, gpu_uuid, pci = [x.strip() for x in row.split(",")]
        devices[int(index)] = (gpu_uuid, pci.lower()[-12:])
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                     "--format=csv,noheader"], text=True, timeout=30).strip()
    if active:
        raise RuntimeError("GPU compute processes already exist: " + active)
    used_cpus = set()
    for lane in lanes():
        gpu, cpus = lane["gpu"], lane["cpus"]
        if devices.get(gpu, (None, None))[1] != GPU_PCI[gpu]:
            raise RuntimeError("GPU index/PCI mapping changed")
        node = Path("/sys/bus/pci/devices", GPU_PCI[gpu], "numa_node").read_text().strip()
        if int(node) != lane["node"]:
            raise RuntimeError("GPU NUMA mapping changed")
        if used_cpus.intersection(cpus) or not set(cpus) <= os.sched_getaffinity(0):
            raise RuntimeError("Overlapping or unavailable CPUs")
        used_cpus.update(cpus)
        for cpu in cpus:
            base = Path("/sys/devices/system/cpu/cpu%d" % cpu)
            siblings = (base / "topology/thread_siblings_list").read_text().strip()
            if siblings != "%d,%d" % (cpu % 40, cpu % 40 + 40):
                raise RuntimeError("HT topology changed")
            if not (base / ("node%d" % lane["node"])).exists():
                raise RuntimeError("CPU NUMA mapping changed")
        print(json.dumps(lane), flush=True)
    print("PASS: four lanes, 16 tasks x 2 episodes; no simulator started", flush=True)
    return (
        {index: item[0] for index, item in devices.items()},
        {"head": head, "outer_head": outer_head},
    )


class FailureCounter:
    def __init__(self):
        self.global_count = 0
        self.per_lane = {}

    def record(self, lane, failed):
        self.global_count = self.global_count + 1 if failed else 0
        self.per_lane[lane] = self.per_lane.get(lane, 0) + 1 if failed else 0
        return self.global_count >= 2 or self.per_lane[lane] >= 2


def swallowed_execution_error(log_path):
    # The frozen rollout catches these exceptions and may still exit zero.
    markers = ("Encounter error in actioner.predict",
               "Encounter error in world_model.predict",
               "Encounter error in reset the environment")
    with Path(log_path).open(errors="replace") as stream:
        for line in stream:
            if any(marker in line for marker in markers):
                return line.strip()
    return None


def stop_children(active):
    # Signal only live process groups created by this supervisor.
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 3)):
        for item in active.values():
            proc = item["proc"]
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if all(item["proc"].poll() is not None for item in active.values()):
                break
            time.sleep(0.2)
    for item in active.values():
        item["log"].close()


def supervise(root, run, devices, seed, task_timeout=1800, *, source_heads):
    script = Path(__file__).resolve()
    manifest = dict(source_heads, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                    episodes_per_task=EPISODES, target_episodes=16*EPISODES,
                    variation=0, seed=seed, lanes=lanes(), gpu_uuids=devices,
                    cameras=CAMERAS, image_size=[256, 256], max_steps=20,
                    task_timeout_seconds=task_timeout,
                    status="RUNNING", tasks={}, reward_is_acceptance_gate=False)
    active, positions, failures = {}, {i: 0 for i in range(4)}, FailureCounter()
    stop_file = run / "STOP"

    def interrupted(signum, frame):
        stop_file.touch()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        save_json(run / "run.json", manifest)
        while True:
            for lane_id, item in list(active.items()):
                code = item["proc"].poll()
                state = manifest["tasks"][item["task"]]
                if code is None and time.monotonic() - item["started"] > task_timeout:
                    state["error"] = "Task exceeded %s seconds" % task_timeout
                    stop_children({lane_id: item})
                    code = item["proc"].poll()
                    if code is None:
                        manifest["stop_reason"] = "Timed-out process did not exit; manual inspection required"
                        stop_file.touch()
                if code is None:
                    continue
                item["log"].close()
                error = state.get("error") or swallowed_execution_error(state["log"])
                failed = code != 0 or error is not None
                state.update(status="FAILED" if failed else "DONE", exit_code=code,
                             error=error)
                print("%s: %s (exit %s)" % (item["task"], state["status"], code), flush=True)
                del active[lane_id]
                if failures.record(lane_id, failed):
                    manifest["stop_reason"] = "Two consecutive task execution/data failures"
                    stop_file.touch()
            save_json(run / "run.json", manifest)
            if stop_file.exists():
                manifest["status"] = "STOPPED"
                break
            for lane in lanes():
                index = lane["lane"]
                if index in active or positions[index] == len(lane["tasks"]):
                    continue
                task = lane["tasks"][positions[index]]
                positions[index] += 1
                lane_dir = run / ("lane%d" % index)
                lane_dir.mkdir(exist_ok=True)
                task_dir = lane_dir / task
                task_dir.mkdir()
                command = child_command(script, lane, task, task_dir, seed)
                log = (lane_dir / (task + ".log")).open("x")
                try:
                    proc = subprocess.Popen(command, cwd=root,
                        env=child_environment(lane, run, devices[lane["gpu"]]),
                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                active[index] = dict(proc=proc, task=task, log=log,
                                     started=time.monotonic())
                manifest["tasks"][task] = dict(status="RUNNING", lane=index,
                    pid=proc.pid, command=command, log=str(lane_dir / (task + ".log")))
                print("START lane%d GPU%d %s" % (index, lane["gpu"], task), flush=True)
            save_json(run / "run.json", manifest)
            if not active:
                manifest["status"] = ("DONE" if all(
                    s["status"] == "DONE" for s in manifest["tasks"].values()) else "FAILED")
                break
            time.sleep(1)
    except BaseException as exc:
        manifest.update(status="FAILED", error=repr(exc))
        raise
    finally:
        stop_children(active)
        for item in active.values():
            manifest["tasks"][item["task"]]["status"] = "STOPPED"
        save_json(run / "run.json", manifest)
    return 0 if manifest["status"] == "DONE" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true", help="Launch; default is preflight only")
    parser.add_argument("--check", action="store_true", help="Preflight only")
    parser.add_argument("--expect-head", help="Expected inner repository commit")
    parser.add_argument("--expect-outer-head", help="Expected outer repository commit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-timeout", type=int, default=1800,
                        help="Watchdog seconds per task, not an expected runtime (default: 1800)")
    parser.add_argument("--worker", choices=[t for lane in lanes() for t in lane["tasks"]],
                        help=argparse.SUPPRESS)
    parser.add_argument("--task-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    outer_root = Path(__file__).resolve().parents[3]
    root = outer_root / "third_party/updated_3d_diffuser_actor"
    configure_source_paths(root)
    os.chdir(root)

    if args.worker:
        collect_task(args.worker, args.task_dir, args.seed)
        return 0

    if args.check and args.start:
        parser.error("Use either --check or --start")
    if args.task_timeout <= 0:
        parser.error("--task-timeout must be positive")
    if not args.expect_head or not args.expect_outer_head:
        parser.error("--expect-head and --expect-outer-head are required")

    devices, source_heads = preflight(
        root, args.expect_head, args.expect_outer_head
    )
    if not args.start:
        return 0

    output_root = outer_root / "eval_logs"
    output_root.mkdir(exist_ok=True)
    with (output_root / ".physmani_data_4proc.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = output_root / (
            "physmani_data_"
            + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_%d" % os.getpid()
        )
        run.mkdir()
        print("RUN_DIR=" + str(run), flush=True)
        print("To stop: create " + str(run / "STOP"), flush=True)
        return supervise(
            root, run, devices, args.seed, args.task_timeout,
            source_heads=source_heads,
        )


if __name__ == "__main__":
    sys.exit(main())
