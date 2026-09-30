#!/usr/bin/env python3
"""PhysMani release evaluation: 8 GPUs, 2 sequential tasks/GPU, checkpoint 99999 only."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

SCRIPT = Path(__file__).resolve()
OUTER_ROOT = SCRIPT.parents[3]
ROOT = OUTER_ROOT
RUNS = OUTER_ROOT / 'eval_logs' / '_8gpu_runs'
MODEL = 'diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100'
BASE_TASKS = [
    'beat_the_rotating_buzz', 'insert_onto_rotating_peg',
    'pick_moving_target_on_the_table', 'place_cups_on_rotating_frame',
    'remove_cups_from_rotating_frame', 'put_rubbish_in_moving_bin',
    'push_moving_button', 'moving_basketball_in_hoop',
]


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.%s.tmp' % os.getpid())
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def identity(pid):
    try:
        fields = Path('/proc/%s/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'ticks': fields[19], 'pgid': int(fields[2]),
                'state': fields[0]}
    except (OSError, ValueError, IndexError):
        return None


def same_process(record):
    now = identity(record['pid']) if record else None
    return bool(now and now['ticks'] == record['ticks'] and now['state'] != 'Z')


def group_members(pgid):
    result = []
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            item = identity(int(path.name))
            if item and item['pgid'] == pgid and item['state'] != 'Z':
                result.append(item)
    return result


def owned_members(config):
    """Find inherited run token, including orphan descendants after leader death."""
    marker = ('PHYSMANI_EVAL_RUN_TOKEN=' + config['process_token']).encode()
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        before = identity(int(path.name))
        if not before or before['state'] == 'Z':
            continue
        try:
            owned = marker in (path / 'environ').read_bytes().split(b'\0')
        except (OSError, PermissionError):
            continue
        if owned and same_process(before):
            members.append(before)
    return members


def stop_members(members, grace=10):
    # Identity-check every PID. Never pkill by executable name, port or GPU.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for item in members:
            if item['pid'] != os.getpid() and same_process(item):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(item['pid'], sig)
        deadline = time.monotonic() + (grace if sig == signal.SIGTERM else 2)
        while time.monotonic() < deadline:
            if not any(same_process(x) for x in members if x['pid'] != os.getpid()):
                break
            time.sleep(.2)


def resolve_run(value=None):
    if value:
        run = Path(value).resolve()
    else:
        latest = RUNS / 'latest'
        if not latest.exists():
            raise RuntimeError('No run yet. Start with start_eval_8gpu.py.')
        run = RUNS / latest.read_text().strip()
    config = read_json(run / 'run.json')
    if not config:
        raise RuntimeError('Missing/invalid run.json: %s' % run)
    return run, config


def check_namespace(config):
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    ns = os.readlink('/proc/self/ns/pid')
    if config['boot_id'] != boot or config['pid_namespace'] != ns:
        raise RuntimeError('Run this command inside the SAME container as the launcher.')


def lanes_config():
    lanes = []
    for gpu, task in enumerate(BASE_TASKS):
        first = 4 * gpu if gpu < 4 else 20 + 4 * (gpu - 4)
        cpus = list(range(first, first + 4)) + list(range(first + 40, first + 44))
        lanes.append({'gpu': gpu, 'node': gpu // 4, 'cpus': cpus,
                      'policy_port': 18765 + gpu, 'world_port': 18865 + gpu,
                      'tasks': [task, task + '_high_speed']})
    return lanes


def metrics(config, task):
    base = Path(config['output']) / MODEL / 'vis_evaluation' / task
    found, invalid = {}, 0
    for path in base.glob('variation*/episode*/metric_dict.json'):
        try:
            obj = json.loads(path.read_text())
            values = [v for k, v in obj.items() if k.startswith(task + '_variation') and k.endswith('_reward')]
            if len(values) != 1 or not isinstance(values[0], list) or len(values[0]) != 1:
                raise ValueError('invalid reward schema')
            reward = values[0][0]
            if reward not in (0, 1):
                raise ValueError('invalid binary reward')
            key = (path.parent.parent.name, path.parent.name)
            found[key] = (float(reward), path.stat().st_mtime)
        except (OSError, ValueError, TypeError):
            invalid += 1
    return found, invalid


def check_source_heads(expect_outer_head):
    actual = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'],
        cwd=OUTER_ROOT,
        text=True,
    ).strip()
    if actual != expect_outer_head:
        raise RuntimeError(
            'Expected outer_head %s, got %s'
            % (expect_outer_head, actual)
        )
    return {'outer_head': actual}


def preflight(expect_outer_head):
    heads = check_source_heads(expect_outer_head)
    for tool in ('bash', 'taskset', 'conda', 'nvidia-smi', 'xvfb-run'):
        if not shutil.which(tool):
            raise RuntimeError('Required tool missing: ' + tool)
    if sys.version_info < (3, 8):
        raise RuntimeError('Python >=3.8 required')
    instructions = (
        ROOT
        / 'instructions/rmt/rmt_instructions_v5_rldyna19task_genvel_withstr.pkl'
    )
    if not instructions.is_file():
        raise RuntimeError('Instructions file missing: %s' % instructions)
    if instructions.stat().st_size == 0:
        raise RuntimeError('Instructions file is empty: %s' % instructions)
    with instructions.open('rb') as stream:
        stream.read(1)
    weight = ROOT / 'train_logs/physmani' / MODEL / 'epoch_99999.pth'
    if not weight.is_file() or weight.stat().st_size != 198812275:
        raise RuntimeError('Checkpoint missing or unexpected size: %s' % weight)
    digest = hashlib.sha256()
    with weight.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != '64b48d3113311207586fa64f42105f8caa1ffecbd4e674a89b77a41ee7ffc018':
        raise RuntimeError('Checkpoint SHA-256 differs from the locked release weight')
    for name in ('eval_sim_3dafdprf_policy_server.sh', 'eval_sim_3dafdprf_world_server.sh',
                 'eval_sim_3dafdprfv6_nogateadapter_client.sh'):
        if not (SCRIPT.parent / name).is_file():
            raise RuntimeError('Missing release launcher: ' + name)
    allowed = os.sched_getaffinity(0)
    gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                       '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    if len(gpu_rows) != 8:
        raise RuntimeError('Expected all 8 GPUs visible in this container')
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                      '--format=csv,noheader'], text=True).strip()
    if active:
        raise RuntimeError('GPU compute processes already exist; refusing to overlap: ' + active)
    for row in gpu_rows:
        if int(row.split(',')[-1].strip()) > 512:
            raise RuntimeError('GPU appears occupied (>512 MiB): ' + row)
    envs = json.loads(subprocess.check_output(['conda', 'env', 'list', '--json'], text=True))['envs']
    if not {'lerobot', '3d_diffuser_actor'} <= {Path(x).name for x in envs}:
        raise RuntimeError('Missing lerobot / 3d_diffuser_actor conda environment')
    indexed_ids = {}
    for lane in lanes_config():
        gpu = lane['gpu']
        for cpu in lane['cpus']:
            if cpu not in allowed:
                raise RuntimeError('CPU not allowed: %s' % cpu)
            siblings = Path('/sys/devices/system/cpu/cpu%s/topology/thread_siblings_list' % cpu).read_text().strip()
            expected = '%s,%s' % (cpu % 40, cpu % 40 + 40)
            if siblings != expected:
                raise RuntimeError('Unexpected HT topology: CPU%s %s' % (cpu, siblings))
            if not Path('/sys/devices/system/cpu/cpu%s/node%s' % (cpu, lane['node'])).exists():
                raise RuntimeError('Unexpected CPU NUMA node')
        pci = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=pci.bus_id',
                                       '--format=csv,noheader'], text=True).strip().lower()
        pci = pci[-12:]
        node = int(Path('/sys/bus/pci/devices', pci, 'numa_node').read_text())
        if node != lane['node']:
            raise RuntimeError('GPU NUMA mapping changed: GPU%s node%s' % (gpu, node))
        for port in (lane['policy_port'], lane['world_port']):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        for task in lane['tasks']:
            root = ROOT / 'data/rmt/physmani_bench/test' / task
            indexed = sorted(root.glob('variation*/episodes/episode*'))
            raw = list((root / 'all_variations/episodes').glob('episode*'))
            if len(indexed) != 40 or len(raw) != 40:
                raise RuntimeError('%s: raw=%s indexed=%s, expected 40/40. Run README rearrange in this container.' % (task, len(raw), len(indexed)))
            targets = set()
            for ep in indexed:
                if not ep.is_symlink() or not ep.is_dir() or not (ep / 'low_dim_obs.pkl').is_file():
                    raise RuntimeError('Invalid episode index/symlink: %s' % ep)
                targets.add(ep.resolve())
            if len(targets) != 40 or targets != {x.resolve() for x in raw}:
                raise RuntimeError('Index differs from 40 raw episodes: ' + task)
            indexed_ids[task] = sorted((ep.parent.parent.name, ep.resolve().name) for ep in indexed)
        print('GPU%s NUMA%s CPUs=%s tasks=%s' % (gpu, node, lane['cpus'], lane['tasks']), flush=True)
    print('PASS: ckpt99999, 16 tasks x40, topology, environments and ports. No jobs launched.', flush=True)
    health_python = str(next(Path(x) / 'bin/python' for x in envs if Path(x).name == '3d_diffuser_actor'))
    return indexed_ids, gpu_rows, heads, health_python


def lane_main(run, gpu):
    config = read_json(run / 'run.json')
    lane = config['lanes'][gpu]
    device = config['gpu_devices'][str(gpu)]
    state_path = run / ('gpu%s.status.json' % gpu)
    processes = []
    state = {'gpu': gpu, 'status': 'STARTING', 'task': None, 'started': time.time()}

    def save(**updates):
        state.update(updates)
        state['updated'] = time.time()
        write_json(state_path, state)

    def stopped(signum, frame):
        raise InterruptedError('stop requested')

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    write_json(run / ('gpu%s.pid.json' % gpu), identity(os.getpid()))

    def spawn(cmd, name):
        if (run / 'STOP').exists():
            raise InterruptedError('stop requested')
        stream = open(run / name, 'a', buffering=1)
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        finally:
            stream.close()
        processes.append(proc)
        return proc

    try:
        save()
        if (run / 'STOP').exists():
            raise InterruptedError('stop requested')
        server_args = [
            ('policy', 'eval_sim_3dafdprf_policy_server.sh', lane['policy_port']),
            ('world', 'eval_sim_3dafdprf_world_server.sh', lane['world_port']),
        ]
        servers = []
        for name, script, port in server_args:
            servers.append(spawn(['bash', str(SCRIPT.parent / script), device, '127.0.0.1', str(port)],
                                 'gpu%s.%s.log' % (gpu, name)))
        deadline = time.monotonic() + 240
        while True:
            if any(p.poll() is not None for p in servers):
                raise RuntimeError('Server exited during startup; inspect server logs')
            ready = True
            for _, _, port in server_args:
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.5):
                        pass
                except OSError:
                    ready = False
            if ready:
                probe = '''import sys,msgpack
from websockets.sync.client import connect
for port in sys.argv[1:]:
 with connect('ws://127.0.0.1:'+port, open_timeout=3, close_timeout=1) as ws:
  metadata=msgpack.unpackb(ws.recv(timeout=3), raw=False)
  assert metadata.get('status') == 'ready', metadata
'''
                try:
                    result = subprocess.run([config['health_python'], '-c', probe,
                                             str(lane['policy_port']), str(lane['world_port'])],
                                            capture_output=True, text=True, timeout=12)
                    if result.returncode == 0:
                        break
                    save(readiness_error=result.stderr[-1000:])
                except subprocess.TimeoutExpired:
                    save(readiness_error='WebSocket ready probe timed out')
            if time.monotonic() > deadline:
                raise RuntimeError('Server readiness timed out after 240s')
            time.sleep(2)
        for task in lane['tasks']:
            save(status='RUNNING', task=task, task_started=time.time())
            cmd = ['bash', '-c', 'eval "$(conda shell.bash hook)" && conda activate 3d_diffuser_actor && exec bash "$@"',
                   'physmani-client', str(SCRIPT.parent / 'eval_sim_3dafdprfv6_nogateadapter_client.sh'),
                   'test', '99999', str(lane['policy_port']), str(lane['world_port']), device, '100', task, config['round']]
            client = spawn(cmd, 'gpu%s.%s.client.log' % (gpu, task))
            while client.poll() is None:
                if (run / 'STOP').exists():
                    raise InterruptedError('stop requested')
                if any(p.poll() is not None for p in servers):
                    raise RuntimeError('Server exited while client was running')
                time.sleep(2)
            if client.returncode != 0:
                raise RuntimeError('Client exit=%s for %s' % (client.returncode, task))
            found, invalid = metrics(config, task)
            expected = {tuple(x) for x in config['episode_ids'][task]}
            summary = read_json(Path(config['output']) / 'seed0' / (task + '.json'))
            if invalid or set(found) != expected or not summary:
                raise RuntimeError('Incomplete result for %s: %s/40, invalid=%s, summary=%s' % (task, len(found), invalid, bool(summary)))
            save(last_completed=task)
        save(status='DONE', finished=time.time())
    except InterruptedError as exc:
        save(status='STOPPED', error=str(exc))
    except BaseException as exc:
        save(status='FAILED', error='%s: %s' % (type(exc).__name__, exc))
        print(state['error'], flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop_members([x for x in group_members(os.getpgrp()) if x['pid'] != os.getpid()], grace=5)
        for proc in processes:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '__lane':
        lane_main(Path(sys.argv[2]), int(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Preflight only; do not launch')
    parser.add_argument('--expect-outer-head', required=True,
                        help='Expected outer PhysMani commit SHA')
    args = parser.parse_args()
    os.chdir(ROOT)
    episode_ids, gpu_rows, heads, health_python = preflight(
        args.expect_outer_head
    )
    if args.check:
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for previous in RUNS.glob('*/run.json'):
            previous_config = read_json(previous)
            if previous_config and previous_config.get('process_token') and owned_members(previous_config):
                raise RuntimeError('Existing managed run is active: %s' % previous.parent)
        run_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_%s' % os.getpid()
        run = RUNS / run_id
        run.mkdir()
        round_id = '8gpu_' + run_id
        output = OUTER_ROOT / 'eval_logs' / ('physmani_test_ckpt99999_time5_camready_round' + round_id)
        output.mkdir()  # refuse reuse of any existing output directory
        config = {'run_id': run_id, 'round': round_id, 'created': time.time(), 'checkpoint': 99999,
                  'seed': 0, 'target': 640, 'output': str(output), 'root': str(ROOT),
                  'outer_root': str(OUTER_ROOT), 'outer_head': heads['outer_head'],
                  'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  'pid_namespace': os.readlink('/proc/self/ns/pid'), 'lanes': lanes_config(),
                  'episode_ids': episode_ids, 'gpus': gpu_rows, 'health_python': health_python,
                  'process_token': uuid.uuid4().hex,
                  'gpu_devices': {row.split(',')[0].strip(): row.split(',')[1].strip() for row in gpu_rows}}
        write_json(run / 'run.json', config)
        (RUNS / 'latest').write_text(run_id + '\n')
        env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   PHYSMANI_EVAL_RUN_TOKEN=config['process_token'])
        started = []
        try:
            for lane in config['lanes']:
                gpu = lane['gpu']
                with open(run / ('gpu%s.lane.log' % gpu), 'a') as log:
                    lane_env = dict(
                        env,
                        TORCHINDUCTOR_CACHE_DIR=str(run / ('torchinductor_gpu%s' % gpu)),
                        TRITON_CACHE_DIR=str(run / ('triton_gpu%s' % gpu)),
                    )
                    proc = subprocess.Popen(['taskset', '-c', ','.join(map(str, lane['cpus'])),
                                             sys.executable, str(SCRIPT), '__lane', str(run), str(gpu)],
                                            cwd=ROOT, env=lane_env, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                started.append(proc)
                record = identity(proc.pid)
                if not record:
                    raise RuntimeError('Lane failed to start: GPU%s' % gpu)
                write_json(run / ('gpu%s.pid.json' % gpu), record)
            print('LAUNCHED 8 background lanes. Check monitor for readiness/results.')
            print('RUN_DIR=' + str(run))
            print('OUTPUT=' + str(output))
            print('Monitor: python3 %s' % (SCRIPT.parent / 'monitor_eval_8gpu.py'))
            print('Stop:    python3 %s' % (SCRIPT.parent / 'stop_eval_8gpu.py'))
        except BaseException:
            (run / 'STOP').touch()
            for proc in started:
                stop_members(group_members(proc.pid), grace=3)
            raise


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit('ERROR: %s' % exc)
