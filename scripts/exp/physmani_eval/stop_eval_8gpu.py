#!/usr/bin/env python3
"""Stop only processes registered to this PhysMani eight-GPU run."""
import argparse
import fcntl
import os
import signal
import time
from start_eval_8gpu import (RUNS, resolve_run, check_namespace, read_json,
                            same_process, group_members, stop_members, owned_members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', help='Default: latest managed run')
    parser.add_argument('--grace', type=int, default=15)
    args = parser.parse_args()
    run, config = resolve_run(args.run_dir)
    check_namespace(config)
    with open(RUNS / '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (run / 'STOP').touch()
        members = owned_members(config)
        for gpu in range(8):
            record = read_json(run / ('gpu%s.pid.json' % gpu))
            if same_process(record) and record['pid'] == record['pgid']:
                members.extend(group_members(record['pgid']))
        unique = {x['pid']: x for x in members}
        print('Stopping run %s: %s verified processes' % (config['run_id'], len(unique)))
        # Signal whole groups initially so Xvfb, simulator, and server descendants
        # receive TERM too. PID identity prevents targeting a recycled leader.
        for gpu in range(8):
            record = read_json(run / ('gpu%s.pid.json' % gpu))
            if same_process(record) and record['pid'] == record['pgid']:
                try:
                    os.killpg(record['pgid'], signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + max(0, args.grace)
        while time.monotonic() < deadline and any(same_process(x) for x in unique.values()):
            time.sleep(.25)
        stop_members(list(unique.values()), grace=0)
        # Catch children forked near the first snapshot, and leader-less groups.
        for _ in range(3):
            extra = owned_members(config)
            if not extra:
                break
            stop_members(extra, grace=1)
        remaining = [x['pid'] for x in owned_members(config)]
        if remaining:
            raise RuntimeError('Processes still alive: %s' % remaining)
        print('STOPPED. Results/logs retained. Other runs and eez179 untouched.')


if __name__ == '__main__':
    main()
