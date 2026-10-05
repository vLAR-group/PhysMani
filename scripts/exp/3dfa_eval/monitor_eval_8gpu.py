#!/usr/bin/env python3
"""Read-only progress monitor for the latest managed 3DFA ckpt99999 evaluation."""
import argparse
import datetime
import statistics
import sys
import time
from pathlib import Path
from start_eval_8gpu import resolve_run, read_json, same_process, metrics, check_namespace


def duration(seconds):
    if seconds is None:
        return '--'
    return '%dh%02dm' % (int(seconds) // 3600, int(seconds) % 3600 // 60)


def report(run, config):
    now = time.time()
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
    print('3DFA run=%s  ckpt=99999 seed=0 target=640' % config['run_id'])
    print('GPU  state       completed success  last-write  ETA*      tasks (normal/high)')
    total = wins = summaries = 0
    estimates = []
    healthy = True
    for lane in config['lanes']:
        gpu = lane['gpu']
        state = read_json(run / ('gpu%s.status.json' % gpu), {})
        alive = same_process(read_json(run / ('gpu%s.pid.json' % gpu)))
        status = state.get('status', 'STARTING')
        if not alive and status not in ('DONE', 'FAILED', 'STOPPED'):
            status = 'EXITED'
        if (run / 'STOP').exists() and not alive and status != 'DONE':
            status = 'STOPPED'
        count = success = invalid = 0
        latest = 0
        samples = []
        parts = []
        missing = []
        for task in lane['tasks']:
            found, bad = metrics(config, task)
            expected = {tuple(x) for x in config['episode_ids'][task]}
            unexpected = set(found) - expected
            accepted = {k: v for k, v in found.items() if k in expected}
            n = len(accepted)
            count += n
            success += sum(v[0] == 1 for v in accepted.values())
            invalid += bad + len(unexpected)
            times = sorted(v[1] for v in accepted.values())
            latest = max([latest] + times)
            intervals = [b - a for a, b in zip(times, times[1:]) if b > a]
            rate = statistics.mean(intervals[-10:]) if len(intervals) >= 3 else None
            samples.append(rate)
            missing.append(40 - n)
            parts.append('%s/40' % n)
            summary = read_json(Path(config['output']) / 'seed0' / (task + '.json'))
            summaries += bool(summary)
        eta = None
        provisional = False
        if count == 80:
            eta = 0
        elif alive and status in ('STARTING', 'RUNNING'):
            known = [x for x in samples if x is not None]
            if known:
                fallback = max(known)
                eta = sum(n * (s if s is not None else fallback) for n, s in zip(missing, samples))
                provisional = any(n > 0 and s is None for n, s in zip(missing, samples))
        if invalid:
            status = 'BAD_METRIC'
        if status in ('FAILED', 'STOPPED', 'EXITED', 'BAD_METRIC'):
            healthy = False
            eta = None
        estimates.append(eta)
        age = '%ss' % int(now - latest) if latest else '--'
        stale = ' !STALE' if latest and now - latest > 900 and count < 80 else ''
        print('%-4s %-11s %3s/80    %3s      %-10s %-9s %s%s' %
              (gpu, status, count, success, age, duration(eta) + ('~' if provisional else ''), '/'.join(parts), stale))
        if state.get('error'):
            print('     ERROR: ' + state['error'])
        if invalid:
            print('     Invalid/unexpected metric files: %s' % invalid)
        total += count
        wins += success
    overall = max(estimates) if healthy and all(x is not None for x in estimates) else None
    print('TOTAL %s/640 | success=%s | task summaries=%s/16 | bottleneck ETA*=%s' %
          (total, wins, summaries, duration(overall)))
    print('* ETA uses recent metric-write intervals, not exact episode timing; ~ borrows the paired task rate.')
    print('  Startup/retries/task differences can extend ETA; last-write >15min flags STALE, not automatic failure.')
    print('Logs: ' + str(run))
    print('Results: ' + config['output'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=10)
    args = parser.parse_args()
    run, config = resolve_run(args.run_dir)
    check_namespace(config)
    while True:
        if sys.stdout.isatty() and not args.once:
            print('\033[2J\033[H', end='')
        report(run, config)
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nMonitor exited; evaluation continues.')
