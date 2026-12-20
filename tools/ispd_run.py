"""Run one ISPD router configuration in a new evidence directory (Linux)."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time

from ispd_inputs import REPO_ROOT, extract_inputs, hash_file, load_case


def live_peak_kib(pid):
    # A zombie has no VmHWM entry. Its final rusage is still available to wait4.
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1])
    return 0


def wait_for_router(pid, wake_signals, deadline, timeout, rss_limit_kib):
    """Return None on exit or a reason to kill the child. The caller reaps it."""
    while True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
            return None
        remaining = None if deadline is None else (deadline - time.monotonic_ns()) / 10**9
        if remaining is not None and remaining <= 0:
            return f'router exceeded {timeout} seconds'
        if rss_limit_kib:
            peak = live_peak_kib(pid)
            if peak > rss_limit_kib:
                return f'router peak RSS {peak} KiB exceeded {rss_limit_kib} KiB'
            remaining = min(remaining, 0.1) if remaining is not None else 0.1
        if remaining is None:
            signum = signal.sigwait(wake_signals)
        else:
            event = signal.sigtimedwait(wake_signals, remaining)
            signum = event.si_signo if event else None
        if signum == signal.SIGTERM:
            return 'runner received SIGTERM'


def run_router(command, directory, timeout, rss_limit_kib=0):
    """Measure wall time and the Linux wait4 high-water mark for the child's lifetime."""
    termination_requested = False

    def request_termination(signum, frame):
        nonlocal termination_requested
        termination_requested = True

    # The handler can run during launch and cleanup without interrupting either.
    with (directory / 'router.log').open('wb') as log:
        previous = signal.signal(signal.SIGTERM, request_termination)
        try:
            start = time.monotonic_ns()
            deadline = start + timeout * 10**9 if timeout else None
            child = subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
            wake_signals = {signal.SIGCHLD, signal.SIGTERM}
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, wake_signals)
            exited = False
            error = None
            try:
                if not termination_requested:
                    error = wait_for_router(child.pid, wake_signals, deadline, timeout, rss_limit_kib)
                    exited = error is None
            finally:
                try:
                    # WNOWAIT keeps the child's PID reserved until this single reap.
                    if not exited:
                        os.kill(child.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                    elapsed = time.monotonic_ns() - start
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        finally:
            signal.signal(signal.SIGTERM, previous)
    result = dict(exit_code=child.returncode, elapsed_ns=elapsed, peak_rss_kib=usage.ru_maxrss)
    if termination_requested:
        result['error'] = 'runner received SIGTERM'
    elif error:
        result['error'] = error
    elif timeout and elapsed >= timeout * 10**9:
        result['error'] = f'router exceeded {timeout} seconds'
    elif rss_limit_kib and usage.ru_maxrss > rss_limit_kib:
        result['error'] = f'router child lifetime peak RSS {usage.ru_maxrss} KiB exceeded {rss_limit_kib} KiB'
    return result


def run(args, result, cancelled=lambda: False):
    directory = args.run_dir
    case = load_case(args.case)
    paths = extract_inputs(case, directory)
    binary = args.binary.resolve(strict=True)
    reader = args.reader.resolve(strict=True)
    inputs = {key: str(path.resolve().relative_to(directory)) for key, path in paths.items()}
    params = dict(lef=inputs['lef'], **{'def': inputs['def']}, output='routed.def',
                  threads=str(args.threads), verbose='1')
    tables = {}
    if args.mode == 'guided':
        params['guide'] = inputs['guide']
    else:
        for name in ('POST9.dat', 'POWV9.dat'):
            target = directory / name
            shutil.copyfile(REPO_ROOT / 'src/gr/flute' / name, target)
            tables[name] = hash_file(target)

    if args.entry == 'params':
        params.update(OR_SEED=str(args.seed), OR_K=str(args.or_k))
        (directory / 'router.params').write_text(''.join(f'{k}:{v}\n' for k, v in params.items()))
        command = [str(binary), 'router.params']
    else:
        command = [str(binary)]
        for key, value in params.items():
            command.extend(['-' + key, value])

    result.update(binary_sha256=hash_file(binary), reader_sha256=hash_file(reader),
                  command=command, cwd=str(directory), machine=platform.node(),
                  affinity=sorted(os.sched_getaffinity(0)), entry=args.entry,
                  environment={k: v for k, v in os.environ.items()
                               if k.startswith(('OMP_', 'GOMP_', 'LD_'))},
                  comparison_key=dict(case=args.case, year=case['year'], mode=args.mode,
                                      inputs={k: hash_file(paths[k]) for k in ('lef','def','guide')},
                                      tables=tables, threads=args.threads, seed=args.seed,
                                      or_k=args.or_k, parameters='compiled defaults'))
    if args.rss_limit_kib:
        result['rss_limit_kib'] = args.rss_limit_kib
    if cancelled():
        raise RuntimeError('runner received SIGTERM')
    result.update(run_router(command, directory, args.timeout, args.rss_limit_kib))
    if 'error' in result:
        raise RuntimeError(result['error'])
    if result['exit_code']:
        raise RuntimeError(f"router exited with {result['exit_code']}")
    if cancelled():
        raise RuntimeError('runner received SIGTERM')
    with (directory / 'router.log').open('rb') as log:
        log.seek(max(0, log.seek(0, os.SEEK_END) - 512))
        if not re.search(rb'^Runtime taken \(hrt\): [0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?\s*\Z',
                         log.read(), re.MULTILINE):
            raise ValueError('router log is missing its final runtime record')
    output = directory / 'routed.def'
    with (directory / 'def-reader.log').open('wb') as log:
        subprocess.run([reader, output], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    if args.mode == 'unguided':
        guide = directory / 'route.guide'
        if not guide.stat().st_size:
            raise ValueError('empty generated guide')
        result['generated_guide_sha256'] = hash_file(guide)
    result.update(output_sha256=hash_file(output), status='routed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--reader', type=Path, default=REPO_ROOT / 'build/ispd_read_def')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--mode', choices=('guided', 'unguided'), default='guided')
    parser.add_argument('--entry', choices=('cli', 'params'), default='cli')
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--or-k', type=float, default=0.)
    parser.add_argument('--timeout', type=int, default=0, help='router time limit in seconds')
    parser.add_argument('--rss-limit-kib', type=int, default=0,
                        help='limit the router child lifetime peak RSS reported by wait4, in KiB (0 disables)')
    args = parser.parse_args()
    if args.threads < 1 or args.timeout < 0 or args.rss_limit_kib < 0:
        parser.error('threads must be positive and resource limits nonnegative')
    if not math.isfinite(args.or_k):
        parser.error('OR_K must be finite')
    if args.entry == 'cli' and (args.seed != -1 or args.or_k != 0):
        parser.error('seed and OR_K overrides require --entry params')
    args.run_dir = args.run_dir.resolve()
    result = dict(status='failed')
    cancelled = False

    def request_termination(signum, frame):
        nonlocal cancelled
        cancelled = True

    previous = signal.signal(signal.SIGTERM, request_termination)
    try:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        try:
            run(args, result, lambda: cancelled)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            result['error'] = str(exc)
            print(exc, file=sys.stderr)
        finally:
            if cancelled:
                result.update(status='failed', error='runner received SIGTERM')
            temporary = args.run_dir / 'result.json.tmp'
            temporary.write_text(json.dumps(result, indent=2) + '\n')
            temporary.replace(args.run_dir / 'result.json')
    finally:
        signal.signal(signal.SIGTERM, previous)
    return int(result['status'] != 'routed')


if __name__ == '__main__':
    sys.exit(main())
