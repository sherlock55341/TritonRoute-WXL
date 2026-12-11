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


def run_router(command, directory, timeout):
    """Reap this child directly so its RSS excludes input preparation and DEF checks."""
    def expired(signum, frame):
        raise TimeoutError(f"router exceeded {timeout} seconds")

    with (directory / 'router.log').open('wb') as log:
        start = time.monotonic_ns()
        child = subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = time.monotonic_ns() - start
            child.returncode = os.waitstatus_to_exitcode(status)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if child.returncode is None:
                child.kill()
                child.wait()
    return dict(exit_code=child.returncode, elapsed_ns=elapsed, peak_rss_kib=usage.ru_maxrss)


def run(args, result):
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
    result.update(run_router(command, directory, args.timeout))
    if result['exit_code']:
        raise RuntimeError(f"router exited with {result['exit_code']}")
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
    args = parser.parse_args()
    if args.threads < 1 or args.timeout < 0:
        parser.error('threads must be positive and timeout nonnegative')
    if not math.isfinite(args.or_k):
        parser.error('OR_K must be finite')
    if args.entry == 'cli' and (args.seed != -1 or args.or_k != 0):
        parser.error('seed and OR_K overrides require --entry params')
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    result = dict(status='failed')
    try:
        run(args, result)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result['error'] = str(exc)
        print(exc, file=sys.stderr)
    finally:
        (args.run_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return int(result['status'] != 'routed')


if __name__ == '__main__':
    sys.exit(main())
