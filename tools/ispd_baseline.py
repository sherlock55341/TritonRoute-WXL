"""Summarize per-case P0 observations from one or more routing evidence roots."""
import argparse
import csv
import json
import sys
from pathlib import Path

from ispd_inputs import DEFAULT_MANIFEST, REPO_ROOT, hash_file
from ispd_score import FAILURE_FILE, load_failed_score, load_score


def observation(directory, case, mode, threads, binary_hash):
    row = dict(case=case['id'], mode=mode, threads=threads, routing='unverified',
               scoring='unverified', score_evidence='', error='', directory=str(directory), wall_ns='', peak_rss_kib='',
               output_sha256='', metrics='', diagnostics='', penalties='')
    result = directory / 'result.json'
    if not result.is_file():
        return row
    run = json.loads(result.read_text())
    key = run.get('comparison_key', {})
    expected = {k: case['members'][k]['sha256'] for k in ('lef', 'def', 'guide')}
    if not key or 'binary_sha256' not in run:
        row['error'] = run.get('error', 'incomplete provenance')
        return row
    tables = {}
    if mode == 'unguided':
        tables = {name: hash_file(REPO_ROOT / 'src/gr/flute' / name)
                  for name in ('POST9.dat', 'POWV9.dat')}
    expected_key = dict(case=case['id'], year=case['year'], mode=mode, threads=threads,
                        inputs=expected, tables=tables, seed=-1, or_k=0, parameters='compiled defaults')
    if key != expected_key or run['binary_sha256'] != binary_hash:
        raise ValueError(f'{directory}: different baseline configuration')

    if run['status'] == 'failed':
        row.update(routing='failed', error=run['error'])
        return row
    if run['status'] != 'routed' or run['output_sha256'] != hash_file(directory / 'routed.def'):
        raise ValueError(f'{directory}: invalid routed artifact')
    for role, expected_hash in expected.items():
        if hash_file(directory / f'input.{role}') != expected_hash:
            raise ValueError(f'{directory}: changed input {role}')
    for name, expected_hash in tables.items():
        if hash_file(directory / name) != expected_hash:
            raise ValueError(f'{directory}: changed FLUTE table {name}')
    if mode == 'unguided' and hash_file(directory / 'route.guide') != run.get('generated_guide_sha256'):
        raise ValueError(f'{directory}: invalid generated guide')
    row.update(routing='routed', wall_ns=run['elapsed_ns'], peak_rss_kib=run['peak_rss_kib'],
               output_sha256=run['output_sha256'])
    # Retain previous attempts and identify every terminal scoring record.
    attempts = sorted(directory.glob('score-*'))
    successes = [attempt for attempt in attempts if (attempt / 'score.json').is_file()]
    if len(successes) > 1:
        raise ValueError(f'{directory}: multiple successful score attempts')
    failures = [attempt for attempt in attempts if (attempt / FAILURE_FILE).is_file()]
    row['score_evidence'] = ' '.join(str(attempt) for attempt in failures + successes)
    for attempt in failures:
        failure = load_failed_score(attempt, result)
        row.update(scoring='failed', error=f"{failure['stage']}: {failure['error']}")
    if successes:
        score = load_score(successes[0])
        if score['year'] != case['year'] or score['inputs'] != dict(expected, routed=row['output_sha256']):
            raise ValueError(f'{successes[0]}: score inputs differ from the run')
        penalties = {k: c['penalty'] for k, c in score['components'].items()}
        row.update(scoring='scored', metrics=json.dumps(score['metrics'], sort_keys=True),
                   diagnostics=json.dumps(score['diagnostics'], sort_keys=True),
                   penalties=json.dumps(penalties, sort_keys=True))
    return row


def rows(roots, cases, binary_hash, *, include_reruns=False, unguided_cases=()):
    for case in cases:
        modes = ['guided']
        if case['id'].endswith(('_sample', '_test1')) or case['id'] in unguided_cases:
            modes.append('unguided')
        for mode in modes:
            for threads in (1, 8):
                name = f"{case['id']}-{mode}-{threads}"
                matches = [root / name for root in roots if (root / name).exists()]
                if len(matches) > 1 and not include_reruns:
                    raise ValueError(f'multiple directories for {name}')
                if include_reruns and len({path.resolve() for path in matches}) != len(matches):
                    raise ValueError(f'repeated run directory for {name}')
                # Keep every attempt visible, including a timeout before a successful retry.
                for directory in matches or [roots[0] / name]:
                    yield observation(directory, case, mode, threads, binary_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--include-reruns', action='store_true',
                        help='emit a separate row for each matching run directory in argument order')
    parser.add_argument('--unguided-case', action='append', default=[], metavar='CASE',
                        help='include both unguided thread counts for an additional manifest case')
    args = parser.parse_args()
    if args.include_reruns and len({root.resolve() for root in args.runs}) != len(args.runs):
        parser.error('each run root must be supplied once')
    cases = json.loads(DEFAULT_MANIFEST.read_text())['cases']
    extra_cases = set(args.unguided_case)
    unknown = extra_cases.difference(cases)
    if unknown:
        parser.error('unknown unguided case: ' + ', '.join(sorted(unknown)))
    records = list(rows(args.runs, cases.values(), hash_file(args.binary),
                        include_reruns=args.include_reruns, unguided_cases=extra_cases))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)


if __name__ == '__main__':
    main()
