"""Summarize per-case P0 observations from one or more routing evidence roots."""
import argparse
import csv
import json
import sys
from pathlib import Path

from ispd_inputs import DEFAULT_MANIFEST, hash_file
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
    if (key['case'], key['mode'], key['threads'], key['inputs'], key['seed'], key['or_k'],
        run['binary_sha256']) != (case['id'], mode, threads, expected, -1, 0, binary_hash):
        raise ValueError(f'{directory}: different baseline configuration')

    if run['status'] == 'failed':
        row.update(routing='failed', error=run['error'])
        return row
    if run['status'] != 'routed' or run['output_sha256'] != hash_file(directory / 'routed.def'):
        raise ValueError(f'{directory}: invalid routed artifact')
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


def rows(roots, cases, binary_hash):
    for case in cases:
        modes = ['guided']
        if case['id'].endswith(('_sample', '_test1')):
            modes.append('unguided')
        for mode in modes:
            for threads in (1, 8):
                name = f"{case['id']}-{mode}-{threads}"
                matches = [root / name for root in roots if (root / name).exists()]
                if len(matches) > 1:
                    raise ValueError(f'multiple directories for {name}')
                yield observation(next(iter(matches), roots[0] / name), case, mode, threads, binary_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(DEFAULT_MANIFEST.read_text())['cases'].values()
    records = list(rows(args.runs, cases, hash_file(args.binary)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)


if __name__ == '__main__':
    main()
