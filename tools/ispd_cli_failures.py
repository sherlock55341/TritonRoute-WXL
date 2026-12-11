"""Characterize invalid router invocations using one verified ISPD sample."""
import argparse
import json
from pathlib import Path
import resource
import subprocess

from ispd_inputs import extract_inputs, hash_file, load_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    template = ['-lef', 'input.lef', '-def', 'input.def', '-guide', 'input.guide',
                '-output', 'routed.def', '-threads', '1']
    commands = {
        'missing-value': template[:-1],
        'missing-param-file': ['absent.params'],
        'missing-lef': ['-lef', 'absent.lef'] + template[2:],
        'missing-def': template[:3] + ['absent.def'] + template[4:],
        'missing-guide': template[:5] + ['absent.guide'] + template[6:],
        'bad-guide': template[:5] + ['broken.guide'] + template[6:],
        'unwritable-output': template[:7] + ['output-directory'] + template[8:],
    }
    case = load_case('ispd18_sample')
    results = {}
    for name, options in commands.items():
        directory = args.output / name
        directory.mkdir()
        paths = extract_inputs(case, directory)
        if name == 'bad-guide':
            (directory / 'broken.guide').write_text('nonexistent_net_123\n(\n0 0 100 100 Metal3\n)\n')
        if name == 'unwritable-output':
            (directory / 'output-directory').mkdir()
        expected_files = {path.name for path in directory.iterdir()} | {'router.log'}
        command = [str(binary), *options]
        with (directory / 'router.log').open('wb') as log:
            try:
                result = subprocess.run(command, cwd=directory, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=30)
                exit_code = result.returncode
            except subprocess.TimeoutExpired:
                exit_code = None
        original = all(hash_file(path) == case['members'][key]['sha256']
                       for key, path in paths.items())
        unexpected = sorted(path.name for path in directory.iterdir()
                            if path.name not in expected_files)
        # The directory used as an invalid output target must remain empty.
        target = directory / options[options.index('-output') + 1] if '-output' in options else None
        output_created = False
        if target and target.exists():
            output_created = (not target.is_dir() or any(target.iterdir())
                              or name != 'unwritable-output')
        ok = original and exit_code is not None and exit_code > 0 and not unexpected and not output_created
        results[name] = dict(command=command, exit_code=exit_code, inputs_preserved=original,
                             requested_output=str(target) if target else None, output_created=output_created,
                             unexpected_files=unexpected,
                             verdict='passed' if ok else 'failed')
    (args.output / 'summary.json').write_text(json.dumps({
        'case': case['id'], 'binary_sha256': hash_file(binary), 'checks': results,
    }, indent=2) + '\n')
    return int(any(result['verdict'] != 'passed' for result in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
