"""Inventory the ISPD archives and stage verified, read-only run inputs."""

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).with_name("ispd-manifest.json").resolve()
SCHEMA_VERSION = 1
CHUNK_SIZE = 1024 * 1024
INPUT_NAMES = {"lef": "input.lef", "def": "input.def", "guide": "input.guide"}
SOLUTION_NAMES = {"good": "solution.good.def", "bad": "solution.bad.def"}


def hash_stream(source, destination=None):
    digest = hashlib.sha256()
    while chunk := source.read(CHUNK_SIZE):
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return digest.hexdigest()


def hash_file(path):
    with path.open("rb") as source:
        return hash_stream(source)


def verify_routed_files(directory, run):
    """Check the physical inputs and outputs retained with a completed router process."""
    key = run["comparison_key"]
    if key["mode"] not in ("guided", "unguided") or key["inputs"].keys() != INPUT_NAMES.keys():
        raise ValueError(f"{directory}: invalid routing mode or input inventory")
    expected = {name: key["inputs"][role] for role, name in INPUT_NAMES.items()}
    expected["routed.def"] = run["output_sha256"]
    tables = ("POST9.dat", "POWV9.dat") if key["mode"] == "unguided" else ()
    if set(key["tables"]) != set(tables):
        raise ValueError(f"{directory}: invalid FLUTE table inventory")
    if tables:
        expected["route.guide"] = run.get("generated_guide_sha256")
        expected.update(key["tables"])
    for name, checksum in expected.items():
        if hash_file(directory / name) != checksum:
            raise ValueError(f"{directory}: retained {name} differs from router receipt")


def case_archives():
    for year, samples in ((2018, 3), (2019, 4)):
        prefix = f"ispd{year % 100}"
        sample_names = ["sample", *(f"sample{i}" for i in range(2, samples + 1))]
        for group, reference_solutions in (
            (sample_names, True),
            ([f"test{i}" for i in range(1, 11)], False),
        ):
            for name in group:
                case_id = f"{prefix}_{name}"
                yield year, case_id, f"benchmarks/{prefix}/{case_id}.tgz", reference_solutions


def member_role(path):
    name = PurePosixPath(path).name
    if name.endswith(".guide"):
        return "guide"
    if name.endswith(".lef"):
        return "lef"
    if name.endswith(".solution.good.def"):
        return "good"
    if name.endswith(".solution.bad.def"):
        return "bad"
    if name.endswith(".def"):
        return "def"
    return None


def member_metadata(archive, member, destination=None):
    if not member.isfile() or member.size <= 0:
        raise ValueError(f"{member.name}: expected a nonempty regular file")
    with archive.extractfile(member) as source:
        if destination is None:
            digest = hash_stream(source)
        else:
            with destination.open("xb") as output:
                digest = hash_stream(source, output)
            destination.chmod(0o444)
    return {"path": member.name, "sha256": digest, "size": member.size}


def inventory(repo=REPO_ROOT):
    cases = {}
    for year, case_id, relative_path, reference_solutions in case_archives():
        members = {}
        with (repo / relative_path).open("rb") as source:
            archive_sha256 = hash_stream(source)
            source.seek(0)
            with tarfile.open(fileobj=source, mode="r|gz", bufsize=CHUNK_SIZE) as archive:
                for member in archive:
                    role = member_role(member.name)
                    if role is None:
                        continue
                    if role in members:
                        raise ValueError(f"{relative_path}: multiple files for {role}")
                    members[role] = member_metadata(archive, member)
        expected_roles = INPUT_NAMES | (SOLUTION_NAMES if reference_solutions else {})
        if members.keys() != expected_roles.keys():
            raise ValueError(f"{relative_path}: expected {sorted(expected_roles)}, got {sorted(members)}")
        cases[case_id] = {
            "id": case_id,
            "year": year,
            "archive": relative_path,
            "archive_sha256": archive_sha256,
            "members": members,
        }
    return {"schema_version": SCHEMA_VERSION, "cases": cases}


def load_case(case_id, manifest=DEFAULT_MANIFEST):
    with manifest.open(encoding="utf-8") as source:
        contents = json.load(source)
    if contents["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{manifest}: unsupported manifest schema")
    if case_id not in contents["cases"]:
        raise ValueError(f"{manifest}: unknown case {case_id}")
    return contents["cases"][case_id]


def extract_inputs(case, directory, repo=REPO_ROOT, *, solutions=False):
    """Stage pinned archive members in an existing run directory.

    Publish the inputs only after verification. A filename collision fails
    without overwriting an existing input.
    """
    names = INPUT_NAMES | (SOLUTION_NAMES if solutions else {})
    paths = {role: directory / name for role, name in names.items()}
    try:
        expected = {case["members"][role]["path"]: role for role in names}
    except KeyError as e:
        raise ValueError(f"{case['id']}: manifest is missing {e.args[0]}") from e
    if len(expected) != len(names):
        raise ValueError(f"{case['id']}: manifest reuses member paths")

    repo = repo.resolve()
    archive_path = (repo / case["archive"]).resolve()
    if not archive_path.is_relative_to(repo):
        raise ValueError(f"{archive_path}: archive is outside the repository")

    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        with archive_path.open("rb") as source:
            if hash_stream(source) != case["archive_sha256"]:
                raise ValueError(f"{archive_path}: archive SHA-256 mismatch")
            source.seek(0)
            with tarfile.open(fileobj=source, mode="r|gz", bufsize=CHUNK_SIZE) as archive:
                for member in archive:
                    role = expected.pop(member.name, None)
                    if role is None:
                        continue
                    actual = member_metadata(archive, member, staging / names[role])
                    if actual != case["members"][role]:
                        raise ValueError(f"{archive_path}: member metadata mismatch for {member.name}")
        if expected:
            raise ValueError(f"{archive_path}: missing members {', '.join(sorted(expected))}")

        published = []
        try:
            for role, path in paths.items():
                os.link(staging / names[role], path)
                published.append(path)
        except OSError:
            for path in published:
                path.unlink()
            raise
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", type=Path, metavar="MANIFEST", help="verify an existing manifest")
    args = parser.parse_args()
    try:
        contents = inventory(args.repo)
        if args.check is None:
            print(json.dumps(contents, indent=2, sort_keys=True))
        else:
            with args.check.open(encoding="utf-8") as source:
                if json.load(source) != contents:
                    raise ValueError(f"{args.check}: manifest does not match the archives")
    except (OSError, tarfile.TarError, ValueError) as e:
        parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
