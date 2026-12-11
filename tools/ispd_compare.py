#!/usr/bin/env python3
"""Collect paired ISPD measurements and check per-case regression gates."""

import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys


PERFORMANCE_FIELDS = ("elapsed_ns", "peak_rss_kib")
RUNNER = Path(__file__).with_name("ispd_run.py").resolve()


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise ValueError("expected a positive integer")
    return value


def cpu_list(value):
    cpus = set()
    for interval in value.split(","):
        bounds = interval.split("-")
        start = int(bounds[0])
        stop = int(bounds[-1])
        if len(bounds) > 2 or start < 0 or stop < start:
            raise ValueError(f"invalid CPU interval {interval!r}")
        cpus.update(range(start, stop + 1))
    return cpus


def loadavg():
    return Path("/proc/loadavg").read_text().strip()


def machine_settings(cpus):
    numa = subprocess.run(
        ["numactl", "--show"], capture_output=True, text=True, check=True
    )
    policy = next(line for line in numa.stdout.splitlines() if line.startswith("policy: "))
    if numa.stderr:
        raise ValueError(f"cannot verify NUMA policy: {numa.stderr.strip()}")
    topology = {}
    physical_cores = set()
    for cpu in sorted(cpus):
        cpu_dir = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        siblings = (cpu_dir / "topology/thread_siblings_list").read_text().strip()
        nodes = sorted(node.name for node in cpu_dir.glob("node[0-9]*"))
        topology[str(cpu)] = {"thread_siblings": siblings, "nodes": nodes}
        physical_cores.add(siblings)
    if len(physical_cores) != len(cpus):
        raise ValueError("choose distinct physical cores for the CPU list")
    return {
        "machine_sha256": sha256(Path("/etc/machine-id")),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "topology": topology,
        "numa_policy": policy.removeprefix("policy: "),
        "numa_settings": numa.stdout.strip(),
        "numa_balancing": Path("/proc/sys/kernel/numa_balancing").read_text().strip(),
        "cache_protocol": "one sequential warmup per side, inputs prepared before router timing",
    }


def collect(args):
    cpus = args.cpus
    if len(cpus) < args.threads or not cpus <= os.sched_getaffinity(0):
        raise ValueError("CPU list must provide an available physical core per thread")
    os.sched_setaffinity(0, cpus)
    settings = machine_settings(cpus)
    reference = args.reference.resolve(strict=True)
    candidate = (args.candidate or reference).resolve(strict=True)
    binaries = {"A": reference, "B": candidate}
    binary_hashes = {side: sha256(path) for side, path in binaries.items()}

    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    initial_order = args.start_order
    reverse_order = initial_order[::-1]
    orders = [initial_order if i % 2 == 0 else reverse_order for i in range(args.pairs)]
    runner_options = [
        "--mode", args.mode, "--threads", str(args.threads), "--entry", args.entry,
        "--timeout", str(args.timeout),
    ]
    if args.reader is not None:
        runner_options.extend(("--reader", str(args.reader.resolve(strict=True))))
    if args.seed is not None:
        runner_options.extend(("--seed", str(args.seed)))
    if args.or_k is not None:
        runner_options.extend(("--or-k", args.or_k))
    schedule = {
        "schema_version": 1,
        "experiment": "AA" if args.candidate is None else "AB",
        "settings": settings,
        "binary_sha256": binary_hashes,
        "warmup_order": initial_order,
        "orders": orders,
        "runner_sha256": sha256(RUNNER),
    }
    write_json(root / "schedule.json", schedule)

    def run(side, directory):
        command = [
            sys.executable, str(RUNNER), args.case, str(root / directory),
            "--binary", str(binaries[side]), *runner_options,
        ]
        result_path = root / directory / "result.json"
        before = loadavg()
        subprocess.run(command, check=True)
        after = loadavg()
        result = router_result(result_path)
        if result["binary_sha256"] != binary_hashes[side]:
            raise ValueError(f"{result_path}: binary changed during batch")
        return {
            "side": side,
            "result": str(result_path.relative_to(root)),
            "result_sha256": sha256(result_path),
            "loadavg_before": before,
            "loadavg_after": after,
        }

    warmups = [run(side, f"warmup-{side}") for side in initial_order]
    pairs = []
    for index, order in enumerate(orders, start=1):
        pairs.append([run(side, f"pair-{index:02d}-{side}") for side in order])
    batch = root / "batch.json"
    write_json(batch, schedule | {"warmups": warmups, "pairs": pairs})
    print(batch)


def router_result(path):
    result = read_json(path)
    if result["status"] != "routed":
        raise ValueError(f"{path}: router did not complete")
    for field in PERFORMANCE_FIELDS:
        if type(result[field]) is not int or result[field] <= 0:
            raise ValueError(f"{path}: invalid {field}")
    return result


def read_batch(path, experiment):
    batch = read_json(path)
    if batch["schema_version"] != 1 or batch["experiment"] != experiment:
        raise ValueError(f"{path}: expected {experiment} batch schema 1")
    binaries = batch["binary_sha256"]
    if set(binaries) != {"A", "B"} or (experiment == "AA" and binaries["A"] != binaries["B"]):
        raise ValueError(f"{path}: inconsistent binary identities")
    orders = batch["orders"]
    if len(orders) < 2 or orders[0] not in {"AB", "BA"}:
        raise ValueError(f"{path}: missing alternating AB/BA schedule")
    start = orders[0]
    if any(order != (start[::-1] if i % 2 else start) for i, order in enumerate(orders)):
        raise ValueError(f"{path}: missing alternating AB/BA schedule")
    if len(orders) != len(batch["pairs"]) or batch["warmup_order"] != orders[0]:
        raise ValueError(f"{path}: incomplete measurements")

    used_paths = set()
    run_context = None

    def load_runs(runs, order):
        nonlocal run_context
        if "".join(run["side"] for run in runs) != order:
            raise ValueError(f"{path}: collected measurements in the wrong order")
        by_side = {}
        for run in runs:
            raw = (path.parent / run["result"]).resolve(strict=True)
            if raw in used_paths or not raw.is_relative_to(path.parent.resolve()):
                raise ValueError(f"{raw}: reused or outside batch directory")
            used_paths.add(raw)
            if sha256(raw) != run["result_sha256"]:
                raise ValueError(f"{raw}: result changed after measurement")
            result = router_result(raw)
            side = run["side"]
            if result["binary_sha256"] != binaries[side]:
                raise ValueError(f"{raw}: binary does not match schedule")
            context = {key: result[key] for key in (
                "comparison_key", "reader_sha256", "affinity", "entry", "environment",
            )}
            cpus = sorted(int(cpu) for cpu in batch["settings"]["topology"])
            if result["affinity"] != cpus:
                raise ValueError(f"{raw}: router affinity differs from schedule")
            if run_context is None:
                run_context = context
            if context != run_context:
                raise ValueError(f"{raw}: run context changed during measurement")
            by_side[side] = {"result": str(raw), **{k: result[k] for k in PERFORMANCE_FIELDS}}
        return by_side

    load_runs(batch["warmups"], batch["warmup_order"])
    pairs = [
        {"order": order, **load_runs(runs, order)}
        for order, runs in zip(orders, batch["pairs"])
    ]
    signature = {
        **run_context,
        "machine": batch["settings"],
        "runner_sha256": batch["runner_sha256"],
        "reference_sha256": binaries["A"],
    }
    return signature, binaries["B"], pairs


def ratios(pairs, field):
    return [Fraction(pair["B"][field], pair["A"][field]) for pair in pairs]


def ratio_statistics(values):
    return {
        "min": float(min(values)),
        "median": float(median(values)),
        "max": float(max(values)),
    }


def assess_field(noise, measurements, field):
    aa = ratios(noise, field)
    ab = ratios(measurements, field)
    by_order = {
        order: ratios([p for p in measurements if p["order"] == order], field)
        for order in ("AB", "BA")
    }
    aa_radius = max(abs(value - 1) for value in aa)
    difference = median(ab) - 1
    order_medians = [median(values) for values in by_order.values()]
    flips = min(order_medians) <= 1 < max(order_medians)
    if abs(difference) <= aa_radius and flips:
        verdict = "unverified"
    else:
        verdict = "failed" if difference > 0 else "passed"
    return {
        "verdict": verdict,
        "aa": ratio_statistics(aa),
        "candidate": ratio_statistics(ab),
        "candidate_by_order": {order: ratio_statistics(values)
                               for order, values in by_order.items()},
        "median_ratio_exact": str(median(ab)),
    }


def performance_report(args):
    signature, _, noise_pairs = read_batch(args.noise, "AA")
    main_batches = [read_batch(path, "AB") for path in args.batch]
    if any(sig != signature for sig, _, _ in main_batches):
        raise ValueError("performance and noise batches have different comparison environments")
    environments = [{
        "context": signature,
        "noise_batch": str(args.noise.resolve()),
        "candidate_batches": [str(path.resolve()) for path in args.batch],
    }]

    def portable_context(context):
        return {key: value for key, value in context.items() if key not in {"machine", "affinity"}}

    # Each noise batch must qualify on its own before pooling replications.
    batch_counts = [(args.noise, len(noise_pairs))]
    batch_counts.extend((path, len(pairs)) for path, (_, _, pairs) in zip(args.batch, main_batches))
    batches = list(main_batches)
    for aa_path, ab_path in args.replicate or ():
        repeat_signature, _, repeat_noise = read_batch(aa_path, "AA")
        repeat = read_batch(ab_path, "AB")
        if repeat[0] != repeat_signature:
            raise ValueError("replication lacks matched A/A noise")
        if portable_context(repeat_signature) != portable_context(signature):
            raise ValueError("replication changed build, inputs, tools or routing settings")
        batch_counts.extend(((aa_path, len(repeat_noise)), (ab_path, len(repeat[2]))))
        noise_pairs.extend(repeat_noise)
        batches.append(repeat)
        environments.append({
            "context": repeat_signature,
            "noise_batch": str(aa_path.resolve()),
            "candidate_batches": [str(ab_path.resolve())],
        })

    candidates = {candidate for _, candidate, _ in batches}
    if len(candidates) != 1:
        raise ValueError("candidate changed across performance batches")
    pairs = [pair for _, _, batch_pairs in batches for pair in batch_pairs]
    raw_paths = [pair[side]["result"] for pair in pairs + noise_pairs for side in ("A", "B")]
    if len(raw_paths) != len(set(raw_paths)):
        raise ValueError("a measured run was reused across batches")
    fields = {field: assess_field(noise_pairs, pairs, field) for field in PERFORMANCE_FIELDS}
    statuses = {details["verdict"] for details in fields.values()}
    insufficient = {str(path.resolve()): count for path, count in batch_counts
                    if count < args.minimum_pairs}
    if insufficient:
        statuses.add("unverified")
    verdict = overall_verdict(statuses)
    return {
        **portable_context(signature),
        "candidate_sha256": candidates.pop(),
        "minimum_pairs_per_batch": args.minimum_pairs,
        **({"insufficient_batches": insufficient} if insufficient else {}),
        "verdict": verdict,
        "metrics": fields,
        "environments": environments,
        "noise_pairs": noise_pairs,
        "candidate_pairs": pairs,
    }


def overall_verdict(statuses):
    if "failed" in statuses:
        return "failed"
    if "unverified" in statuses:
        return "unverified"
    return "passed"


def metric_numbers(values):
    if any(not isinstance(value, str) for value in values.values()):
        raise ValueError("score metrics must be exact decimal strings")
    parsed = {key: Decimal(value) for key, value in values.items()}
    if any(not value.is_finite() or value < 0 for value in parsed.values()):
        raise ValueError("score metrics must be finite and nonnegative")
    return parsed


def scored_result(run_path, score_path):
    run = router_result(run_path)
    from ispd_score import load_score

    score_path = Path(score_path)
    if score_path.name != "score.json":
        raise ValueError(f"{score_path}: expected score.json")
    score = load_score(score_path.parent)
    if score["schema_version"] != 1 or score["year"] not in (2018, 2019):
        raise ValueError(f"{score_path}: unsupported score schema")
    if score["inputs"]["routed"] != run["output_sha256"]:
        raise ValueError(f"{score_path}: score belongs to a different routed DEF")
    if sha256(Path(run_path).parent / "routed.def") != run["output_sha256"]:
        raise ValueError(f"{run_path}: routed DEF changed after routing")
    inputs = {role: score["inputs"][role] for role in ("lef", "def", "guide")}
    if inputs != run["comparison_key"]["inputs"] or score["year"] != run["comparison_key"]["year"]:
        raise ValueError(f"{score_path}: score used the wrong input or annual evaluator")
    metrics = metric_numbers(score["metrics"])
    metrics.update(metric_numbers({
        f"penalty.{name}": component["penalty"]
        for name, component in score["components"].items()
    }))
    diagnostics = {
        f"{section}.{category}": value
        for section in ("drc", "connectivity")
        for category, value in metric_numbers(score["diagnostics"][section]).items()
    }
    signature = {
        "comparison_key": run["comparison_key"],
        "year": score["year"],
        "evaluator": score["evaluator"],
        "inputs": inputs,
    }
    return signature, run["binary_sha256"], metrics, diagnostics


def quality_report(args):
    sides = [
        [scored_result(run, report) for run, report in side]
        for side in (args.reference, args.candidate)
    ]
    signature, reference_binary, reference_metrics, _ = sides[0][0]
    candidate_binary = sides[1][0][1]
    keys = reference_metrics.keys()
    if len(sides[0]) != len(sides[1]):
        raise ValueError("quality sides must have equal repetition counts")
    for runs in (args.reference, args.candidate):
        for index in (0, 1):
            paths = [Path(record[index]).resolve() for record in runs]
            if len(paths) != len(set(paths)):
                raise ValueError("quality evidence repeats a run")
    for binary, side in zip((reference_binary, candidate_binary), sides):
        if any(sig != signature or identity != binary or metrics.keys() != keys
               for sig, identity, metrics, _ in side):
            raise ValueError("quality evidence has incompatible settings, binaries, or metrics")
    diagnostic_keys = {key for side in sides for _, _, _, items in side for key in items}
    records = {}
    for key in sorted(set(keys) | diagnostic_keys):
        aa, bb = [[Fraction(metrics.get(key, diagnostics.get(key, 0)))
                   for _, _, metrics, diagnostics in side] for side in sides]
        delta_median = median(bb) - median(aa)
        delta_max = max(bb) - max(aa)
        records[key] = {
            "verdict": "failed" if max(delta_median, delta_max) > 0 else "passed",
            "delta_median": str(delta_median),
            "delta_max": str(delta_max),
        }
    return {
        **signature, "metrics": records,
        "reference_binary_sha256": reference_binary,
        "candidate_binary_sha256": candidate_binary,
        "verdict": overall_verdict({row["verdict"] for row in records.values()}),
        "reference_evidence": [[str(Path(path).resolve()) for path in pair]
                               for pair in args.reference],
        "candidate_evidence": [[str(Path(path).resolve()) for path in pair]
                               for pair in args.candidate],
    }


def geometry_records(reader, source, directory, name):
    listing = directory / f"{name}.txt"
    with listing.open("xb") as output, (directory / f"{name}.log").open("xb") as log:
        subprocess.run([reader, source], stdout=output, stderr=log, check=True)
    records = {}
    with listing.open("rb") as stream:
        for row in stream:
            key, payload = row.rstrip(b"\n").split(b"\t", maxsplit=1)
            if key in records:
                raise ValueError(f"{source}: duplicate {key!r}")
            records[key] = hashlib.sha256(payload).digest()
    if b'DBU_PER_MICRON ""' not in records:
        raise ValueError(f"{source}: missing DEF unit declaration")
    return records


def changes(reference, candidate):
    return [key.decode("utf-8", errors="backslashreplace")
            for key in sorted(reference.keys() | candidate.keys())
            if reference.get(key) != candidate.get(key)]


def geometry_report(args):
    reader = args.normalizer.resolve(strict=True)
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    sources = {"reference": args.reference, "candidate": args.candidate}
    if args.original is not None:
        sources["original"] = args.original
    records = {
        role: geometry_records(reader, source.resolve(strict=True), directory, role)
        for role, source in sources.items()
    }
    geometry_delta = changes(records["reference"], records["candidate"])
    structure_delta = {}
    if "original" in records:
        original = {key: value for key, value in records["original"].items()
                    if not key.startswith(b"ROUTED ")}
        for role in ("reference", "candidate"):
            # A routed DEF may add generated vias. Every incoming via definition
            # remains part of the preserved design inventory.
            structure = {
                key: value for key, value in records[role].items()
                if not key.startswith(b"ROUTED ")
                and (not key.startswith(b"VIA ") or key in original)
            }
            structure_delta[role] = changes(original, structure)
    verdict = "passed" if not geometry_delta and not any(structure_delta.values()) else "failed"
    return {
        "verdict": verdict,
        "normalizer_sha256": sha256(reader),
        "files": {name: {"path": str(path.resolve()), "sha256": sha256(path)}
                  for name, path in sources.items()},
        "changed_records": geometry_delta,
        "input_inventory_changes": structure_delta,
        "input_inventory_verdict": (
            ("failed" if any(structure_delta.values()) else "passed")
            if structure_delta else "unverified"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)

    batch = modes.add_parser("measure", help="warm up and measure one configuration")
    batch.add_argument("case")
    batch.add_argument("directory", type=Path)
    batch.add_argument("--reference", required=True, type=Path)
    batch.add_argument("--candidate", type=Path, help="omit to measure A/A noise")
    batch.add_argument("--reader", type=Path)
    batch.add_argument("--cpus", required=True, type=cpu_list)
    batch.add_argument("--threads", required=True, type=positive_int)
    batch.add_argument("--mode", choices=("guided", "unguided"), required=True)
    batch.add_argument("--entry", choices=("cli", "params"), default="cli")
    batch.add_argument("--seed", type=int)
    batch.add_argument("--or-k")
    batch.add_argument("--timeout", required=True, type=positive_int)
    batch.add_argument("--pairs", required=True, type=positive_int)
    batch.add_argument("--start-order", choices=("AB", "BA"), default="AB")

    performance = modes.add_parser("performance", help="verify A/A and A/B timing and RSS")
    performance.add_argument("--noise", required=True, type=Path)
    performance.add_argument("--batch", required=True, type=Path, action="append")
    performance.add_argument("--replicate", nargs=2, type=Path, action="append",
                             metavar=("NOISE_BATCH", "CANDIDATE_BATCH"))
    performance.add_argument("--output", required=True, type=Path)
    performance.add_argument("--minimum-pairs", type=positive_int, default=3)

    quality = modes.add_parser("quality", help="compare annual score metrics for one seed")
    for side in ("reference", "candidate"):
        quality.add_argument(f"--{side}", nargs=2, action="append", required=True,
                             metavar=("RUN_JSON", "SCORE_JSON"))
    quality.add_argument("--output", required=True, type=Path)

    geometry = modes.add_parser("geometry", help="compare canonical DEF routing and inventory")
    geometry.add_argument("reference", type=Path)
    geometry.add_argument("candidate", type=Path)
    geometry.add_argument("directory", type=Path)
    geometry.add_argument("--original", type=Path, help="inventory source DEF")
    geometry.add_argument("--normalizer", required=True, type=Path)

    args = parser.parse_args()
    try:
        if args.command == "measure":
            if args.pairs < 2:
                raise ValueError("at least two pairs are needed to exercise both run orders")
            collect(args)
            return 0
        if args.command == "geometry":
            report = geometry_report(args)
            output = args.directory / "geometry.json"
        else:
            report = performance_report(args) if args.command == "performance" else quality_report(args)
            output = args.output
        write_json(output, report)
        print(report["verdict"])
        return {"passed": 0, "failed": 1, "unverified": 2}[report["verdict"]]
    except (ValueError, OSError, KeyError, TypeError, InvalidOperation, subprocess.SubprocessError) as exc:
        print(f"ispd_compare: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
