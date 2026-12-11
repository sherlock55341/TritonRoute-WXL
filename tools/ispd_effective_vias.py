"""Resolve removed, explicit DEF via declarations against the shared input LEF."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ispd_compare import geometry_report
from ispd_inputs import hash_file


NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
INTEGER = re.compile(r"[+-]?[0-9]+\Z")


class Unsupported(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Unsupported(message)


def read_json(path):
    return json.loads(path.read_text())


def lef_document(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"{path}: SHA-256 differs from retained evidence")
    # The supported declarations use unquoted identifiers. Retain inline text
    # so unfamiliar tokens inside audited via declarations fail closed.
    return re.sub(r"(?m)^[ \t]*#[^\n]*$", "", data.decode())


def def_declarations(path, expected):
    # Hash every byte, but retain only the units and explicit VIAS section.
    # The strict normalizer already compared all net and connection records.
    checksum = hashlib.sha256()
    retained = []
    in_vias = False
    with path.open("rb") as source:
        for line in source:
            checksum.update(line)
            token = line.lstrip()
            if token.startswith(b"#"):
                continue
            if token.startswith(b"VIAS") and re.match(rb"VIAS\b", token):
                in_vias = True
            end_vias = token.startswith(b"END") and re.match(rb"END[ \t]+VIAS\b", token)
            if in_vias or end_vias or token.startswith(b"UNITS"):
                retained.append(line)
            if end_vias:
                in_vias = False
    require(checksum.hexdigest() == expected, f"{path}: SHA-256 differs from retained evidence")
    return b"".join(retained).decode()


def unique_capture(pattern, text, setting):
    matches = re.findall(pattern, text, re.M)
    require(len(matches) == 1, f"expected exactly one {setting} declaration")
    return matches[0]


def tokens(text):
    return re.findall(r"[^\s();]+|[();]", text)


def integer(token):
    require(INTEGER.fullmatch(token), f"unsupported integer coordinate {token!r}")
    return int(token)


def micron_to_dbu(token, dbu):
    require(DECIMAL.fullmatch(token), f"unsupported LEF coordinate {token!r}")
    # Decimal.as_integer_ratio avoids context rounding before the DBU check.
    num, den = Decimal(token).as_integer_ratio()
    require(num * dbu % den == 0, f"non-integral coordinate {token} at {dbu} DBU/micron")
    return num * dbu // den


def canonical_polygon(points):
    if points[0] == points[-1]:
        points = points[:-1]
    require(len(points) >= 3 and len(set(points)) == len(points), "unsupported polygon path")
    area = sum(x1 * y2 - y1 * x2 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
    require(area != 0, "degenerate polygon")
    start = min(range(len(points)), key=points.__getitem__)
    ordered = points[start:] + points[:start]
    return min(ordered, ordered[:1] + ordered[:0:-1])


def shape(kind, layer, mask, coords):
    require(NAME.fullmatch(layer), f"unsupported layer name {layer!r}")
    require(mask >= 0, f"unsupported mask {mask}")
    if kind == "RECT":
        require(len(coords) == 4, "rectangle must have four coordinates")
        xl, yl, xh, yh = coords
        require(xl < xh and yl < yh, "unsupported reversed or degenerate rectangle")
        payload = tuple(coords)
    elif kind == "POLYGON":
        require(len(coords) >= 6 and len(coords) % 2 == 0, "polygon point count is invalid")
        points = tuple(zip(coords[::2], coords[1::2]))
        payload = canonical_polygon(points)
    else:
        raise Unsupported(f"unsupported via shape or property {kind}")
    return kind, layer, mask, payload


def mask_and_coordinates(words):
    if words and words[0] == "MASK":
        require(len(words) >= 2, "mask value missing")
        return integer(words[1]), words[2:]
    return 0, words


def via_sections(def_text):
    headers = list(re.finditer(r"(?m)^[ \t]*VIAS[ \t]+([0-9]+)[ \t]*;[ \t]*$", def_text))
    tails = list(re.finditer(r"(?m)^[ \t]*END[ \t]+VIAS[ \t]*$", def_text))
    require(len(headers) == len(tails) and len(headers) <= 1, "ambiguous DEF VIAS section")
    require(len(re.findall(r"(?m)^[ \t]*VIAS\b", def_text)) == len(headers), "unsupported DEF VIAS header")
    if not headers:
        return {}
    require(headers[0].end() <= tails[0].start(), "invalid DEF VIAS section order")
    body = def_text[headers[0].end():tails[0].start()]
    matches = list(re.finditer(r"(?m)^[ \t]*-[ \t]+([^\s;]+)", body))
    require(len(matches) == int(headers[0][1]), "DEF VIA count mismatch")
    require(not matches or not body[:matches[0].start()].strip(), "unexpected text before first via")
    entries = {}
    for start, end in zip(matches, [*matches[1:], None]):
        key = start[1]
        require(key not in entries, f"duplicate DEF via {key}")
        entries[key] = body[start.end():end.start() if end else len(body)]
    return entries


def parse_def_shapes(body):
    words = tokens(body)
    require(words and words[-1] == ";" and words.count(";") == 1, "DEF via missing final semicolon")
    # A DEF shape can carry a nested "+ MASK n" clause.
    clauses = re.split(r"(?<!\S)\+(?=\s)(?!\s+MASK\b)", body.rsplit(";", 1)[0])
    require(not clauses[0].strip(), "expected a DEF via clause")
    result = []
    for clause in clauses[1:]:
        words = tokens(clause)
        require(len(words) >= 3, "truncated DEF via clause")
        kind, layer = words[:2]
        arguments = words[2:]
        if arguments[:2] == ["+", "MASK"]:
            arguments = arguments[1:]
        mask, points = mask_and_coordinates(arguments)
        require(len(points) % 4 == 0, "unsupported DEF point syntax")
        coords = []
        for i in range(0, len(points), 4):
            require(points[i] == "(" and points[i+3] == ")", "expected explicit DEF (x y) points")
            coords.extend((integer(points[i+1]), integer(points[i+2])))
        result.append(shape(kind, layer, mask, coords))
    return checked_shapes(result)


def checked_shapes(shapes):
    require(len({item[1] for item in shapes}) == 3, "expected a three-layer via with explicit shapes")
    return sorted(shapes)


def lef_entry(lef, via):
    require(NAME.fullmatch(via), f"unsupported via name {via!r}")
    # VIARULE may refer to an existing via with a semicolon. Ignore those
    # references, never a second definition or a case-folded name match.
    header = rf"(?mi)^[ \t]*VIA[ \t]+({re.escape(via)})(?=[ \t\r\n]|$)([^\n]*)$"
    matches = [m for m in re.finditer(header, lef) if m[2].strip() != ";"]
    require(len(matches) == 1 and matches[0][1] == via, f"missing or ambiguous LEF via {via}")
    default = matches[0][2].strip()
    require(default in ("", "DEFAULT"), f"{via}: unsupported LEF via attribute {default!r}")
    tail = re.search(rf"(?m)^[ \t]*END[ \t]+{re.escape(via)}[ \t]*$", lef[matches[0].end():])
    require(tail, f"{via}: LEF via end marker missing")
    return lef[matches[0].end():matches[0].end()+tail.start()], default == "DEFAULT"


def parse_lef_shapes(body, dbu):
    clauses = body.split(";")
    require(not clauses.pop().strip(), "unterminated LEF via statement")
    layer = None
    layers = set()
    shapes = []
    for clause in clauses:
        words = tokens(clause)
        require(words, "empty LEF via statement")
        kind, *args = words
        if kind == "LAYER":
            require(len(args) == 1 and NAME.fullmatch(args[0]), "unsupported LEF via layer declaration")
            layer, = args
            require(layer not in layers, f"duplicate LEF via layer {layer}")
            layers.add(layer)
            continue
        require(kind in ("RECT", "POLYGON"), f"unsupported LEF via shape or property {kind}")
        require(layer is not None, "LEF via geometry without a layer")
        mask, coords = mask_and_coordinates(args)
        if "(" in coords:
            require(len(coords) % 4 == 0 and all(coords[i:i+1] == ["("] and coords[i+3:i+4] == [")"]
                                                   for i in range(0, len(coords), 4)),
                    "unsupported LEF point syntax")
            coords = [value for value in coords if value not in ("(", ")")]
        shapes.append(shape(kind, layer, mask, [micron_to_dbu(n, dbu) for n in coords]))
    require(layers == {item[1] for item in shapes}, "LEF via layer has no geometry")
    return checked_shapes(shapes)


def def_units(text):
    return int(unique_capture(r"^[ \t]*UNITS[ \t]+DISTANCE[ \t]+MICRONS[ \t]+([0-9]+)[ \t]*;[ \t]*$",
                              text, "DEF DBU"))


def lef_units(text):
    return int(unique_capture(r"^[ \t]*DATABASE[ \t]+MICRONS[ \t]+([0-9]+)[ \t]*;[ \t]*$",
                              text, "LEF DBU"))


def changed_names(report):
    names = []
    for key in report["changed_records"]:
        match = re.fullmatch(r'VIA "([A-Za-z_][A-Za-z0-9_]*)"', key)
        require(match, f"strict comparison also changed a non-via record: {key}")
        names.append(match[1])
    require(len(set(names)) == len(names), "strict report repeated a via record")
    return names


def anchored_document(artifact, side, binaries):
    path = Path(artifact["path"])
    run = read_json(path.parent / "result.json")
    require(run["status"] == "routed", f"{path}: router did not complete")
    require(run["binary_sha256"] == binaries[side], f"{path}: wrong router binary")
    require(run["output_sha256"] == artifact["sha256"], f"{path}: strict report names a different output")
    key = run["comparison_key"]
    source_def = path.parent / "input.def"
    source_lef = path.parent / "input.lef"
    source_guide = path.parent / "input.guide"
    require(hash_file(source_guide) == key["inputs"]["guide"], f"{source_guide}: guide digest mismatch")
    return (
        key,
        def_declarations(path, artifact["sha256"]),
        def_declarations(source_def, key["inputs"]["def"]),
        lef_document(source_lef, key["inputs"]["lef"]),
        source_lef,
    )


def audit_case(report, names, binaries, row):
    require(report["input_inventory_verdict"] == "passed", "strict input inventory check failed")
    expected_verdict = "failed" if names else "passed"
    require(report["verdict"] == expected_verdict, "strict report disagrees with its changed record list")
    ref_key, ref_out, ref_input, ref_lef, _ = anchored_document(report["files"]["reference"], "reference", binaries)
    cand_key, cand_out, cand_input, cand_lef, lef_path = anchored_document(report["files"]["candidate"], "candidate", binaries)
    require(ref_key == cand_key and ref_lef == cand_lef and ref_input == cand_input,
            "retained runs do not share inputs and configuration")
    row["comparison_key"] = cand_key
    row["lef"] = {"path": str(lef_path), "sha256": cand_key["inputs"]["lef"]}
    require(report["files"]["original"]["sha256"] == cand_key["inputs"]["def"],
            "strict original inventory has different input DEF")
    dbu = lef_units(cand_lef)
    require(dbu > 0 and {def_units(text) for text in (ref_out, cand_out, cand_input)} == {dbu},
            "LEF and DEF use different or invalid database units")
    require(not re.search(r"(?mi)^[ \t]*NAMESCASESENSITIVE[ \t]+OFF\b", cand_lef),
            "case-insensitive LEF naming is not covered")
    row["dbu_per_micron"] = dbu
    original_vias = via_sections(cand_input)
    ref_vias = via_sections(ref_out)
    cand_vias = via_sections(cand_out)
    require(set(ref_vias) - set(cand_vias) == set(names) and not (set(cand_vias) - set(ref_vias)),
            "raw via names disagree with stated removals")
    for via in names:
        record = {"name": via, "effective_geometry": "unverified"}
        row["vias"].append(record)
        try:
            require(via not in original_vias, "candidate dropped a via explicit in the original design")
            body, default = lef_entry(cand_lef, via)
            lef_shapes = parse_lef_shapes(body, dbu)
            def_shapes = parse_def_shapes(ref_vias[via])
            record.update(
                lef_shapes=lef_shapes,
                reference_def_shapes=def_shapes,
                lef_default_selection_hint=default,
                effective_geometry="equal" if lef_shapes == def_shapes else "different",
            )
        except (Unsupported, InvalidOperation) as error:
            record["reason"] = str(error)


def verify_strict_report(report, normalizer, scratch):
    require(report["normalizer_sha256"] == hash_file(normalizer), "different DEF normalizer")
    files = report["files"]
    with TemporaryDirectory(dir=scratch) as work:
        replay = geometry_report(SimpleNamespace(
            reference=Path(files["reference"]["path"]), candidate=Path(files["candidate"]["path"]),
            original=Path(files["original"]["path"]), normalizer=normalizer,
            directory=Path(work) / "geometry",
        ))
    for field in replay:
        require(report[field] == replay[field], f"strict report differs from replay: {field}")


def run(args):
    reports = sorted(args.root.glob("*/original-geometry/geometry.json"))
    require(reports, "no original geometry reports found")
    rows = []
    for path in reports:
        row = {"configuration": path.parents[1].name, "strict_report": str(path),
               "strict_verdict": "unverified", "effective_geometry": "unverified", "vias": []}
        rows.append(row)
        try:
            report = read_json(path)
            row["strict_verdict"] = report["verdict"]
            verify_strict_report(report, args.normalizer, args.output.parent)
            names = changed_names(report)
            row["strict_via_delta_count"] = len(names)
            audit_case(report, names, args.binaries, row)
            results = {record["effective_geometry"] for record in row["vias"]}
            if "different" in results:
                row["effective_geometry"] = "different"
            elif "unverified" not in results:
                row["effective_geometry"] = "equal"
        except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError,
                InvalidOperation) as error:
            row["reason"] = str(error)
    result = {
        "strict_verdicts": Counter(row["strict_verdict"] for row in rows),
        "effective_geometry_verdicts": Counter(row["effective_geometry"] for row in rows),
        "via_record_verdicts": Counter(record["effective_geometry"]
                                       for row in rows for record in row["vias"]),
        "binaries": args.binaries,
        "rows": rows,
    }
    with args.output.open("x") as fout:
        json.dump(result, fout, indent=2, sort_keys=True)
        fout.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    if "different" in result["effective_geometry_verdicts"]:
        return 1
    return 2 if "unverified" in result["effective_geometry_verdicts"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-binary", type=Path, required=True)
    parser.add_argument("--candidate-binary", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True,
                        help="DEF normalizer used to generate the strict reports")
    args = parser.parse_args()
    try:
        args.binaries = {
            "reference": hash_file(args.reference_binary),
            "candidate": hash_file(args.candidate_binary),
        }
        status = run(args)
    except (Unsupported, OSError) as error:
        parser.exit(2, f"{error}\n")
    raise SystemExit(status)
