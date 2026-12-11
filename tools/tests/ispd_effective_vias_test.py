"""Exercise evidence anchoring and one genuinely different fallback via."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ispd_effective_vias import run


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    path.write_text(text)
    return path


def main(root):
    binaries = {"reference": "a" * 64, "candidate": "b" * 64}
    configurations = root / "configurations"
    report_directory = configurations / "fixture" / "original-geometry"
    report_directory.mkdir(parents=True)
    report = {"verdict": "failed", "input_inventory_verdict": "passed",
              "changed_records": ['VIA "V"'], "files": {}}
    header = "UNITS DISTANCE MICRONS 10 ;\n"
    lef = """UNITS
DATABASE MICRONS 10 ;
END UNITS
VIA V DEFAULT
 LAYER M1 ; RECT -1 -1 1 1 ;
 LAYER C1 ; RECT MASK 2 -0.5 -0.5 0.5 0.5 ;
 LAYER M2 ; POLYGON -1 -1 -1 1 1 1 1 -1 ;
END V
"""
    redundant_via = """VIAS 1 ;
- V
 + RECT M1 ( -10 -10 ) ( 10 10 )
 + RECT C1 MASK 2 ( -5 -5 ) ( 5 5 )
 + POLYGON M2 ( 10 -10 ) ( 10 10 ) ( -10 10 ) ( -10 -10 )
 ;
END VIAS
"""
    saved = {}
    for side, binary in binaries.items():
        cwd = root / side
        cwd.mkdir()
        source = write(cwd / "input.def", header + "END DESIGN\n")
        write(cwd / "input.lef", lef)
        write(cwd / "input.guide", "")
        output = write(cwd / "routed.def", header + (redundant_via if side == "reference" else "") + "END DESIGN\n")
        key = {"inputs": {key: sha(cwd / f"input.{key}") for key in ("lef", "def", "guide")}}
        evidence = {"binary_sha256": binary, "comparison_key": key, "status": "routed", "output_sha256": sha(output)}
        write(cwd / "result.json", json.dumps(evidence))
        report["files"][side] = {"path": str(output), "sha256": sha(output)}
        saved[side] = output, evidence
    report["files"]["original"] = {"path": str(source), "sha256": sha(source)}
    report_path = write(report_directory / "geometry.json", json.dumps(report))

    def check(name, status, expected):
        output = root / f"{name}.json"
        assert run(SimpleNamespace(root=configurations, output=output, binaries=binaries)) == status
        row, = json.loads(output.read_text())["rows"]
        assert row["effective_geometry"] == expected and row["strict_verdict"] == "failed"

    check("equivalent", 0, "equal")
    output, evidence = saved["reference"]
    write(output, output.read_text().replace("( 5 5 )", "( 6 5 )"))
    check("modified-artifact", 2, "unverified")
    evidence["output_sha256"] = sha(output)
    write(output.with_name("result.json"), json.dumps(evidence))
    report["files"]["reference"]["sha256"] = sha(output)
    write(report_path, json.dumps(report))
    check("geometry-difference", 1, "different")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp))
