"""Exercise evidence anchoring and one genuinely different fallback via."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ispd_effective_vias import run
from ispd_compare import geometry_report


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    path.write_text(text)
    return path


def main(root, normalizer):
    binaries = {"reference": "a" * 64, "candidate": "b" * 64}
    configurations = root / "configurations"
    report_directory = configurations / "fixture" / "original-geometry"
    report_directory.mkdir(parents=True)
    header = ('VERSION 5.8 ;\nDIVIDERCHAR "/" ;\nBUSBITCHARS "[]" ;\n'
              'DESIGN fixture ;\nUNITS DISTANCE MICRONS 1000 ;\n')
    nets = 'NETS 1 ;\n- signal + ROUTED M1 ( 0 0 ) ( 1000 0 ) ;\nEND NETS\nEND DESIGN\n'
    lef = """UNITS
DATABASE MICRONS 1000 ;
END UNITS
VIA V DEFAULT
 LAYER M1 ; RECT -1 -1 1 1 ;
 LAYER C1 ; RECT MASK 2 -0.5 -0.5 0.5 0.5 ;
 LAYER M2 ; POLYGON -1 -1 -1 1 1 1 1 -1 ;
END V
"""
    redundant_via = """VIAS 1 ;
- V
 + RECT M1 ( -1000 -1000 ) ( 1000 1000 )
 + RECT C1 + MASK 2 ( -500 -500 ) ( 500 500 )
 + POLYGON M2 ( 1000 -1000 ) ( 1000 1000 ) ( -1000 1000 ) ( -1000 -1000 )
 ;
END VIAS
"""
    saved = {}
    for side, binary in binaries.items():
        cwd = root / side
        cwd.mkdir()
        source = write(cwd / "input.def", header + nets)
        write(cwd / "input.lef", lef)
        write(cwd / "input.guide", "")
        output = write(cwd / "routed.def", header + (redundant_via if side == "reference" else "") + nets)
        key = {"inputs": {key: sha(cwd / f"input.{key}") for key in ("lef", "def", "guide")}}
        evidence = {"binary_sha256": binary, "comparison_key": key, "status": "routed", "output_sha256": sha(output)}
        write(cwd / "result.json", json.dumps(evidence))
        saved[side] = output, evidence
    report = geometry_report(SimpleNamespace(
        reference=saved["reference"][0], candidate=saved["candidate"][0],
        original=source, normalizer=normalizer, directory=root/"initial-comparison"))
    report_path = write(report_directory / "geometry.json", json.dumps(report))

    def check(name, status, expected):
        output = root / f"{name}.json"
        assert run(SimpleNamespace(root=configurations, output=output, binaries=binaries,
                                   normalizer=normalizer)) == status
        row, = json.loads(output.read_text())["rows"]
        assert row["effective_geometry"] == expected and row["strict_verdict"] == "failed"

    check("equivalent", 0, "equal")
    output, evidence = saved["reference"]
    write(output, output.read_text().replace("( 500 500 )", "( 501 500 )"))
    check("modified-artifact", 2, "unverified")
    evidence["output_sha256"] = sha(output)
    write(output.with_name("result.json"), json.dumps(evidence))
    report["files"]["reference"]["sha256"] = sha(output)
    write(report_path, json.dumps(report))
    check("geometry-difference", 1, "different")
    write(output, output.read_text().replace("( 1000 0 )", "( 1001 0 )"))
    evidence["output_sha256"] = sha(output)
    write(output.with_name("result.json"), json.dumps(evidence))
    report["files"]["reference"]["sha256"] = sha(output)
    write(report_path, json.dumps(report))
    check("omitted-route-change", 2, "unverified")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve(strict=True))
