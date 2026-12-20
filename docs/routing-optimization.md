# Routing optimization pass on 2a84b13

## Implementation

The working-tree Release binary has SHA-256
`e1bf17a7c23ceea31d3b8edc15fbeff0bc280c86683f54c506ffe8dbb14557ec`.
The eight source patches, test patch and runner patch are stored separately under
`build/full-pass/patches/`. Each was checked with `git apply --reverse --check`.
Their checksums are in `build/full-pass/patches.sha256`. Reverse a subsystem patch
to restore that part of the implementation. No router setting or iteration limit
changed. The driver uses the same executable interface on both sides.

| Patch | Production behavior preserved | Regression to watch for |
|---|---|---|
| db | Block bounds include boundaries, instance bounds and pin figures. Only edge cells need the die bounds. | A one-cell grid needs both ends clipped. Out-of-range centers extrapolate while boxes clamp. |
| io | Parser accumulates demand in net and guide order without materializing a design-wide pointer vector. | Count local guides, via transitions and through demand exactly once. |
| pa | Both pin orders use one search loop. Release forward search buffers before allocating reverse buffers. | Collect every valid pattern and retry in reverse only if none succeeded. |
| rp | Four rule-table builders use the same adjacent via lookup. Technology owns both vias. | At the first or last layer the absent neighbor must be null. |
| ta | Merge each layer's track coordinates and release its temporary set before moving on. | Duplicates collapse, the high edge is excluded and no tracks survive a direction change. |
| gr | Read block-owned grid patterns and drop unused pointers into a local vector. | Both grid axes must exist before worker initialization. |
| dr | Borrow stable grid patterns during initial routing, boundary pin merging and repair. | Clip boundary pins and preserve the worker iteration order. |
| gc | Fetch line-end constraints once per routing layer. Both target and all-net checks retain pin, edge and rule order. | Layers without constraints may skip work. A layer with multiple constraints must apply every rule. |
| runner | Keep signal masking, child reaping and final lifetime accounting separate from the wait loop. | A monitoring failure must still reap the child. |

## Validation

Local evidence is under `build/full-pass/`. Commands run from the repository root.
Run drivers expect a fresh results directory. The logs retain expanded per-case commands.
The original runs are the retained P0 evidence in `build/p0/runs/`, pinned to
`cdca66c` (binary SHA-256 `6608f835739d09226e329d83e8738f6ad1d1cf0d0f9b9e09e0fa734d81d1ed80`).
The previous executable was built before editing C++ at `2a84b13`
(SHA-256 `19f6cb0d88f1ea964f748a57a95e2f397af838a3de1bf5a9272f60e69567e5d2`).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j24
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tools/tests -p '*_test.py'
python3 tools/ispd_inputs.py --check tools/ispd-manifest.json
d=build/full-pass
python3 tools/ispd_cli_failures.py --binary "$d/candidate" "$d/invalid"
python3 "$d/test-old.py"
python3 "$d/sanitize.py"
for side in reference candidate; do
  python3 "$d/run.py" "$side"
  python3 "$d/score.py" "$side"
done
python3 "$d/compare.py"
python3 tools/ispd_effective_vias.py "$d/candidate-runs" "$d/vias.json" --reference-binary build/p0/original/build/TritonRoute --candidate-binary "$d/candidate" --normalizer build/p0/ispd_compare_geometry
bash "$d/bench-build.sh"
python3 "$d/perf.py"
```

The seven guided samples and both years' first unguided samples use one thread.
Both guided test1 designs use one and eight threads. Defaults are seed −1 and
OR_K 0. The independent rerun is in `reviewer-ispd18-sample2/`. The CLI and
parameter-file comparisons use `ispd18_sample2` guided and `ispd19_sample`
unguided with `--entry params --timeout 60` and one thread. Sanitizer coverage
is limited to the changed translation units, instance geometry and the test or
main entry point. The remaining library objects use the Release build.

## Results and review

| Check | Result | Evidence in `build/full-pass/` |
|---|---|---|
| Release and regression tests | Passed 18 C++ tests, 15 Python tests, 7 CLI failures and both parameter comparisons. Both new fixtures passed against the earlier implementations. | `ctest-final.log`, `python.log`, `invalid/summary.json`, `*-params/`, `test-old.log` |
| Input integrity | Passed the manifest check for all 27 archives. | `manifest.log` |
| Partial ASan and UBSan build | Passed the grid fixture, guided ISPD18 sample2 and unguided ISPD19 sample. | `sanitize.log`, `*-san/result.json` |
| Previous revision | All 13 DEFs, both generated guides and normalized records matched. All 459 quality deltas were zero. | `summary.tsv`, `candidate-runs/*/previous-geometry/`, `candidate-runs/*/previous-quality.json` |
| Original revision | No routed net changed in 13 configurations. All 420 available quality deltas were zero in 12 configurations. | `summary.tsv`, `candidate-runs/*/original-quality.json` |
| Original via declarations | Two strict comparisons passed and 11 failed. Reconciling the declarations with LEF confirmed 22 equivalent via records and equal effective geometry in 12 configurations. ISPD19 sample4 remains unverified because the original changed three input via declarations and failed Innovus scoring. | `vias.json`, `candidate-runs/*/original-geometry/`, `../p0/runs/ispd19_sample4-guided-1/score-02/score-failure.json` |

The independent C++ and routing reviewers found no blocking issue. The new tests
include the requested center extrapolation and instance and terminal union cases.
The routing reviewer repeated guided ISPD18 sample2. The validation reviewer
repeated unguided ISPD19 sample and checked all 39 score deltas in
`perf-review/ispd19_sample-unguided-1/reference-quality.json`.
The nanolize MCP source inventory counted 62,369 lines across 188 C++ files,
down 136 lines. It provides a file inventory for C++, without semantic analysis.

## Performance screening

Candidate divided by reference, median of alternating pairs on CPU 31 and NUMA
node 1. Each measurement batch used A/A noise checks and warmups. The first
ISPD19 comparison against the previous revision was inconclusive and includes
a second batch with the starting order reversed. See `perf.log`, `cores.json`
and `performance/<case>/<reference>/{AB,BA}.json` for commands, raw samples
and verdicts. The reference column identifies the denominator.

| Case | Reference | Pairs | Wall time | Peak RSS | Verdict |
|---|---|---:|---:|---:|---|
| ISPD18 sample2 guided | previous | 3 | 0.992966 | 1.000000 | passed |
| ISPD19 sample unguided | previous | 6 | 0.999731 | 1.000000 | passed |
| ISPD18 sample2 guided | original | 3 | 0.302637 | 0.034884 | passed |
| ISPD19 sample unguided | original | 3 | 0.323099 | 0.043315 | passed |

The validation reviewer recomputed the raw paired ratios and the worst quality
delta. The slowest individual pair against the previous binary on ISPD19 sample
was 1.026334 (275,147,142 ns to 282,392,784 ns in `abBA/pair-03`). The worst
ISPD18 sample2 ratio was 0.999320. The reviewer confirmed the reported medians
and zero maximum absolute quality delta for all comparable scores.

The original-to-current difference includes earlier revisions. The two sample
measurements do not establish a general end-to-end speedup. A separate synthetic
benchmark queried a box and center for four million grid cells. Across 18 pairs
the median time went from 212.15 ms to 49.76 ms, with a median paired ratio of
0.2344. A second ten-pair run gave 0.2358 versus an A/A range of 0.9328–1.0079.
All checksums matched. See `bench.cpp`, `grid-bench.json` and
`python3 build/full-pass/grid-repeat.py`.

Full release qualification remains unverified. The complete 27-case routing
matrix, formal performance designs, large stress runs and race detection are
outside the evidence collected for this pass.
