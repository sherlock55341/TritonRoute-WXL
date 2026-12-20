# Regression against the first commit

The reference is the first Git commit `cdca66c5b03b4c80f4b8f7ef1586fb3de3a4561d`.
The working tree extends the [earlier pass](routing-optimization.md).
Use the binary hashes to distinguish these builds, which share a checkout.

| Build | SHA-256 |
|---|---|
| First commit | `6608f835739d09226e329d83e8738f6ad1d1cf0d0f9b9e09e0fa734d81d1ed80` |
| Previous working tree | `e1bf17a7c23ceea31d3b8edc15fbeff0bc280c86683f54c506ffe8dbb14557ec` |
| Current Release | `fbc8656e87ece822c1618c70debfce3803778623d86cd885e4a3cdd499b6fd37` |

## Implementation and rollback

* Detailed routing uses the R-tree query count for pin density. It still counts coincident pins separately and does not write a second copy of the hits. Empty nets keep the old fallback.
* Reroute sorting widens the coordinate differences before multiplying. For ordered 32-bit signed coordinates, each extent is at most 2³²−1 DBU. The product fits in an unsigned 64-bit integer. The production callers use normalized boxes. Equal areas still compare net IDs.
* Metal and cut spacing use the same ordered rectangle traversal. Each pass owns a local vector of borrowed query hits and clears it before each append-style lookup. Nested queries keep separate storage. No cache survives a call or crosses workers.

The independently reversible changes are `count-pins.patch`, `area.patch` and
`spacing.patch` in `build/first-pass/patches/`. Reverse checks passed. The C++
reviewer checked numeric bounds and storage lifetimes. The independent routing
reviewer checked hit multiplicity, ordering, same-net constraints and target
selection. Neither reported a blocker.

## Commands and provenance

The reference data are retained P0 runs in `build/p0/runs/` for samples and
`/data/cyzhao/tritonroute-wxl/cdca66c/p0/` for larger designs. Input hashes,
router identity, mode, parameters, seed, threads and annual scoring evidence
are checked against the run receipts. The small runs also use the previous
working tree's `build/full-pass/candidate-runs/` for strict comparisons.
Local scripts and unabridged commands are in `build/first-pass/`. The drivers
record one directory per run. Use fresh output paths for new measurements.

```sh
cmake --build build -j14
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tools/tests -p '*_test.py'
d=build/first-pass
python3 "$d/check.py" small
python3 "$d/sanitize.py"
python3 "$d/perf.py"
python3 "$d/preflight.py"
python3 "$d/check.py" large
bash "$d/verify.sh"
```

All four short cases used one thread. The larger designs ran with the same
frozen binary, eight threads per design, on disjoint CPU sets. The runner timed
routing separately from scoring. The comparison uses default seed −1 and OR_K 0.
The compiled-in settings and routing iteration budgets were unchanged in this pass.
The ASan/UBSan checks covered the modified translation units with the remaining
library objects from the Release build. The reroute sort fixture, guided
ISPD18 sample2 and unguided ISPD19 sample completed successfully.

## Short regression

The permanent [short suite](../tools/ispd_short.sh) includes the single-thread
ISPD19 test1 in addition to three quick samples. The first three sample runs
finished before the large designs started. The five-minute case was requested
after that launch and ran alongside them on a separate core. The complete short
suite was then exercised with the same executable. All four outputs matched the
initial checks byte for byte, with 148 quality deltas equal to zero.

```sh
taskset -c 36 tools/ispd_short.sh build/first-pass/short-suite build/first-pass/candidate
```

ISPD19 test1 took 350.81 s with 132.75 MiB peak RSS in the suite, and 382.30 s
with 133.04 MiB on the separate run. The first commit recorded 344.00 s and
599.04 MiB. Both new times were longer than the historical observation.
These runs do not establish a timing regression or speedup. Each of the
three sample DEFs differed from the first commit only in two via declarations.
The LEF reconciliation in `vias.json` verified all six effective geometries.
ISPD19 test1 matched the first commit byte for byte.

## Paired measurements

Release measurements used CPU 47, NUMA node 5, one warmup per side and
alternating AB/BA order. Values below are median paired candidate/reference
ratios. An independent reviewer recomputed them from raw receipts and reran
guided ISPD18 sample2 with the same DEF hash. See `performance/`, `perf.log`,
`cores.json` and `reviewer/`.

| Case | Reference | Pairs | Wall time | Peak RSS | Verdict |
|---|---|---:|---:|---:|---|
| ISPD18 sample2 guided | cdca66c | 3 | 0.299455 | 0.034884 | passed |
| ISPD19 sample unguided | cdca66c | 3 | 0.322573 | 0.043315 | passed |
| ISPD18 sample2 guided | previous | 6 | 0.992665 | 1.000000 | passed |
| ISPD19 sample unguided | previous | 6 | 0.998214 | 1.000000 | unverified |

The worst wall ratios against the first commit were 0.299475 and 0.323500
respectively. The worst against the previous working tree were 1.009491 and
1.046770. The ISPD19 comparison against the previous build remained sensitive
to run order after the second batch. The much larger difference against the
first commit includes all intervening changes.

## Larger designs after the code freeze

All three routed DEFs matched the first commit byte for byte, including the
normalized inventory and per-net geometry. Every score component and diagnostic
was unchanged. All three had zero open and unrouted nets. The table uses process
wall time and peak RSS recorded by the driver, excluding the evaluator.

| Eight-thread guided design | First commit (s) | Current (s) | First commit (MiB) | Current (MiB) | Score | Unchanged metrics |
|---|---:|---:|---:|---:|---:|---:|
| ISPD18 test6 | 887.32 | 609.18 | 4631.27 | 4527.39 | 21305716.55 | 31 |
| ISPD18 test9 | 1087.96 | 981.86 | 5844.20 | 5401.14 | 32845134.55 | 31 |
| ISPD19 test4 | 993.55 | 630.71 | 2981.81 | 2898.02 | 19942508.88 | 39 |

The comparison uses one historical run and one current run per design. The
first commit ran on cores 8–15. Current runs used 48–55, 8–15 and 56–63
respectively. Timing and memory are observations only. Paired performance on
these large designs remains unverified.

Across all seven selected configurations, the 249 comparable quality deltas
were zero. The regression evidence is in `build/first-pass/summary.tsv`,
`runs/<case>/original-quality.json`, `runs/<case>/original-geometry/`,
`short-suite.log`, `small.log`, `medium.log`, `large.log` and `vias.json`.
All 18 C++ tests and 15 Python tests passed. This is a sampled regression.
Full release qualification remains unverified.
