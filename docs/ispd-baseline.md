# Reproducing the ISPD baseline

Use Linux, Python 3.9 or newer, GNU C++, CMake, Boost, Bison, zlib and OpenMP. Run the following commands from the repository root with the two annual benchmark archive directories in place. Each routing or scoring invocation needs a new output directory. The binary and validator paths below match the local P0 evidence.

```sh
mkdir -p build/p0
git worktree add --detach build/p0/original cdca66c
cmake -S build/p0/original -B build/p0/original/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build build/p0/original/build -j16
deflib=build/p0/original/module/def/5.8-p029
g++ -std=c++17 -O2 -I"$deflib/def" tools/ispd_read_def.cpp "$deflib/lib/libdef.a" -o build/ispd_read_def
python tools/ispd_inputs.py --check tools/ispd-manifest.json

router=build/p0/original/build/TritonRoute
case_id=ispd18_sample
run=build/p0/reproduce/$case_id-guided-1
taskset -c 0 python tools/ispd_run.py "$case_id" "$run" --binary "$router" --threads 1 --mode guided
python tools/ispd_score.py run --run-dir "$run" --evaluator ../DetailedRouting/dr-cu/ispd18eval \
  --output-dir "$run/score-01"
```

Use `--mode unguided` to exercise GR and DR. The runner stages both FLUTE tables and keeps the generated `route.guide`. Scoring uses `input.guide` in either mode. Use `--entry params` to exercise the parameter-file interface. Inspect `router.params` for all supplied values. Both interfaces use the compiled cost and iteration defaults. The completion record in `router.log`, process status, and parser's end-of-design event qualify the `routed` status. Official metrics and deterministic equivalence have their own checks.

## Implementation record

| Revision | Production behavior under observation | Change and rollback |
| --- | --- | --- |
| `e3da59f` | Original CLI and parameter-file routes with either guide mode | Input inventory, isolation, process measurement and DEF reader. Revert this tooling commit to remove it. |

## Acceptance record

| Revision / reference | Gate and configuration | Observation | Evidence under build/p0 | Reviewer | Verdict |
| --- | --- | --- | --- | --- | --- |
| e3da59f / cdca66c | ispd18_sample, guided and unguided, CLI vs params, one thread | Identical routed DEF hashes within each mode and identical generated guides for GR | review-e3da59f-G0HcAe | routing correctness | passed |
| e3da59f / cdca66c | Producer exits zero after copying input, or truncates the output and prints completion | Both runs rejected | review-e3da59f-G0HcAe | routing correctness | passed |
| cdca66c | Release, both years' first sample, two modes, one thread | Four readable DEFs. Within each year, guided and unguided outputs differ. | runs/ispd{18,19}_sample-{guided,unguided}-1 | author observation | routed |
| cdca66c | Formal time, peak RSS, connectivity, DRC and annual score comparisons | Candidate and accepted-reference pairs pending | runs/ | pending | unverified |

The reference executable on amax has SHA-256 `6608f835739d09226e329d83e8738f6ad1d1cf0d0f9b9e09e0fa734d81d1ed80`. GCC 13.3.0, CMake 3.26.4, Boost 1.73.0 and GNU OpenMP built the Release binary. The exact compile flags, link command, loaded libraries, NUMA topology and binary hashes are in `build/p0/toolchain.txt`.

P0 uses T=8 physical cores on a NUMA node. The sample and test1 functional runs use core 0 or cores 0–7. Other formal designs use core 8 or cores 8–15, local memory allocation and a 160 GiB address-space guard. The latter runs store their inputs, DEF and raw reports on the larger filesystem at `/data/cyzhao/tritonroute-wxl/cdca66c/p0`. Concurrent functional runs provide provisional resource measurements. The performance gate uses exclusive, warmed, alternating runs and calibrated per-case resource limits.

## Baseline table and negative cases

Generate the table from the current raw run artifacts. Each row gives the case, mode, thread count, evidence path and available observations. The exporter verifies scored input hashes and recomputes the metrics and penalties from the annual reports. The default matrix has 54 guided configurations and eight unguided configurations across the two thread counts. The GR stress representative is pending resource calibration.

```sh
python tools/ispd_baseline.py --binary build/p0/original/build/TritonRoute \
  build/p0/runs /data/cyzhao/tritonroute-wxl/cdca66c/p0 > build/p0/status.csv
python tools/ispd_cli_failures.py --binary build/p0/original/build/TritonRoute \
  build/p0/reproduce-invalid-inputs
```

The invalid-input check returns a failure for the original router. A missing value after `-threads` and a directory at the requested output path both terminate via SIGSEGV. The other five probes return status 2. All seven preserve the archived inputs. See `build/p0/cli-failures-original/summary.json` and the per-case logs for the exact commands.

The maintainability reviewer exercised the DEF reader at `5b50d88`. The parser reports trailing tokens as informational code DEFPARS-8000. The validation reader converts that diagnostic into failure. Trailing comments remain valid. A truncated design and nonfinite OR_K both fail their checks. Results are in `build/p0/review-maintainability-5b50d88-shw9Xy`.
