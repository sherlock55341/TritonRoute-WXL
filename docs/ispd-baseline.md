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

## Short regression during development

See the [first-commit comparison](first-commit-regression.md) for measured results.

Run `tools/ispd_short.sh build/short-001` after building the Release router and
DEF reader. The script uses a new output directory, scores each route and
compares the annual metrics against the retained first-commit runs. Set
`ISPD_BASELINE` to the directory containing the scored `cdca66c` runs and
`ISPD_EVALUATORS` to the parent of both annual evaluator directories if the
local defaults differ. The optional second argument selects the router binary.

Keep guided ISPD18 sample2, unguided ISPD19 sample, guided ISPD19 sample2 and
guided ISPD19 test1 in this order, all at one thread. The final design typically
takes about five to six minutes on the baseline host. Let it complete all
iterations. Scoring time is separate. Run the larger guided cases after the
candidate is frozen. Use the geometry and paired performance checks separately
when qualifying a change.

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

For a resource-pressure replay, set `--rss-limit-kib` to the original run's peak RSS multiplied by 1.5 and rounded up, and set `--timeout` from its elapsed seconds using the same rule. The runner checks Linux `VmHWM` at 100 ms intervals and checks the final `wait4` peak even for short-lived children. That final value covers the full child lifetime, including memory inherited before exec, using the same accounting as the original baseline. The periodic check can stop sustained excess after it occurs. A threshold breach, deadline or SIGTERM during routing records the child exit code or signal, elapsed time and measured peak. Zero disables the corresponding threshold. Input staging, DEF validation and scoring remain outside the router measurement.

The runner snapshots the verdict after validation and publishes a complete `result.json` by atomic rename. A termination request during publication lets that snapshot finish. Run `python3 tools/tests/ispd_run_limits_test.py` to check the startup deadline, a memory peak between samples and SIGTERM during child creation.

## Initial resource budget for the two real-design representatives

The following cdca66c Release measurements cover the default seed, compiled costs and iteration cap. Each row is one functional run on amax. Router time excludes input extraction, DEF validation and scoring. The raw command, affinity, binary hash and measurements are in `build/p0/runs/CASE-MODE-THREADS/result.json`.

| Design | Mode | 1 thread seconds | 1 thread peak KiB | 8 threads seconds | 8 threads peak KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| ispd18_test1 | guided | 91.80 | 594616 | 21.65 | 762968 |
| ispd18_test1 | unguided | 82.76 | 627024 | 20.14 | 778276 |
| ispd19_test1 | guided | 344.00 | 613416 | 80.93 | 873764 |
| ispd19_test1 | unguided | 229.14 | 647056 | 49.02 | 860388 |

One sequential pass over these eight configurations occupied 15.3 router-minutes and an estimated 0.59 allocated core-hours (requested threads × wall time). These costs support running both test1 designs in routine functional checks. The 8-thread guided runs for ispd18_test3 and ispd19_test2 took 864.03 and 1118.19 seconds, respectively, so they run in the longer baseline batch. The full-matrix time and RSS limits depend on the remaining large designs.

## Baseline table and negative cases

Generate the table from the current raw run artifacts. Each row gives the case, mode, thread count, evidence path and available observations. The exporter verifies scored input hashes and recomputes the metrics and penalties from the annual reports. The default matrix has 54 guided configurations and eight unguided configurations across the two thread counts. The selected GR stress representative adds unguided `ispd18_test8` at one and eight threads, for 64 distinct configurations. For a completed unguided run the exporter verifies the staged LEF, DEF, official guide, shipped FLUTE tables and generated guide against their expected hashes. It also checks the year and parameter settings in the routing receipt.

```sh
original_runs=/data/cyzhao/tritonroute-wxl/cdca66c
python tools/ispd_baseline.py --binary build/p0/original/build/TritonRoute \
  --unguided-case ispd18_test8 --include-reruns build/p0/runs \
  "$original_runs/p0" "$original_runs/p0-repeat" "$original_runs/test2-replay-01" > build/p0/status.csv
python tools/ispd_cli_failures.py --binary build/p0/original/build/TritonRoute \
  build/p0/reproduce-invalid-inputs
```

The invalid-input check returns a failure for the original router. A missing value after `-threads` and a directory at the requested output path both terminate via SIGSEGV. The other five probes return status 2. All seven preserve the archived inputs. See `build/p0/cli-failures-original/summary.json` and the per-case logs for the exact commands.

The maintainability reviewer exercised the DEF reader at `5b50d88`. The parser reports trailing tokens as informational code DEFPARS-8000. The validation reader converts that diagnostic into failure. Trailing comments remain valid. A truncated design and nonfinite OR_K both fail their checks. Results are in `build/p0/review-maintainability-5b50d88-shw9Xy`.

## First production correction

The `cdca66c` writer wraps generated-via cut patterns in single quotes. On `ispd19_sample4` Innovus reports three IMPSPR-43 errors when it loads that output. The failed evaluator run and its pinned inputs are in `build/p0/runs/ispd19_sample4-guided-1/score-02`. The score column for this original configuration has no valid numeric value.

The same writer failure affects `ispd19_test3` guided at one and eight threads. Its input DEF supplies `5_F_1_0`, `1_0_5_F` and `3_F_5_0` as bare tokens. The original routed DEF encloses all three in apostrophes. Innovus reports IMPSPR-43 for each one in `/data/cyzhao/tritonroute-wxl/cdca66c/p0/ispd19_test3-guided-8/score-01/innovus.stdout.log`. Routing succeeded, but the original annual score and numerical quality delta for this configuration are unavailable.

On the same test3 configuration, `079972c` produced exactly the original DEF bytes with those three pairs of apostrophes removed. The official evaluator read it and reported score 738395.61, wire length 164839238 DBU, 63832 vias, zero open nets and zero DRC. The strict DEF comparator detected the three changed PATTERN tokens. The independent one-thread original routing also succeeded, then Innovus reported the same three IMPSPR-43 errors in `/data/cyzhao/tritonroute-wxl/cdca66c/p0/ispd19_test3-guided-1/score-01/innovus.stdout.log`. Raw outputs are in `/data/cyzhao/tritonroute-wxl/079972c/functional/ispd19_test3-guided-8/{score-01,original-geometry}`.

| Implementation | Contract and callers | Reproducer and rollback |
| --- | --- | --- |
| `079972c`, src/io/defw.cpp | The TA/DR DEF writer emits the cut-pattern token owned by the vendored DEF reader. It copies the token into the output during the via callback. | Read a DEF VIARULE with ROWCOL and PATTERN, route it, and load the result in Innovus. Revert this commit to reproduce the apostrophes. |

| Candidate / reference | Case / mode / threads | Metric or difference | Evidence under build/p0 | Reviewer | Verdict |
| --- | --- | --- | --- | --- | --- |
| 079972c / cdca66c | ispd19_sample4 / guided / 1 | Three pairs of extra apostrophes removed. All other bytes identical on a matched-core original rerun. | review-079972c-KqAlI4 | routing correctness | passed |
| 079972c / cdca66c | same | Parser owns token, synchronous writer consumes it. Candidate DEF re-read succeeds. | review-via-fix-079972c-YVo1jw | C++ maintainability | passed |
| 079972c / diagnostic copy with only the 6-byte correction | same | Score 1767.11, 477891 DBU, 127 vias, zero DRC/open/unrouted. All annual metrics and penalties equal. | review-via-fix-perf-5nyOPc | performance and validation | passed |
| 079972c / cdca66c | same | Original score failed, numeric score delta unavailable. Paired performance qualification pending. | runs/ispd19_sample4-guided-1/score-02 | performance and validation | unverified |

The independent DEF and score reproductions cover the affected guided case. Broader routing and score observations for this candidate are under `build/p0/via-fix-runs`. For each comparable pair, run:

```sh
case_config=ispd18_sample-guided-1
a=build/p0/runs/$case_config
b=build/p0/via-fix-runs/$case_config
python tools/ispd_compare.py quality --reference "$a/result.json" "$a/score-01/score.json" \
  --candidate "$b/result.json" "$b/score-01/score.json" --output "$b/quality-rerun.json"
```

The `def_via_pattern_test` CTest fixture runs both production writers on a small DEF with the six-row `5_F_1_0` cut pattern from ISPD19 test3. It checks the token in the TA output and feeds that output into the DR writer for a second check. Restoring the original quotation marks in a separately linked copy failed the TA check, while the current Release build passed all six fixtures. Commands and output for this negative control are in `build/p5/row-pattern/pattern-negative-control/result.log`.

To report routing retries, pass `--include-reruns` and the attempt roots in chronological order. The CSV emits one row per physical run directory for a matching configuration, including earlier failures. Cases without a run still get one unverified row. Count distinct case/mode/thread keys when reporting matrix coverage. The default export continues to reject multiple directories for one configuration.

```sh
python3 tools/ispd_baseline.py --include-reruns \
  --binary build/p5/row-pattern/tree/build/TritonRoute \
  /data/cyzhao/tritonroute-wxl/43f9aeb/functional \
  /data/cyzhao/tritonroute-wxl/43f9aeb/functional-retry-01
```

### Global-routing pressure calibration

The `cdca66c` calibration runs the 20 real designs at eight threads, alternating years in increasing test-number order. The diagnostic executable links the original libraries and CLI. It stops after the normal generated guide has been reread and postprocessed, before track assignment. The first probe stopped immediately after GR and exposed the intermediate guide instead; the full router rewrites that file during postprocessing. The revised probe reproduced both test1 final guides byte for byte and the original final 2D and per-layer 3D congestion reports.

The selection order was frozen before running the larger cases. Rank by the final sum of over-capacity grid cells across routing layers, then the larger of the horizontal and vertical final 2D congestion percentages, then the number of guide rectangles, then case name in ascending order. The commands, raw reports, plan and final ranking are under `/data/cyzhao/tritonroute-wxl/cdca66c/gr-pressure-evbwu2ug`. The selected design enters the complete original, predecessor and candidate unguided flow at 1 and 8 threads. Pass `--unguided-case ispd18_test8` to `tools/ispd_baseline.py` to include both configurations in the baseline CSV. A case already represented by the default matrix appears once per configuration.

The 20-design screen selected ISPD18 test8 with 503 over-capacity cells summed across layers. The runner-up, ISPD18 test7, had 262. In the original eight-thread unguided full flow, test8 completed in 1720.40 seconds with peak RSS 6,515,624 KiB. Its annual score against the official guide was 86083524.37, with zero opens, unrouted nets and DRC violations. The raw run and evaluator output are under `/data/cyzhao/tritonroute-wxl/cdca66c/p0/ispd18_test8-unguided-8`. The one-thread baseline remains pending.

The baseline replay in `/data/cyzhao/tritonroute-wxl/cdca66c/pressure-baseline-audit/verified-inputs.csv` lists all 64 keys, separating repeated runs. At that snapshot 42 configurations had routed outputs and 38 had valid original annual scores. The four known original scoring failures are guided ISPD19 sample4 and test3, each at one and eight threads.
