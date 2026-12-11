# Router refactor qualification

## Implementation

| Area | Reversible changes and production callers |
| --- | --- |
| P0 | [Run inventory, resource calibration and original evaluator failures](ispd-baseline.md), [annual scoring](ispd-scoring.md) and [comparison protocol](ispd-comparison.md). |
| P1 | [Configuration, file lifecycle and technology ownership](entry-refactor.md). |
| P2 | [Instance placement, net ownership and spatial index updates](geometry-refactor.md). |
| P3 | [Pin access](pin-access-refactor.md) and [rule preparation, track assignment and global guides](routing-stage-refactor.md). |
| P4 | [Detailed-routing connectivity, grid traversal, priority, cost, worker queue and corner checks](detailed-routing-refactor.md). |
| Integration candidates | `68b848b` removes a process-global debug counter written by PA workers and synchronizes per-design no-access counts. The counter was read only inside disabled diagnostic output. `43f9aeb` makes the five-pattern row limit immutable. Parallel row workers previously wrote the same value to a shared member. |

## Qualification

The original reference is `cdca66c`. The phase records link individual results to their exact revisions. Full phase acceptance and release-wide performance remain open. A successful result on an earlier candidate applies to that binary.

| Candidate / reference | Check and observation | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| 95fee64 / cdca66c | Of seven available configurations in the independent snapshot, six had valid original scores. All measured metric and penalty deltas were zero. All six strict geometry comparisons flagged redundant via declarations; independent reconstruction matched twelve removed records against input LEF, with zero changes to net or connection records. Original ispd19_sample4 was rejected by Innovus. | build/p4/review-95fee64-validation-MWqQn2/{verified-existing,effective-vias}.json | performance and validation | passed for scored quality, failed for six strict DEFs |
| 95fee64 / cdca66c | Independent replay of ispd19_sample2: 15519.01, 204350 DBU, 59 vias, zero opens, 28 metal shorts and 2 end-of-line violations. Every measured component matched the original. | build/p4/review-95fee64-validation-MWqQn2/independent-reruns.json | performance and validation | passed for quality |
| 95fee64 | Release CTest and installation. The staged executable routed ispd18_sample through both modes and produced the same DEF and generated guide as 916f560. | build/p4/corners/{ctest.log,install.log,install.status} | author and C++ maintainability | passed for these cases |
| 95fee64 | ASan/UBSan and leak checking. All five CTest fixtures and both years’ first sample through both routing modes at one thread. | build/sanitizers/95fee64/ctest.log, build/sanitizers/runs/95fee64 | author | passed for these checks |
| 68b848b / 95fee64 | Staged Release executable, both ispd18_sample guide modes. Both DEFs and the generated guide matched the predecessor. | build/p5/qualified/{primary-ctest.log,install.status} | author | passed for these checks |
| 68b848b / 95fee64 | Real ispd18_sample guided at 8 threads under partial PA TSan instrumentation. The original counter had 16 matching TSan reports; the candidate had zero for that counter. All 2372 GC calls remained and the DEF was byte-identical. The no-AP counter fixture produced both expected counts of 150000 under parallel updates after the fix. Other TSan reports require separate attribution. | build/p5/review-pa-count-eGNidt/{tsan-target-summary.txt,no-ap-status.txt,def-hashes.txt} | C++ maintainability | passed for the reported counter races, process-wide TSan unverified |
| 43f9aeb / 68b848b and 95fee64 | ispd18_sample guided, eight threads. With OpenMP synchronization annotated by Archer, the PA TSan instrument reported 15 debug-counter and two row-limit races on 95fee64, only the two row-limit races on 68b848b and none on 43f9aeb. The last run exited successfully and produced the same routed DEF. The single-thread control was clean. This test instruments the PA translation unit only. | build/p5/review-pa-count-eGNidt/{verdict.txt,archer-target-summary.txt,tsan-stack-classification.txt} | C++ maintainability | passed for the two confirmed PA races |
| 43f9aeb / cdca66c | ispd18_sample guided, eight threads, parameters. All official metrics and penalties matched. Score 281.85, wire length 154280 DBU, 44 vias, zero open nets and zero DRC. Release CTest passed 5/5 and the installed binary matched 68b848b on both guide modes at one thread. | build/p5/row-pattern/{test1-sample-8/original-quality.json,primary-ctest.log,install.status} | author | passed for these checks |
| 43f9aeb / 95fee64 and af151f0 | Thirteen PA snapshots agreed byte for byte across 19029 access points and 73790 nonempty preferred references. Fourteen full routing outputs in the first comparison matched both predecessors byte for byte. Twelve had scores on both sides with zero per-metric delta. Ten also had a valid original score, all with zero delta. | build/p3/review-pa-OSx3H6/comparison-final{,-vs-corners}.json, build/p5/review-final-WHMOBL/functional-comparison.json | routing correctness | passed for these completed cases |
| 43f9aeb | ASan/UBSan and leak checking. Five CTest fixtures and both years’ first sample, guided and unguided at one thread. | build/sanitizers/43f9aeb/ctest.log, build/sanitizers/runs/43f9aeb | author | passed for these checks |
| 43f9aeb / cdca66c and 916f560 | Independent ispd19_test1 unguided 8-thread run. Parameter file, guide and routed DEF matched both references byte for byte. All 38 official measurements, penalties and diagnostic categories agreed. Score 777946.38, wire length 125795949 DBU, 38495 vias, zero open nets and DRC. | build/p5/review-final-WHMOBL/real-8-{original,guides}.json | routing correctness | passed |
| 43f9aeb / cdca66c | ispd18_sample guided at one thread, three warmed A/A and three alternating A/B pairs on core 4, NUMA node 1. Wall median ratio 0.347098 (range 0.334531–0.357389); RSS ratio 0.034884 in all three pairs (528384 to 18432 KiB). The sample screen ran under shared load. | build/p5/row-pattern/sample-screen/comparison.json | author | passed for sample screen, formal performance unverified |
| 43f9aeb / cdca66c and 079972c | All seven guided samples at 1 and 8 threads. For the six samples with valid original scores every metric, penalty and diagnostic delta was zero in both configurations. ISPD19 sample4 matched the via-writer-only fix at 1767.11 in both configurations. Every case preserved the input inventory and its DEF matched 95fee64. The strict comparison records retain VIA declaration differences. | build/p5/row-pattern/guided-samples/{verify.py,summary.csv} | author | passed for the measured routing metrics; original sample4 numerical delta unavailable |
| c35c32b | Release CTest passed all six tests. Reinstating the original quote bug failed on each writer independently. Continuing through both writers in diagnostic mode reproduced double quoting. | build/p5/row-pattern/ctest-with-via-pattern.log, build/p5/review-via-retry-ZL7BHF/status.txt | C++ maintainability | passed |
| 43f9aeb / cdca66c and 68b848b | ISPD18 test2 guided at eight threads using the original timeout of 227 seconds. The first candidate run timed out during a host stall. A fresh run completed, preserved the input inventory, and matched all 31 original metrics and penalties: score 4827688.60, wire length 3145638485 DBU, 359982 vias, zero opens and DRC. The DEF matched 68b848b byte for byte. Against cdca66c the strict comparison flagged three VIA declarations; all three matched the corresponding input LEF geometries and the independent effective-geometry audit passed. | /data/cyzhao/tritonroute-wxl/43f9aeb/{functional,functional-retry-01}/ispd18_test2-guided-8, build/p5/row-pattern/test2-retry/effective-vias.json | author | passed for measured quality and effective geometry, failed for strict DEF, first attempt timed out |
| 43f9aeb / fresh cdca66c | ISPD18 test2 guided, eight threads on the same eight physical cores, memory node 5 and 227-second watchdog. Candidate followed by original: router wall 180.34 / 204.25 seconds, peak RSS 1260432 / 1680260 KiB. Fresh scoring again found all 31 metrics unchanged. One pair provides a diagnostic observation. | build/p5/row-pattern/test2-retry/fresh-reference-quality.json, /data/cyzhao/tritonroute-wxl/cdca66c/test2-replay-01/ispd18_test2-guided-8 | author | passed for scored quality; performance series pending |
| 43f9aeb / cdca66c | ISPD18 test1 guided at eight threads. Nine warmed A/A and nine alternating candidate/reference pairs. Median candidate/reference wall ratio 0.947095 (0.931482–1.015666), peak RSS ratio 0.333429 (0.319876–0.387553). A/A wall ratios ranged from 0.969324 to 1.060895. Both order-specific candidate wall medians were below one. All nine candidate DEF hashes matched the scored output. Other host jobs were active. | build/p5/row-pattern/performance/ispd18_test1-guided-8-paired/{comparison,independent-ratios}.json | performance and validation | passed for this configuration under the agreed shared-host protocol |
| 43f9aeb / cdca66c | ISPD18 test2 guided, one thread. All 31 quality deltas were zero (score 4827688.60). Strict comparison flagged three redundant DEF via definitions. All three matched the corresponding input LEF, and the per-net records matched. | /data/cyzhao/tritonroute-wxl/43f9aeb/functional/ispd18_test2-guided-1, build/p5/row-pattern/geometry-snapshot-wUMhQK/effective-vias.json | author using independent geometry audit | passed quality and effective geometry; strict comparison failed |
| 43f9aeb / cdca66c and 68b848b | ISPD19 test2 guided, eight threads. Routed DEF byte-identical across the three revisions. All 40 original quality metrics, penalties and diagnostics matched (score 16475768.65, 4941766965 DBU, 787275 vias, zero opens or unrouted nets). Both routed reports retain the same 14 die-boundary violations, traced below. | /data/cyzhao/tritonroute-wxl/43f9aeb/functional/ispd19_test2-guided-8 | author, routing reviewer | passed quality and strict geometry |
| c35c32b / 43f9aeb | The sixth fixture exercised the TA and DR via writers against the final production library built with ASan and UBSan. Both outputs preserved the cut pattern and the run passed with leak checking enabled. | build/p5/row-pattern/asan-via-writer-wqVemr/{commands.json,step-2.log,verdict} | author | passed |
| 43f9aeb / cdca66c | ISPD18 test3 guided, eight threads. All 31 quality metrics and penalties agreed, score 5278176.01, wirelength 3503519995 DBU, 355757 vias, zero opens and DRC. Three redundant via declarations differed in the strict DEF report. Their geometry matched the source LEF, and the normalized per-net records agreed. | /data/cyzhao/tritonroute-wxl/43f9aeb/functional/ispd18_test3-guided-8, build/p5/row-pattern/test3-geometry-GoNMZm/results.json | author using independent geometry audit | passed quality and effective geometry; strict comparison failed |
| 43f9aeb / 079972c and 68b848b | ISPD19 test3 guided, eight threads. The isolated via writer fix and both integration candidates produced the same DEF. All 40 metrics, penalties and diagnostics agreed with the repaired reference, including score 738395.61 and zero opens and DRC. The original DEF differs from the repaired reference by three quoted via-pattern tokens and fails Innovus import. | build/p5/row-pattern/test3-via-reference-zOGnFm, /data/cyzhao/tritonroute-wxl/43f9aeb/functional/ispd19_test3-guided-8 | author | passed against repaired reference; original numeric comparison unverified |
| 43f9aeb / cdca66c | Real-design quality, repeated runs at 1/2/4/8 threads, fixed seeds 17/31/53 with OR_K=0.5, formal alternating wall time and RSS, full 27-case release matrix. | /data/cyzhao/tritonroute-wxl/43f9aeb, build/p5/row-pattern | pending | unverified |

The measured original baseline can be regenerated from retained run directories:

```sh
python3 tools/ispd_baseline.py build/p0/runs /data/cyzhao/tritonroute-wxl/cdca66c/p0 \
  --binary build/p0/original/build/TritonRoute
```

To rebuild the candidate's test executables:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Performance measurement on the shared host

The project owner permits measurement on relatively quiet physical cores while other users work. Each case uses the same cores and NUMA policy for both binaries. Record activity on both SMT siblings, warm both versions, run paired A/A and alternating candidate/reference batches, and retain every ratio. Interpret order-sensitive results alongside measured A/A noise. Other jobs can affect memory bandwidth and wall time even when the selected cores are idle.

The current candidate and original are pinned by executable digest. The first nine-pair measurement covers guided ISPD18 test1 at one and eight threads. The remaining schedule advances through small unguided designs, both years’ test1 cases and increasing formal test numbers as functional outputs become available. Its schedule and raw data reside under the path in `build/p5/row-pattern/performance/matrix-directory.txt`. The final unguided scale stress selection still depends on P0 resource observations.

In the DR connectivity check the temporary vectors formerly constructed storage for 131072 nets in every batch. They now use the actual batch length with the same cap and processing order. This accounts for fewer constructed per-net maps and lists in short batches. A full batch uses the original number of slots, so this change alone predicts no storage reduction for that batch. Whole-router timing and peak RSS also include other stages.


During the first guided ISPD18 test1 one-thread performance attempt, the original executable hit its 180-second watchdog on CPU 22. An original run on CPU 23 in a separate earlier-candidate study timed out in the same host memory-pressure incident. The final-candidate batch had no complete timed A/A pair. Both attempts remain on disk. The queue retries the interrupted case on freshly selected cores after observed memory pressure returns near its pre-stall level. Evidence is in `build/p5/row-pattern/performance/ispd18_test1-guided-1-paired/interrupted-screen.json` and `build/p4/e6ba1cf/performance/ispd18_test1-guided-1/interrupted-screen.json`.


### ISPD19 sample3 geometry violations

Of the 303 DRC violations, all 300 metal shorts involve a pin and a blockage of the same macro instance, `inst1`. Running the annual Innovus geometry check on the original LEF and the input DEF **before routing** also produced 300 shorts. Their owners, layers, bounds and multiplicities exactly matched the routed report. The three minimum-area violations also occur before routing. Each matches its routed Metal1 pin instance and bounds (`inst42`, `inst126` and `inst127`). The routed report additionally names the connecting net. The original annual score and every penalty remain in the quality comparison. The input-only DRC command, reports and comparison are under `build/p5/row-pattern/sample3-input-drc`.

### Final binary process isolation

Twenty successive launches of the Release binary at `43f9aeb` alternated the first sample from both years and exercised guided and unguided routing with CLI and parameter-file input. After the twentieth launch, all 90 input, generated guide and routed DEF hashes matched `95fee64`. The per-run inventories, commands and hash check are in `build/p5/row-pattern/process-isolation-86LqUa`.

The same executable passed all seven CLI failure cases on `ispd18_sample`. Commands, exit codes and output checks are in `build/p5/row-pattern/final-cli-failures/summary.json`.

### ISPD19 test3 single-thread scoring reference

The guided one-thread DEF from the original revision fails Innovus import. Comparing it line by line with the isolated via writer fix at `079972c` found three changes, each removing a single pair of apostrophes around the PATTERN value (lines 2768, 2778 and 2869). The repaired reference scored 737823.32 with 63,791 vias, wirelength 164,806,535 DBU and zero opens, unrouted nets or DRC violations. Raw evidence is in `/data/cyzhao/tritonroute-wxl/{cdca66c/p0,079972c/functional}/ispd19_test3-guided-1`. The original numeric score and the final candidate comparison for this configuration are still unverified.

### ISPD19 test2 die-boundary vias

The annual Innovus geometry check found no violations in the input DEF. The routed DEF contains 14 out-of-die metal rectangles. Each reported rectangle matches the portion of a placed via's LEF metal enclosure outside the die. For example, net38194 places VIA34_1C at (100, 20800) DBU. Its Metal4 enclosure extends 110 DBU either side of the origin, leaving 10 DBU beyond the left boundary. Innovus reports exactly that 10-by-100 DBU strip. The check uses the full enclosure because the via origin lies inside the die. The 14 findings are present in the original and remain included in the candidate's DRC total. Input-only Innovus reports are in `build/p5/row-pattern/test2-input-drc-oVR5Ne`; the per-violation trace is in `build/p5/review-ispd19-test2-oob-kBm2cl/violations.json`.

An isolated copy of this DEF admitted same-origin LEF via substitutions at four of the 14 sites. Each substitute preserved the cut shapes and metal area per layer. The annual Innovus check removed exactly those four violations and reported the same ten elsewhere. All other numeric metrics and all 17 evaluator components matched the original. None of the remaining sites had an eligible same-origin substitute. This experiment establishes a case-specific result for the edited DEF. Production routing still reports 14. Commands, the four-line diff and the full annual report are in `build/p5/review-ispd19-test2-oob-kBm2cl`.

### Final binary timeout and retry

A guided one-thread parameter-file run of ISPD19 sample4 at `43f9aeb` was interrupted by a one-second watchdog. The runner rejected reuse of the failed directory, the scorer rejected it before creating a score directory, and hashes of its files remained stable through the retry. A fresh run with the same inputs and a 120-second watchdog reproduced the previous completed DEF byte for byte and matched every annual metric, penalty and diagnostic (1767.11). Commands and results are in `build/p5/row-pattern/timeout-retry-cwwk5Z`.
