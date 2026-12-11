# Rule preparation, track assignment and global guides

## Implementation

| Revision | Production caller and preserved behavior | Case sensitive to a mistake |
| --- | --- | --- |
| `a4b61f6` | `FlexRP::prep` merges closed DBU ranges before adjusting their endpoints. The line, via planar, via turn and via-to-via length tables exclude both endpoints. The via overlap table includes the lower endpoint. | Two touching ranges with an interior shared endpoint. |
| `ab5b50a` | Empty forbidden ranges are dropped before endpoint arithmetic can overflow. The TA and DR membership queries consult inclusive DBU pairs. A removed empty pair could never match a length. External callers inspecting the raw vector can see fewer entries. | An isolated singleton at either signed DBU limit. |
| `539a2f2` | Initial TA and repair configure horizontal and vertical workers using the same panel geometry. Each panel spans the transverse grid. The extension is half the spacing on the panel axis. Parallel workers still commit each batch in panel order. | A partial final panel on a non-square grid with unequal spacings. |
| `ee2c090`, `916f560` | Unguided GR emits path guides in shape order, followed by point guides spanning the vias. A local net spans from its lowest pin layer through its highest, with a minimum of two routing-layer steps where the technology allows. A cell with no pin layers produces no local guide. Net insertion establishes ownership. | A near-top local net, a net with only a via, and a cell with no pin layers. |

Each row names the commit to revert. The empty-range and empty-local-cell fixes are separate from the structural changes.

## Validation

| Revision / reference | Configuration and delta | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| a4b61f6 / ee81eb4 | 605,510 comparisons with a discrete reference model agreed for defined endpoint arithmetic. UBSan reproduced a pre-existing signed overflow at the DBU extrema on both revisions. | build/p3/review-rp-a4b61f6-T6VDkq | C++ maintainability | passed for defined inputs, failed for extreme singletons |
| ab5b50a / a4b61f6 | The reporting reviewer reran the model, including 26 extreme configurations. Membership agreed and UBSan accepted both extreme singletons. | build/p3/review-rp-ab5b50a-3KubX1 | C++ maintainability | passed |
| a4b61f6 / ee81eb4 | Six complete RP tables matched byte for byte on 13 ISPD configurations and two GF14 fixtures. All 22,880 membership queries per revision matched across directions, endpoints and neighboring DBU values. | build/p3/review-rp-production-6xABpg/comparison-candidate.json | routing correctness | passed |
| ab5b50a / ee81eb4 | Production RP and TA on 15 configurations. The only table difference was removal of two empty [0,-1] ranges. Membership agreed. All 73,368 ordered guide/track segments and panel counts matched; the 8-thread sample included multiple batches and a partial final panel. | build/p3/review-rp-production-6xABpg/comparison-ta-latest.json | routing correctness | passed |
| 539a2f2 / a4b61f6 | 1,200 panel configurations and 11,991 panels agreed in worker geometry, order, assignment totals and commit order under OpenMP and UBSan. | build/p3/review-ta-539a2f2-U3fPbl/verdict.txt | C++ maintainability | passed |
| 916f560 / ee2c090 and ab5b50a | Independent probes reproduced the original empty-cell overflow and the new empty output. Path, via, local and unsupported-shape cases retained guide order and ownership. The multi-cell failure retained its diagnostic and exit code. | build/p3/review-gr-916f560-ods0on/verdict.txt | C++ maintainability | passed |
| 916f560 / cdca66c | Independent ispd19_test1 unguided 8-thread rerun. Guide and routed DEF byte-identical. Score 777946.38, wire length 125795949 DBU, 38495 vias, zero open nets and DRC; all component and penalty deltas zero. | build/p3/review-gr-production-ObXXJ9/review-rerun-quality.json | routing correctness | passed |
| 916f560 / ab5b50a | Eight unguided configurations, both years’ first sample and test1 at one and eight threads. GR guide ownership, ordered layers and points, and exported guide bytes matched across 319128 output rectangles. | build/p3/review-gr-production-ObXXJ9/guide-comparison.json | routing correctness | passed |
| 916f560 | ASan/UBSan Release build with leak checking. Both years’ first samples completed in both guide modes at one thread. All four CTest fixtures passed in this build. | build/sanitizers/916f560/ctest.log, build/sanitizers/runs/916f560 | author | passed for these cases |
| 916f560 / cdca66c | All eight full unguided runs (both years’ first sample and test1, 1 and 8 threads) produced identical final guides and zero delta in official metrics, connectivity, DRC categories and penalties. Four test1 jobs were independently rerouted and rescored. | build/p3/review-gr-production-ObXXJ9/full-comparison.json | routing correctness | passed |
| P3 / cdca66c and preceding revisions | Representative routing, generated guide comparisons, annual scoring, performance and stress. | build/p3, /data/cyzhao/tritonroute-wxl | pending | unverified |

## FLUTE lookup-table lifetime

Unguided routing calls `FlexGR::initFLUTE`, which reads the lookup tables from the current working directory. The loader at `cdca66c` and `43f9aeb` leaves both input streams open after every successful read. When the next design loads its tables, pointers for independent groups become unreachable. Five successive loads of the supplied tables left ten extra file descriptors. LeakSanitizer reported 57,886,920 bytes in 63,424 allocations. The reproducer and original report are in `build/p5/flute-reload-vytO9O/{reload.cpp,before.log}`.

The separate branch `fix/flute-reload` contains the ownership fix at `e1b6a7a` and its CTest regression at `aa2aeae`. Each distinct solution array has one owner. Alias groups borrow the same array. The loader builds the replacement from the current files before moving it into use and closes both streams when it returns. This preserves sequential reloads from different working directories and keeps the active tables usable if allocation fails. Removing the two commits reverts this change independently.

| Candidate | Check and result | Evidence | Reviewer |
| --- | --- | --- | --- |
| e1b6a7a / cdca66c | All 409,104 coordinate permutations for degrees 4 through 9, plus 3,600 mixed cases, matched the original wirelength and every branch coordinate and neighbor. | build/p5/review-flute-e1b6a7a-rmDVCZ/verdict.txt | routing correctness |
| e1b6a7a | Swapping distinct tables A→B→A restored the reference fingerprints. Injected allocation failures preserved the loaded tables. Successful and failed reloads had zero net descriptor growth. | build/p5/review-flute-0K06r9/README.md | C++ maintainability |
| e1b6a7a / 43f9aeb | Four full unguided routes alternating ISPD18 and ISPD19 sample in one process. Each router was constructed, run and destroyed. ASan/UBSan and a leak check after every destruction passed, four descriptors remained after every run, and all eight guide and DEF files matched reference bytes. | build/p5/flute-reload-vytO9O/integration/{retry-command.json,retry.log,verdict} | author |
| aa2aeae | Release CTest passed all seven fixtures, including three successive table reads in the new fixture. | build/p5/flute-reload-vytO9O/ctest-seven.log | author |

The initial reload branch and fixed-block revision have separate measurements. The release matrix for `43f9aeb` remains associated with that earlier binary.

In nine paired microbenchmark runs, the initial fix at `e1b6a7a` loaded the tables once with a median time ratio of 1.000743 and equal peak RSS (18,432 KiB). The A/A time range spanned 0.933666–1.054149 and the result changed direction with pair order, so the first-load timing remains unverified. Eight loads in one process gave a 0.896883 median time ratio and reduced peak RSS from 118,784 to 34,816 KiB. These measurements cover table loading. Router wall time has its own gate. Evidence is in `build/p5/review-flute-native-T42p2o/summary.json`.

The subsequent `perf/flute-blocks` experiment at `4c55e9a` allocates arrays of 1,024 solutions as needed. Each group is contiguous and its address remains stable as more blocks are allocated. Independent review checked every one of 102,276 group pointers, including 86,420 aliases, and eight allocation failures. Four alternating full unguided sample routes also matched the reference files in one ASan/UBSan process with a leak check after each route. This branch was merged into the refactor at `2b4ed13`. Full router qualification is continuing. Evidence is in `build/p5/review-flute-pmr-jujif9/4c55e9a.log` and `build/p5/flute-reload-vytO9O/blocks-check`.

Nine alternating pairs on the fixed-block revision gave first-load time ratios of 0.992967 against the original and 0.989137 against the first lifetime fix, with equal peak RSS. For eight loads the time ratios were 0.848283 and 0.907638. Peak RSS was 34,816 KiB versus 118,784 KiB on the original. The input tables contain 15,856 independent groups, and the measured build allocated 410 blocks. The nine pairs cover table loading on CPU 7, NUMA node 1. End-to-end router measurements and the full design matrix have separate results. See `build/p5/review-flute-blocks-native-r9nD2c/{summary.json,solution-allocation-counts.json}`.

## Track assignment worker lifecycle

The active panel driver is in `src/ta/FlexTA.cpp`. A serial worker initializes, assigns its wires and publishes the resulting guide edits before the next panel starts. Parallel workers initialize and assign within a batch. After the OpenMP loop finishes, the driver calls `end()` on each panel in batch order. The implementations live in `FlexTA_init.cpp`, `FlexTA_assign.cpp` and `FlexTA_end.cpp`.

Mainline `3d51534` removed the commented-out predecessor from the driver. The translation unit fell from 936 to 314 lines. The Release object and executable matched the preceding build byte for byte, and all 13 CTests passed. Commands were `cmake --build build -j2` and `ctest --test-dir build --no-tests=error --output-on-failure`. Build identities and results are in `/data/cyzhao/tritonroute-wxl/ta-worker-lifecycle/{before.sha256,identity.log,ctest.log}`.

### Global maze direction history

Global and detailed maze searches each keep a fixed number of recent directions in a wavefront entry. The newest direction occupies the low three bits. Inserting a direction shifts older entries up and returns the oldest slot. Mainline `91a7ad4` makes the global wavefront constructor, accessor, fullness check and grid declaration use the global history width consistently. Previously, changing only the global capacity to one or three slots failed to compile because several interfaces retained the detailed router's six-bit type.

Both production stages still use two slots by default. The primary Release executable matched its predecessor byte for byte. The new standalone regression at `4d96fb4` exercises every three-slot word with each valid incoming direction, checking the newest slot, occupancy, eviction and resulting history. All 14 CTests passed. An independent grid probe also checked tail coordinates, traceback order and path bounds at one, two and three GR slots with DR fixed at two. See `build/p5/review-tail-cDVLmB/README.md` and `/data/cyzhao/tritonroute-wxl/maze-direction-buffer/{capacity-identity.log,final-ctest.log}`.

The isolated follow-up `e99260e` also covers global histories large enough to exceed an integer mask or an unsigned-long conversion. At 12 slots the old fullness test shifted an int by 33. At 23 slots reading the newest direction could throw when older bits were set. The follow-up extracts the three-bit slot before conversion. A UBSan probe verified both sizes through the actual grid decoder and tail-coordinate calculation. The 23-slot standalone regression is in `e0de8f7`. See `build/p5/review-direction-buffer-91a7ad4/verdict.md`.

On `44a04c6`, 48 independent TA configurations matched the preceding branch in all 54 assigned segments per configuration, guide and track snapshots, pass counts and verbosity output. The checks include direct and next-layer direction selection, 1 and 8 threads, and repair panels with a nonzero offset. LEF import can put a masterslice and a cut layer before the first metal layer. Existing TA checks at most one layer above the bottom, so the native ISPD18 sample starts with the vertical pass even though Metal1 prefers horizontal. See `build/p5/review-44a04c6-f1bnrn/comparison.json`.

`study/routing-readability-integration` at `e1068c5` includes the shared TA pass order, the global history fixes, the exterior-area and pin-selection fixes, and the reduced maze input allocation. Its sample and paired performance qualification uses a fresh Release build under `/data/cyzhao/tritonroute-wxl/routing-readability-integration`.
