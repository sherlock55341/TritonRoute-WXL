# Detailed routing

## Implementation

| Revision | Production surface | Preserved decision and regression case |
| --- | --- | --- |
| `5cf8cd4` | Connectivity checks in initial routing and repair | Batches retain their 131072-net limit, traversal, diagnostics and failure order. Scratch arrays scale with the number of nets in the current batch. The allocation profile and paired comparison are in [the entry refactor record](entry-refactor.md). |
| `e830d56` | DR grid expansion and path traceback | An east, north or up step increases one coordinate by one. Traceback reverses the recorded step. Unknown direction leaves all coordinates intact. |
| `774f1c7` | Production wavefront priority queue | Smaller total cost, then smaller distance to the pin center, then higher layer, then larger path cost. Coordinates and history do not break an exact tie. The test uses the public push/top/pop interface. |
| `b9daadf` | DR edge path cost | A turn increments the cost by one. Via-to-via spacing checks use both axes for bent paths. The via-to-via and planar-turn penalties select opposite marker/DRC weights starting at iteration three. A transition into a via never charged the turn-length penalty in the predecessor because its guard compared a freshly initialized maximum-length sentinel. The blocked-edge term uses wire width. Other active edge penalties scale with edge length. |
| `e637c8e` | Worker rip-up and marker queue | Entries name the borrowed object, route/check action and expected reroute count. A stale route is skipped. Routes still precede victim checks within each update. |
| `95fee64` | Geometry checker indexing and metal corner spacing | Both rectangle representations test the lower endpoint of the next edge against the rectangle corner selected by NE/SE/SW/NW. Unknown directions return false. |
| `4d49271` | GR and DR workers marking a shared design net for connectivity checking | Workers can mark the same design net concurrently. A relaxed atomic store records the mark. The serial connectivity pass reads and clears it after the workers join. Worker-local net flags and batch order remain unchanged. |
| `75c4f9c` | Moving a design net before registering it with the block | Move construction and assignment snapshot the flag and preserve its source value. Once a client borrows the net address, ownership can move through the existing unique pointer. |
| `e16c234` | `FlexGridGraph::search`, called by the detailed router while connecting a pin | Preserve source insertion order, the via/turn sentinels, early return on a covered destination, predecessor filtering and expansion order. An unreachable pin leaves caller-owned path data intact. |
| `0d5ffcb` | `traceBackPath` after a successful maze search | Every traced non-source cell joins the connected component. The compressed route keeps direction changes and the last point. The buffered and grid predecessor loops retain their original order of validation and mutation. |
| `07d92f1` | Detailed-routing marker queue construction | A routable aggressor suppresses fallback even if an earlier marker already queued it. Route and check deduplication remain independent. Worker subnets retain their traversal order. |
| `ce76ebb` (integrated as `165e684`) | `FlexDRWorker::initNets_numPinsIn` populates each worker net's pin box and density before maze routing orders nets. | The spatial index and the net bounds select the same pin access point in DBU. Both use the first zero-cost pattern or fall back to the first pattern. Pins at the same coordinates still count individually, including points on a box edge. |
| `637cd9a` (integrated as `90a9f95`) | Initial maze ordering and subsequent mode-0 permutations use named comparators. The retained `route_2` ordering helper shares them. | Density orders by pin count, pin-box area, then net ID. Distance orders by marker distance, then ID. Modes 3–5 use density to resolve equal distance. Seeded adjacent swaps still follow the initial mode-specific sort. |
| `6ac4723` (integrated as `c092ab2`) | Worker setup copies markers in the DRC box before deciding whether to route. For an active worker, it gathers fixed objects from the extended box in ascending layer and first-hit order, then prepares nets, the grid, maze indices and costs. | A previously skipped worker stays skipped. On a later DRC pass with zero markers, rip-up mode 2 can still initialize a worker. The fixed-object list stores borrowed design objects while the marker list stores values. |
| `505755e` | Clip writeback in `FlexDRWorker::end` | Mark all worker subnets of each modified design net, remove affected old figures, index the best routes, then merge the boundary segments. Marker replacement follows the route writeback. |

Each implementation row can be reverted separately. The fixture follow-up `e6ba1cf` identifies queue entries by coordinates so it can compare the observed pop order to an independent priority tuple.

## Validation

| Revision / reference | Check | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| 90a9f95 and 0cf200f / 165e684 and 9623e63 | The seven guided and two unguided single-thread sample outputs matched both baselines, including both generated guides. The two candidates were measured separately. | `/data/cyzhao/tritonroute-wxl/reroute-order-readability/{structural,wide}/ispd*/identity.json` | author | passed for sample geometry |
| 442a67d and e27c09b | The main refactor branch contains the widened area calculation and its worker-entry regression test. The integrated build at 886acd9 passed all eleven CTests. Its clean Release executable matches the incremental executable used for seeded checks by SHA-256. | `/data/cyzhao/tritonroute-wxl/worker-startup-area-integration/{ctest.log,binary.sha256}` | author | passed for integrated build and CTests |
| 886acd9 / 165e684 | The combined startup and area-fix executable reproduced the two sample DEFs for ISPD18 sample2 and ISPD19 sample4 using four threads, parameter-file entry, OR_K 0.5 and seeds 17, 31 and 53. Six paired checks passed. | `/data/cyzhao/tritonroute-wxl/worker-startup-area-integration/order-seeds` | author | passed for six seeded sample configurations |
| c092ab2 / 90a9f95 | Seven single-thread CLI configurations produced identical DEFs; the two unguided runs also reproduced the generated guide. The remaining sample runs are recorded individually. | `/data/cyzhao/tritonroute-wxl/worker-startup-readability/cleaned/ispd*/identity.json` | author | passed for these seven |
| 90a9f95 / 165e684 | An old-header client linked both archives and checked 129,052 calls against an independent ordering model, including later permutations, exact ties, and seeded swaps. Both archives agreed. | `build/p5/review-reroute-sort-FeB6Bg` | C++ maintainability | passed for order in the representable area range |
| 0cf200f / 90a9f95 | The original signed pin-box area product overflows for a box 65,536 DBU per side. The isolated arithmetic change widens the differences before multiplication. A regression test linked against both archives failed on the structural version and passed on the fix, including a full-span box and a box with area above signed 64-bit range. | `/data/cyzhao/tritonroute-wxl/reroute-order-readability/{structural,wide}/reroute_area_test.log` | author | passed for the arithmetic regression; release qualification pending |
| 165e684 / 9623e63 | The Release build passed ten CTests. A client compiled against the previous headers linked both archives. All nine hand-calculated density cases matched and the existing worker symbol was present. | `build/p5/review-pin-density-AIqUDJ/verdict.md` | C++ maintainability | passed |
| 165e684 / 9623e63 | An independent UBSan replay ran both production pin-density implementations. All 36 reported subnet boxes and counts matched, including tied zero-cost patterns, all nonzero costs, shared coordinates across layers, boundary points, and pinless nets with regular and degenerate worker boxes. | `/data/cyzhao/tritonroute-wxl/pin-density-readability/independent-density-DOalyE/replay.log` | routing correctness | passed |
| e6ba1cf, b9daadf | Release, five CTest fixtures including queue priority and exact ties. | build/p3/primary-wavefront-ctest.log, build/p4/edge-cost-ctest.log | author | passed |
| e6ba1cf / cdca66c | Alternating one-thread guided ispd18_test1 perf screen, frozen executable and SHA-256 | build/p4/e6ba1cf | performance and validation | unverified |
| e6ba1cf / 916f560 | Stepping, exact priority ties, reverse paths and pop sequence agreed. 524288 small-grid queries agreed with all-pairs shortest paths. This fixture substitutes edge weights and adjacency. | build/p3/review-dr-e6ba1cf-l8ExyG | C++ maintainability | passed |
| b9daadf / e6ba1cf | 1475136 edge cost calculations and rule query traces matched an independent arithmetic model. A separate production-grid fixture made 2688000 cost checks per binary and compared 32 real search calls, including unreachable endpoints, against exhaustive paths. | build/p3/review-dr-b9daadf-24j3aS, build/p4/review-dr-grid-PgOV9p | C++ maintainability and routing correctness | passed |
| 75c4f9c / cdca66c | On a nonuniform 3×3×3 production grid, both builds matched the exhaustive reference across 2,688,000 edge costs and 32 searches. All 16 disconnected targets were unreachable. One reachable search cost 59. Blocking its first branch switched corridors and yielded the expected costs 197 and 221 at iterations 2 and 3. Both builds emitted the same traces. | build/p5/review-final-dr-grid-9Mc6a5/{run.sh,run-original.sh,final.out,original.out} | C++ maintainability | passed |
| b9daadf / e6ba1cf and 916f560 | Independent ispd19_test1 unguided 8-thread reruns yielded identical guides, DEFs and official metrics on all three builds. | build/p4/review-dr-grid-PgOV9p/real-8-{previous,guides}.json | routing correctness | passed |
| e637c8e, 95fee64 | Worker queue event trace, including stale and live generations and routing/check order, matched the predecessor. Each Boost box representation passed 3720087 corner checks, including single-DBU and degenerate geometry. | build/p4/review-queue-corners-FrDNFh/verdict.txt | C++ maintainability | passed |
| 95fee64 / e637c8e and b9daadf | Actual ispd19_test1 guided 8-thread worker trace. All three revisions matched across 26063 check requests, 21856 stale requests, 47868 incremental updates, 90657 targeted/full markers and 634 cross-boundary writebacks. The final DEF also matched the uninstrumented scored run. A separate persistent GC worker at a 30-DBU corner threshold agreed with full reinitialization after changes to gaps of 29, 31 and 28 DBU and restoration to 30. | build/p4/review-worker-qBYMwg/runs/ispd19_test1-guided-8/comparison.json, build/p4/review-worker-qBYMwg/{queue,corners}/gc-rebuild.out | routing correctness | passed |
| P4 / cdca66c and preceding revisions | Small-grid reference, routing flows, connectivity, all quality metrics, timing, RSS, concurrency and stress | build/p4, /data/cyzhao/tritonroute-wxl | pending | unverified |

The default Release build after `e16c234` and `0d5ffcb` reproduced the frozen `75c4f9c` router and maze object byte for byte (router SHA-256 `852bb61f24fcaf5b9b074b3bbd9981c37165582c50441998394d60bd47dbf6af`). The checked-in regression test at `4566eb9` crosses the direction-buffer boundary and checks all connected cells, compressed vertices and bounds. All eight tests passed with `cmake --build build -j2` and `ctest --test-dir build --output-on-failure`. Independent checks exercised 2,688,000 edge costs, 43 search cases and both unknown-direction paths. Exact diagnostic output and caller mutations matched the reference. See `build/p5/review-search-readability-lTZkWp`, `build/p5/review-traceback-order-dcw8B0` and `build/p5/review-search-clarity-q2Capa`.

Actual guided ISPD18 sample (1T), unguided ISPD19 sample (1T) and guided ISPD18 test1 (8T) runs of that executable reproduced the reference DEFs. The unguided run also reproduced the generated guide. The exact commands, comparison keys, hashes and score sources are in `/data/cyzhao/tritonroute-wxl/maze-search-readability/routed-evidence.json`. These structural changes inherit the binary's existing validation scope. Larger cases are still being qualified.

At `07d92f1`, the marker queue object and the complete Release executable matched the preceding build byte for byte. All eight CTests passed. Guided ISPD18 sample (1 thread), unguided ISPD19 sample (1 thread) and guided ISPD19 test1 (8 threads) reproduced the scored DEFs and the generated guide where applicable. Exact run commands and hashes are in `/data/cyzhao/tritonroute-wxl/marker-queue-readability/routed-evidence.json`. Independent routing and C++ reviews exercised repeated markers, stale or missing aggressors, fallback, queue order and the boundary between batches. See `build/p5/review-marker-queue-readability-GuoB9S` and `build/p5/review-marker-queue-VV0CaS`.

At `505755e`, the rebuilt Release executable matched the frozen `75c4f9c` binary byte for byte and all eight CTests passed. Independent C++ review compared all 3,855 active tokens of the writeback translation unit. See `build/p5/review-writeback-s7DnI6`.

The routing review rechecked the retained ISPD19 test1 eight-thread worker traces. Each of the three trace builds made 719 writebacks, including 634 with boundary points. The writeback digest matched across all three. The exact counts, trace paths and comparison to the current Release binary are in `build/p5/review-dr-end-writeback-S3valD`.

### Segments crossing clip boundaries

The regression at `2103d9e` invokes the production worker and region index for both wire orientations. Initial routing excludes a track on the high edge. Repair includes the track. An endpoint exactly on a cut retains its original style. A cut through the segment interior extends the new endpoint by half the technology layer width, even when the wire has a different width. All nine CTests passed, and the default router executable retained its frozen hash. Run the test with `ctest --test-dir build -R clip_segment_test --output-on-failure`.

The separate branch `clip-segment-writeback` at `27edd2a` shares the code for retaining the portions before and after a clip across horizontal and vertical wires. The independent routing review linked each implementation against the same production library. Both passed 1,134 cases and 646,996 point queries each, including stale or duplicate index entries and retained geometry on both layers. A second reviewer compared 157,464 UBSan cases for writeback event order, endpoint styles and boundary records. The mainline regression also passed when linked with the candidate writeback object. See `build/p5/review-clip-split-6jgzsZ` and `build/p5/review-clip-writeback-xpwXrC`. This candidate has a different Release binary. Its whole-router sample and real-design checks run separately under `/data/cyzhao/tritonroute-wxl/clip-segment-refactor`.

The incremental `27edd2a` Release passed the seven guided samples and the first unguided sample from each year at one thread. All nine DEFs and both generated guides matched the mainline binary. All annual fields matched the previous reference in all nine cases. The original produced usable annual scores for eight configurations. Guided ISPD19 sample4 uses the separately repaired writer as its scoring reference. Raw comparisons and the verified output hashes are indexed in `/data/cyzhao/tritonroute-wxl/clip-segment-refactor/nine-sample-configurations.json`.

A clean Release build of `27edd2a` produced the same executable as the incremental sample screen (SHA-256 `56f0986172defffe1e52adc4000936a6701b0d03feda3d7b2482a26f33b6e0b4`). On guided ISPD18 test1, the one- and eight-thread runs produced the same DEF as each other and as the previous reference. All 31 annual fields matched both `cdca66c` and `4c55e9a` at both thread counts, with score 304711.72. See `/data/cyzhao/tritonroute-wxl/clip-segment-refactor/ispd18-test1-quality.json` and the adjacent `clean-release.sh` for the reproduction command.

On guided ISPD19 test1, `27edd2a` also produced the same DEF at one and eight threads. Both outputs matched the preceding mainline and `4c55e9a` bytes, and all 38 annual fields matched both the previous and original revisions, with score 506448.56. The independently scored outputs for both years and thread counts are indexed in `/data/cyzhao/tritonroute-wxl/clip-segment-refactor/four-real-test1-configurations.json`.

The main branch integrated the writeback change at `a0f9819`. Its production object matched the previously reviewed object byte for byte. An independent client built with the previous headers linked against the new library and reproduced all 1,134 cases and 646,996 index queries. The clean Release build passed all ten CTests. Evidence is in `build/p5/review-main-clip-CuJBEP`.

### Input segments and worker connectivity

At `3b3b6d5`, `initNetObjs_pathSeg` uses a common wire axis for horizontal and vertical segments. Track ownership is decided before splitting. Pieces are appended from the original start toward the end. Shortening either endpoint installs an extension of half the technology layer width. An endpoint that already lies on a cut keeps its input style and extension.

There are two classification steps. At collection, even the outside portion of a wire goes into `netRouteObjs` if it touches the clip. In repair that lets the endpoint participate in connected-component construction. When populating the worker subnet, initial routing and repair both move a path segment into its final route list only if the box contains both endpoints. A surrounding stub becomes external geometry for that subnet. Pieces wholly beyond the cut enter `netExtObjs` directly. In repair those go to the first subnet.

Run `ctest --test-dir build -R clip_segment_test --output-on-failure` to exercise both input and writeback on the same wire. The fixture covers both orientations, ownership of the high track during initial routing and repair, touching one boundary, crossing both boundaries, piece order and endpoint extensions.

The final implementation at `5c934a7` allocates the copied external segment before inserting its net into the external-object map, preserving the previous allocation and failure order. A client compiled against the previous headers replayed 15,560 cases against the final Release library, plus four diagnostic and failure paths. A separate UBSan fixture compared 2,244 input configurations and injected a segment allocation failure. The final candidate matched the predecessor in both reviews. Raw comparisons are in `build/p5/review-worker-segment-import-vXMZOB` and `/data/cyzhao/tritonroute-wxl/main-clip-writeback/independent-input-segments-UFYjm1`.

Release `5c934a7` passed the ten CTests and four single-thread CLI samples. Guided `ispd18_sample2` and `ispd19_sample2` matched all 31 and 40 annual fields respectively. Unguided `ispd18_sample` and `ispd19_sample` matched 31 and 39. All four DEFs and both generated guides matched `a0f9819` and `4c55e9a` byte for byte. Compared to `cdca66c`, all annual fields matched, and strict normalization reported two changed via declarations per case. All eight resolved to identical LEF geometry. The exact router and scorer commands, per-reference comparisons and effective-via replay are under `/data/cyzhao/tritonroute-wxl/main-input-clip-5c934a7` in `run.log`, the four sample directories and `effective-vias.json`. Paired timing and peak RSS remain unverified for this executable.

### Geometry checker lifetime in the repair queue

At `fcd6764`, queue setup and execution show the active schedule without the superseded implementation alongside it. The Release executable matched `5c934a7` byte for byte. At `e86bc77`, the queue still exposes its local checker while processing the worker. It restores the previously borrowed checker before the local one is destroyed, including during exception unwinding. A skipped queue keeps its entry state.

The earlier executable retained the address of the destroyed stack object after normal return. The regression calls the production queue on an empty design with one routing layer, starting with either a null checker or a live caller-provided checker. Run `ctest --test-dir build -R queue_checker_lifetime_test --output-on-failure`. The same client linked against the old and new archives recorded both results under `build/p5/review-route-queue-gc-lifetime-Yz4CBL`.

Independent checks against the final library covered seven paths for each entry state, including failures from checker initialization, queue reset, both full-check passes and checker finalization. The checker's owned marker observed the previous binding during destruction in each case. See `build/p5/review-queue-checker-lifetime-1lxl5K`.

All eleven Release CTests passed. Four single-thread CLI runs (guided sample2 and unguided first sample from each year) produced identical DEFs and generated guides to both `5c934a7` and `4c55e9a`. Each annual metric also matched `cdca66c`. The original comparison reported eight strict via-declaration differences across the four cases, all with equal effective geometry. Exact commands, score reports and geometry replay are under `/data/cyzhao/tritonroute-wxl/main-queue-checker-lifetime`. Paired timing and RSS remain unverified.

### Assigning figures to worker subnets

At `9880e34`, initial routing and repair use `moveFigureToSubnet` to transfer owned figures in source order. A path with both endpoints in the closed worker box is an internal route, as are vias and patch wires. A boundary stub goes into its component's external list. Repair assigns previously collected external figures to component zero before appending those stubs. Its graph numbers all figures first and all pins second. The two loops distribute each group using that numbering. In full rip-up modes, `initNet` retains the external figures and omits the previous internal routes. The clarification at `acaea37` retained the executable hash.

The pre-fix registration function appended a borrowed subnet address to `owner2nets` before transferring the unique pointer into `nets`. An allocation failure in the latter append left the address indexed after its owner was destroyed. At `b129e14`, a failed registration erases a newly created lookup entry or restores the existing entry's size. The caller retains the pending subnet for a retry. The successful path preserves insertion and allocation order. Run `ctest --test-dir build -R subnet_registration_test --output-on-failure` to exercise new and existing owners at successive allocation failures. The same test linked against the earlier library failed as expected.

The independent allocation replay covered 327 failure points across the two worker entry paths. Twelve left a stale lookup address before the fix and none did afterwards. A direct registration replay also compared fresh, empty and populated owner entries, multiple owners and reserved capacity. It verified that a retry with the same unique pointer registers exactly one object. The rollback covers the current registration. Figures moved and subnets committed earlier in the surrounding initialization stay committed. Evidence is in `build/p5/review-subnet-rollback-gEqRwo`. A separate fixture exercised two interleaved components, true and boundary pins, a via, patch wires and an empty net under both initial and repair routing. It also ran with UBSan on the changed translation unit. See `build/p5/review-subnet-9880e34-kv7x8Z/verdict.md`.

Release `b129e14` and the regression build at `9d22e7a` use the same production code. All twelve tests passed in Release and in a clean C++ ASan/UBSan build. Guided ISPD18 sample2 and unguided ISPD19 sample completed at one thread with sanitizers enabled, including leak checking. Both DEFs and the generated guide matched Release. Parameter-file runs on these two inputs also reproduced the Release CLI outputs and annual fields.

All nine single-thread CLI configurations below matched every annual field of `4c55e9a` and the structural predecessor `9880e34`. All nine DEFs and both generated guides matched those references byte for byte. Eight cases also matched every field of `cdca66c`; their sixteen strict via declaration differences resolved to identical geometry. On guided ISPD19 sample4, Innovus rejects the original DEF. The repaired writer reference `079972c` provides the additional annual comparison for that case.

| Case | Mode | Annual score | Compared fields | Largest field delta |
| --- | --- | ---: | ---: | ---: |
| ispd18_sample | guided | 281.85 | 31 | 0 |
| ispd18_sample | unguided | 408.62 | 31 | 0 |
| ispd18_sample2 | guided | 401.01 | 31 | 0 |
| ispd18_sample3 | guided | 43141.33 | 31 | 0 |
| ispd19_sample | guided | 1369.85 | 39 | 0 |
| ispd19_sample | unguided | 1496.62 | 39 | 0 |
| ispd19_sample2 | guided | 15519.01 | 40 | 0 |
| ispd19_sample3 | guided | 1828211.33 | 40 | 0 |
| ispd19_sample4 | guided | 1767.11 | 39 | 0 |

The evidence root is `/data/cyzhao/tritonroute-wxl/main-subnet-registration-b129e14`. Each `<case>-<mode>-1/qualification.json` links the raw run, scorer reports and per-reference comparisons. See `run.log` and `params.log` for commands, `entry-equivalence.json` for the CLI comparison, `effective-vias.json` for the via audit, and `asan-ubsan/run.sh` for the sanitizer reproduction.

### Paired performance of the subnet registration fix

The following shared-host Release measurements used one router thread, pinned CPU and NUMA placement, at least nine A/A noise pairs and nine alternating A/B pairs. Ratios are candidate / reference. The qualification uses the exact ratios in the raw report.

| Reference | Case and mode | Pairs | Median wall ratio | Median peak RSS ratio | Performance verdict |
| --- | --- | ---: | ---: | ---: | --- |
| 4c55e9a | ispd18_sample2-guided-1 | 9 | 0.997976 | 1.000000 | passed |
| 4c55e9a | ispd19_sample-unguided-1 | 18 | 0.996251 | 1.000311 | failed |
| cdca66c | ispd18_sample2-guided-1 | 9 | 0.359298 | 0.034881 | passed |
| cdca66c | ispd19_sample-unguided-1 | 9 | 0.380785 | 0.047230 | passed |

Against `4c55e9a` on unguided ISPD19 sample, RSS stayed above 1.000 in both starting orders after the reverse-order repeat. The largest observed pair increased from 25,672 to 26,692 KiB. The independent replay is in `review-82ZjR3l6/performance.json` under the evidence root above. In all 36 measured A/B executions on that case, the detailed routing log reported a higher peak than at routing data preparation. This observation localizes the high-water mark to a phase. It does not identify the cause of the difference between executables. The performance verdict for this case at `b129e14` is **failed**.

### Worker grid storage on the main branch

`bef8ffc` integrates the worker-only storage change from `46f55fc`. Router-owned batch workers skip the unused A* cost table. The public grid initialization and cost accessors retain their allocation, write and reset behavior. The primary Release executable matched the isolated clean build byte for byte (SHA-256 `97bf735a9b0e4b165a3398eb2ccd9eec6270171dd1b505b9f66dc7ae0494340a`).

| Reference | Sample and mode (1T) | Pairs | Median wall ratio | Median peak RSS ratio | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| `4c55e9a` | ISPD18 sample2 guided | 9 | 0.996122 | 1.000000 | passed |
| `4c55e9a` | ISPD19 sample unguided | 9 | 0.995690 | 0.961359 | passed |
| `cdca66c` | ISPD18 sample2 guided | 9 | 0.365543 | 0.034879 | passed |
| `cdca66c` | ISPD19 sample unguided | 9 | 0.358837 | 0.045347 | passed |

The nine 1T sample configurations in the subnet table reproduced the DEFs, generated guides and scores of `b129e14` and `4c55e9a`. Sample4 retains the original writer limitation described above. ISPD18 sample2 guided and ISPD19 sample unguided also matched at eight threads and via the parameter-file entry at one thread. The installed executable reproduced the guided and unguided outputs using the host libraries. CMake removes the build runpath during installation, so the installed executable has a different hash and its timing remains unverified.

All 13 primary Release and clean ASan/UBSan CTests passed. The instrumented router reproduced the Release outputs for both one-thread representative samples. The expanded clip fixture at `0dbb4ae` additionally verifies that each of two disconnected tracks retains both exterior stubs on its own subnet. It passed against the instrumented library and failed against a control that redirected every stub to component zero.

Evidence is under `/data/cyzhao/tritonroute-wxl/subnet-grid-storage-study`. The independently recomputed per-case verdicts, raw receipt paths and worst pairs are in `review-gLyAJEV9/expanded-summary.json`, the primary build checks in `primary-{ctest.log,binary.sha256}`, and the sanitizer logs under `asan-ubsan`. The installed runs use `installed-sample2-guided` and `installed-sample-unguided`. The eight-thread and parameter-file review is in `build/p5/review-study-qualification-SzoPU2/verdict.md`. Final release qualification on the larger matrix remains open.
