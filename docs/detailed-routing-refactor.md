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

Each implementation row can be reverted separately. The fixture follow-up `e6ba1cf` identifies queue entries by coordinates so it can compare the observed pop order to an independent priority tuple.

## Validation

| Revision / reference | Check | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| e6ba1cf, b9daadf | Release, five CTest fixtures including queue priority and exact ties. | build/p3/primary-wavefront-ctest.log, build/p4/edge-cost-ctest.log | author | passed |
| e6ba1cf / cdca66c | Alternating one-thread guided ispd18_test1 perf screen, frozen executable and SHA-256 | build/p4/e6ba1cf | performance and validation | unverified |
| e6ba1cf / 916f560 | Stepping, exact priority ties, reverse paths and pop sequence agreed. 524288 small-grid queries agreed with all-pairs shortest paths. This fixture substitutes edge weights and adjacency. | build/p3/review-dr-e6ba1cf-l8ExyG | C++ maintainability | passed |
| b9daadf / e6ba1cf | 1475136 edge cost calculations and rule query traces matched an independent arithmetic model. A separate production-grid fixture made 2688000 cost checks per binary and compared 32 real search calls, including unreachable endpoints, against exhaustive paths. | build/p3/review-dr-b9daadf-24j3aS, build/p4/review-dr-grid-PgOV9p | C++ maintainability and routing correctness | passed |
| 75c4f9c / cdca66c | On a nonuniform 3×3×3 production grid, both builds matched the exhaustive reference across 2,688,000 edge costs and 32 searches. All 16 disconnected targets were unreachable. One reachable search cost 59. Blocking its first branch switched corridors and yielded the expected costs 197 and 221 at iterations 2 and 3. Both builds emitted the same traces. | build/p5/review-final-dr-grid-9Mc6a5/{run.sh,run-original.sh,final.out,original.out} | C++ maintainability | passed |
| b9daadf / e6ba1cf and 916f560 | Independent ispd19_test1 unguided 8-thread reruns yielded identical guides, DEFs and official metrics on all three builds. | build/p4/review-dr-grid-PgOV9p/real-8-{previous,guides}.json | routing correctness | passed |
| e637c8e, 95fee64 | Worker queue event trace, including stale and live generations and routing/check order, matched the predecessor. Each Boost box representation passed 3720087 corner checks, including single-DBU and degenerate geometry. | build/p4/review-queue-corners-FrDNFh/verdict.txt | C++ maintainability | passed |
| 95fee64 / e637c8e and b9daadf | Actual ispd19_test1 guided 8-thread worker trace. All three revisions matched across 26063 check requests, 21856 stale requests, 47868 incremental updates, 90657 targeted/full markers and 634 cross-boundary writebacks. The final DEF also matched the uninstrumented scored run. A separate persistent GC worker at a 30-DBU corner threshold agreed with full reinitialization after changes to gaps of 29, 31 and 28 DBU and restoration to 30. | build/p4/review-worker-qBYMwg/runs/ispd19_test1-guided-8/comparison.json, build/p4/review-worker-qBYMwg/{queue,corners}/gc-rebuild.out | routing correctness | passed |
| P4 / cdca66c and preceding revisions | Small-grid reference, routing flows, connectivity, all quality metrics, timing, RSS, concurrency and stress | build/p4, /data/cyzhao/tritonroute-wxl | pending | unverified |
