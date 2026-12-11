# P2 geometry and database objects

## Implementation

| Revision | Production contract | Regression case |
| --- | --- | --- |
| `ac22891` | Instance, pin-access and guide queries use one adjustment for placing reference bounds in DBU. Instance bounds use the aggregate reference box. Boundary and pin transforms use the reference boundary box. Translation-only PA retains the oriented lower-left shift. | A rotated macro with a nonzero lower-left corner and a pin extending past the boundary. |
| `86a9bf6`, `c3bfa54`, `353909c` | DR worker writeback gives segment ownership to the net. The layer R-tree borrows the address. Trimming, merging and splitting remove the old key before changing geometry and reinsert the current bounds. Deletion releases the index entry before destroying the object. | Two segments with identical bounds, changed cap extension, a stale removal key, or an invalid layer on insertion. |
| `9b8d315`, `dc5ed72`, `ab7514a` | The DR via key uses the full translated via box on its cut layer. A patch uses its offset box translated to its origin on its routing layer. Rebuilding collects net-owned paths, vias and patches. When replacing guides, the parser clears borrowed entries and rebuilds them after assigning IDs. | A cut with a wider lower enclosure, a previously indexed patch on rebuild, or a guide spanning multiple layers. |

A Boost 1.73 R-tree mutation can throw after changing the tree. The net keeps ownership of its figures. A caller recovering from that exception must rebuild the routed index from the net inventory before using it again. The standalone tests exercise invalid layers and stale keys. Allocation failure inside Boost still lacks an injected test.

## Validation

| Revision / reference | Case and outcome | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| ac22891 / cdca66c | 32 placement scenarios and 128 checks agreed with a signed-permutation and four-corner model. Both versions produced byte-identical results for all eight orientations, translation-only placement, empty boundaries and aggregate bounds enlarged by pins. | build/p2/review-placement-rOQthc | routing correctness | passed |
| c3bfa54 / 1af8dec | A segment whose bounds or layer had changed left a dangling hit on the earlier candidate. The checked version kept the object alive on mismatch and removed it after restoring the key. Valid removal and invalid-layer insertion also passed. | build/p2/review-index-86a9bf6-W1otab/verdict.txt | C++ maintainability | passed |
| c3bfa54 | Release and ASan/UBSan segment lifetime tests. Both years' first sample routed with and without a guide under ASan/UBSan, default seed, one thread. | build/p2/index-checked-test.status, build/sanitizers/c3bfa54/region-index.status, build/sanitizers/runs/c3bfa54 | author | passed for these cases |
| af151f0 | Release segment, via, patch and guide regression executables. Both exited successfully. | build/p2/figures/build/region_query_shape_test.status, build/p2/figures/build/region_query_figures_test.status | author | passed |
| af151f0 / 5cf8cd4 | Seven matched Release runs had byte-identical DEF, equal normalized geometry and zero delta in every official metric and penalty. Both unguided runs also produced identical guides. Case list and commands are in the review. | build/p2/review-figures-juWD4b/review.md | routing correctness | passed for these seven pairs |
| af151f0 / 9b8d315 | Reproduced a missing pre-existing patch after bulk rebuild on the predecessor. The candidate retained the patch. Split and merge preserved segment caps. Reprocessing guides on the same design indexed all 54 live guides. | build/p2/review-figures-juWD4b, build/p2/review-figures-af151f0-LtM4RO | routing correctness and C++ maintainability | passed |
| a454657 | All four CTest fixtures passed twice with ASan/UBSan. Both years’ first samples completed guided and unguided at one thread under the same instrumentation. | build/p2/checked-tests-ctest-{1,2}.log, build/sanitizers/runs/a454657 | author | passed for these checks |
| f749aa1 test / 66034e2 Release and a454657 ASan/UBSan libraries | 2,000 fixed-seed wire/via insertions and removals with intermittent bulk rebuild. After each operation, inclusive window and full-layer queries on all four layers matched a linear inventory. Both runs passed, including leak detection on the instrumented build. | build/p2/stress-f749aa1/{release,asan}.log | author | passed for mixed index sequence |
| af151f0 / cdca66c and 5cf8cd4 | Representative guided and unguided flows, annual scoring, geometry, performance and stress. | /data/cyzhao/tritonroute-wxl/af151f0/functional | pending | unverified |

The following commands build and run the configuration and geometry fixtures. Router builds default to tests disabled. The configuration test uses a fixture directory under the build tree.

```sh
cmake -S . -B build/checked -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build build/checked -j
ctest --test-dir build/checked --output-on-failure
```
