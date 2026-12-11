# P3 pin access

## Implementation

| Revision | Production behavior | Regression case |
| --- | --- | --- |
| `66034e2` | `FlexPA::prepPoint_pin` merges pin shapes once, then tries upper-layer on-grid, half-grid and center candidates in that order. At each upper-layer setting it tries lower-layer on-grid, half-grid, center and enclosure-optimized candidates. Each attempt shares the accumulated points and may finish the pin early. Revert this commit to restore the twelve explicit calls. | A pin that first meets its access threshold on the second upper-layer setting, or an instance pin that never meets its threshold and needs the accumulated points written back. |
| `ee81eb4` | Point generation, statistics, instance filtering and access-pattern preparation share the same LEF cell classification. Four standard-cell classes enter pattern preparation. Four macro classes also enter point preparation. A top-level terminal uses the macro geometry path, permits planar access and disables vias. Revert this commit independently to restore the individual predicates. | A non-default core subclass, a pad, an unsupported class such as CORE_WELLTAP, and a top-level pin have distinct eligibility and accounting. |

## Validation

| Revision / reference | Configuration and observation | Evidence | Reviewer | Verdict |
| --- | --- | --- | --- | --- |
| 66034e2 / 566a5e8 | Exhausted all 4096 attempt-success masks for each of nine pin types. Attempt order, early exit, partial-point fallback, counters, writeback and diagnostics agreed. | build/p3/review-access-66034e2-UdemS4/verdict.txt | C++ maintainability | passed |
| 66034e2 | Release build with tests enabled, all four CTest fixtures passed. | build/p3/ctest.log | author | passed |
| 66034e2 and ee81eb4 / af151f0 and cdca66c | Stage-output comparison, downstream routing and scoring, representative performance and full phase matrix. | build/p3, /data/cyzhao/tritonroute-wxl | pending | unverified |
