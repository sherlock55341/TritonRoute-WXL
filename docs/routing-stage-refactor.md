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
