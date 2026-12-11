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
| P3 / cdca66c and preceding revisions | Representative routing, generated guide comparisons, annual scoring, performance and stress. | build/p3, /data/cyzhao/tritonroute-wxl | pending | unverified |
