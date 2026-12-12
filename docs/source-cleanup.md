# Source cleanup and review criteria

## Goal

A reader following the router should see the implementation that runs, the reasons for its decisions and the constraints on changing it. Git history holds retired alternatives.

This pass covers all project-owned C++ sources and headers under `src/`, including database types and grid graph headers. Leave the third-party FLUTE implementation in `src/gr/flute/`, vendored parsers in `module/` and generated files alone.

## What to remove

- Remove commented-out functions, classes, declarations, includes and old enum definitions, including short fragments and blocks across blank lines.
- Remove inactive calls, assignments, branches, loops, temporary debugging output, print-only counters in comments and fragments of former parameter lists. Check line comments, block comments and trailing comments.
- Remove dangling comment braces and labels that describe only deleted code. Check indentation where a commented-out wrapper surrounded active code.
- In particular, remove the retired global-routing `isEdgeInBox` and the old guard in `FlexGRGridGraph::addEdge`. Keep the active detailed-routing check and its caller.

## What to preserve

- Preserve licenses, attribution, algorithm rationale, units, ownership, edge cases, tie breaking, useful TODOs, diagrams and parameter labels that clarify calls.
- Preserve active statements, declarations, diagnostics, preprocessor behavior and build settings. Any behavioral fix belongs in a separate change with its own tests.
- Keep unrelated local files out of the commit. No repository-wide formatting changes.

## Exit checks

1. Inspect the complete scoped tree for disabled implementations, including headers omitted by earlier cleanup. Review suspicious hits manually and distinguish executable examples from explanatory prose.
2. Compare every changed source against the pre-cleanup revision after comment removal and check the diff for accidentally deleted explanations, preprocessor changes and whitespace errors.
3. Rebuild Release, run CTest and compare the executable SHA-256 against the tested binary. If it differs, investigate and rerun representative guided and unguided routing before claiming equivalence.
4. Once the author considers the change ready, start a fresh independent reviewer. Give the reviewer this document, the base and candidate revisions and the validation evidence. The reviewer checks the scoped tree and the diff, reports specific locations and records a verdict. Correct blocking findings and have the same reviewer verify the updated revision before closing.

Record implementation, validation results and any remaining limitations separately in [the refactor log](refactor-status.md).
