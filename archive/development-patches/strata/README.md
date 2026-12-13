> **Historical patches.** For a new installation, use the [current GPU builds](../../../engines/README.md).

# Strata helper integration

Upstream baseline: [Strata](https://github.com/Niko1221/Strata), revision `f73230dbdb18`. Start with that revision in a separate checkout. The patches cover draft geometry, Maxwell build support, expert slicing and helper-process IPC.

Inspect the path prefixes of each diff before applying it. Follow numbered changes 0001 through 0017 in order. The combined 0018â€“0020 diff overlaps the individual 0018 diff. Choose the combined diff or the corresponding individual edits. For 0021 the helper IPC source lives beside `apply_0021.py`; its argument is the upstream `engine/` directory. The numbered diffs and their matching apply scripts describe alternative ways to make the same edits. The B450-specific Pascal changes and 0022 are separate from the original Q8 chart baseline.

Build the helper for sm_50 with a compatible CUDA toolkit. The tested 5070 configuration used a separate main process and helper process. Confirm the helper logs show four GPU dies and actual expert fills before measuring speed.
