# Integration handoff

Identify the main GPU, helper GPU dies, driver configuration and engine revision before proposing edits. Start with [the GPU build guide](engines/README.md) and the primary GPU family directory. Use [historical patches](archive/development-patches/README.md) only when tracing changes. For Basalt, trace expert dispatch through the shared-memory client into the patched Strata helper. The historical source map distinguishes observed behavior from inferences.

When porting, locate the upstream symbol first, then compare the surrounding code against the pinned revision. Keep per-die slicing, shared-memory layout and reply ordering consistent across client and helper. Record which changes were applied and optional patches excluded.

Validate an engine build on the target architecture. Check startup logs for helper fills on all four dies. Compare a fresh solo engine with a fresh helper-enabled engine using the three cases in tests/README.md. Record run IDs, SQL scores, per-case decode and prompt-read timings. Treat the chart values as historical observations. Get operator approval before changing a host's driver binding.
