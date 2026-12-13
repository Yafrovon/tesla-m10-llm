> **Historical patches.** For a new installation, use the [current GPU builds](../../../engines/README.md).

# Basalt main engine on the RTX 5070

The source map identifies Basalt 0.7.3 at `3548683`. The chart's helper-on run used B001. A separate patched Strata process owns the M10 dies and receives work over shared memory.

On a separate checkout at the baseline revision, run `python3 apply_b001.py /path/to/basalt` from this directory. Keep `helper_ipc.inc` beside the script. The B001 diff documents the same edit. Rebuild Basalt using its upstream build instructions. Configure matching IPC tags on the Basalt client and Strata helper. Verify fills on all four dies and compare with a fresh solo engine.

B002 extends the planned tail to Q4_K down rows. B003 moves helper filling to model load and depends on B001. B005 is additional experimental work. Keep optional changes separate when reproducing B001. [Porting map](../../../docs/integration/basalt-source-map.md)
