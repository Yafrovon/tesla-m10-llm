#!/bin/bash
# The stock release engine (CUDA 13) started inside the open-driver namespace; the control of the 5070 batches.
exec "$(dirname "$(readlink -f "$0")")/nvo-run.sh" "$HOME/ai-tools/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-cuda-cuda13/strata" "$@"
