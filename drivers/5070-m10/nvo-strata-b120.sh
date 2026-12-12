#!/bin/bash
# The 5070 engine (build/b120) started inside the open-driver namespace; used as "exe" by the A/B runner.
exec "$(dirname "$(readlink -f "$0")")/nvo-run.sh" "$HOME/ai-tools/strata/build/b120/strata" "$@"
